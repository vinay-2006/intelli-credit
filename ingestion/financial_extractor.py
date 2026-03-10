"""
ingestion/financial_extractor.py
=================================
Financial Statement Extractor

Converts a ``ParsedDocument`` (from pdf_parser) into structured financial data
covering the Balance Sheet and Profit & Loss statement.

Key improvements over a naive text scan
----------------------------------------
- **Table-first** extraction: prefers structured DataFrames over raw text.
- **Section-aware**: uses ``ParsedDocument.sections`` to restrict search scope.
- **EBITDA derivation**: computes EBITDA from components when not stated.
- **Indian formatting**: handles lakh (₹1,00,000) and crore (₹1,00,00,000)
  notation and plain numeric suffixes like "1.2 Cr".
- **Canonical JSON output**: ``FinancialData.to_json()`` returns exactly the
  fields required by downstream scoring modules.

Public API
----------
    extractor = FinancialExtractor()
    fin = extractor.extract(parsed_doc)

    fin.balance_sheet    → pd.DataFrame (label | value | raw_label)
    fin.profit_and_loss  → pd.DataFrame
    fin.key_figures      → dict with all numeric fields
    fin.to_json()        → dict with canonical output structure (see below)

Canonical JSON structure
------------------------
    {
        "revenue":             120000000,
        "ebitda":               18000000,
        "pat":                  12000000,
        "total_debt":           55000000,
        "equity":               40000000,
        "current_assets":       30000000,
        "current_liabilities":  20000000,
        "total_assets":         95000000,
        "interest_expense":      4000000,
        "depreciation":          2000000
    }
"""

from __future__ import annotations

import json
import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from ingestion.pdf_parser import ParsedDocument

logger = logging.getLogger(__name__)


# ── Keyword dictionaries ──────────────────────────────────────────────────────
# Maps canonical label → list of regex patterns to match (checked case-insensitively)

BS_KEYWORDS: Dict[str, List[str]] = {
    "total_assets":        [r"total\s+assets?", r"totalassets"],
    "total_liabilities":   [r"total\s+(liabilities?|liability)", r"totalliabilit"],
    "equity":              [
        r"(shareholders?|stockholders?|total)\s+equity",
        r"net\s+worth",
        r"total\s+equity",
        r"equity",
    ],
    "current_assets":      [r"current\s+assets?", r"total\s+current\s+assets?", r"currentassets"],
    "current_liabilities": [r"current\s+liabilities?", r"total\s+current\s+liabilities?", r"currentliabilit"],
    "cash":                [r"cash(\s+and\s+cash\s+equivalents?)?"],
    "inventories":         [r"inventor(y|ies)"],
    "trade_receivables":   [r"trade\s+receivables?", r"accounts?\s+receivable", r"debtors?"],
    "total_debt":          [
        r"(total\s+)?(long.?term\s+)?borrow(ings?|ed)?",
        r"total\s+debt",
        r"long.?term\s+liabilities",
        r"^debt$",
    ],
    "fixed_assets":        [r"(net\s+)?fixed\s+assets?", r"property[,\s]+plant"],
}

PL_KEYWORDS: Dict[str, List[str]] = {
    "revenue":          [
        r"(net\s+)?(revenue|sales?)(\s+from\s+operations?)?",
        r"total\s+income\s+from\s+operations?",
        r"gross\s+revenue",
        r"turnover",
        r"^revenue$",
    ],
    "gross_profit":     [r"gross\s+profit", r"grossprofit"],
    "ebitda":           [r"\bebitda\b"],
    "ebit":             [r"\bebit\b", r"operating\s+profit"],
    "interest_expense": [r"finance\s+costs?", r"interest\s+(expense|charges?|paid)", r"interestexpense"],
    "depreciation":     [r"depreciation(\s+and\s+amortisations?)?", r"\bd\s*&\s*a\b"],
    "pbt":              [r"profit\s+before\s+(income\s+)?tax", r"\bpbt\b"],
    "tax":              [r"(income\s+)?tax\s+expense", r"provision\s+for\s+tax"],
    "pat":              [
        r"profit\s+after\s+(income\s+)?tax",
        r"\bpat\b",
        r"net\s+profit(\s+after\s+tax)?",
        r"profit\s+for\s+the\s+(year|period)",
        r"netprofit",
        r"^net profit$",
        r"net_profit",
    ],
    "cogs":             [r"cost\s+of\s+(goods\s+)?sold", r"\bcogs\b"],
}

# Regex to capture numbers including Indian-format (1,23,456.78)
_NUM_RE      = re.compile(r"-?\s*[\d,]+(?:\.\d+)?")
# Indian lakh/crore suffix patterns
_CRORE_RE    = re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:cr(?:ores?)?\.?)", re.IGNORECASE)
_LAKH_RE     = re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:lakh|lac)", re.IGNORECASE)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class FinancialData:
    """Holds extracted financial statement data."""
    balance_sheet:     pd.DataFrame = field(default_factory=pd.DataFrame)
    profit_and_loss:   pd.DataFrame = field(default_factory=pd.DataFrame)
    years:             List[str]    = field(default_factory=list)
    key_figures:       Dict[str, Optional[float]] = field(default_factory=dict)
    extraction_errors: List[str]    = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.balance_sheet.empty or not self.profit_and_loss.empty

    # ── Canonical JSON output ─────────────────────────────────────────────────

    def to_json(self) -> Dict[str, Optional[float]]:
        """
        Return the canonical downstream JSON structure used by scoring modules.

        Outputs float values (or None if not found). All amounts in the same
        unit as the source document (typically ₹ in absolute terms).

        Example
        -------
        {
            "revenue":             120000000.0,
            "ebitda":               18000000.0,
            "pat":                  12000000.0,
            "total_debt":           55000000.0,
            "equity":               40000000.0,
            "current_assets":       30000000.0,
            "current_liabilities":  20000000.0,
            "total_assets":         95000000.0,
            "interest_expense":      4000000.0,
            "depreciation":          2000000.0,
            "gst_mismatch":         None,
            "bank_gst_discrepancy": None
        }
        """
        kf = self.key_figures
        return {
            "revenue":             kf.get("revenue"),
            "ebitda":              kf.get("ebitda"),
            "pat":                 kf.get("pat"),
            "total_debt":          kf.get("total_debt"),
            "equity":              kf.get("equity"),
            "current_assets":      kf.get("current_assets"),
            "current_liabilities": kf.get("current_liabilities"),
            "total_assets":        kf.get("total_assets"),
            "interest_expense":    kf.get("interest_expense"),
            "depreciation":        kf.get("depreciation"),
            # Placeholders populated by the pipeline orchestrator
            "gst_mismatch":        None,
            "bank_gst_discrepancy": None,
        }

    def to_json_str(self, indent: int = 2) -> str:
        """Return the canonical JSON as a formatted string."""
        return json.dumps(self.to_json(), indent=indent, default=str)


# ── Extractor ─────────────────────────────────────────────────────────────────

class FinancialExtractor:
    """
    Extracts Balance Sheet and P&L line items from a ``ParsedDocument``.

    Strategy (in priority order)
    ----------------------------
    1. Table-based extraction from ``doc.tables`` (most accurate).
    2. Section-aware text scan using ``doc.sections`` (targets the right slice).
    3. Full-text regex scan (fallback when no sections detected).
    4. EBITDA derivation when not directly found.
    """

    # Match a numeric value (handles commas and crore/lakh suffixes)
    _NUM_RE = _NUM_RE

    def extract(self, doc: ParsedDocument) -> FinancialData:
        """
        Main extraction entry point.

        Parameters
        ----------
        doc : ParsedDocument
            Output from ``PDFParser.parse()`` or ``PDFParser.parse_bytes()``.

        Returns
        -------
        FinancialData
        """
        fin = FinancialData()

        # ── Pass 1: table extraction ─────────────────────────────────────────
        if doc.tables:
            logger.info(
                "Pass 1: table-based extraction (%d tables)", len(doc.tables)
            )
            fin = self._extract_from_tables(doc.tables, fin)

        # ── Pass 2: section-aware text scan ──────────────────────────────────
        if fin.balance_sheet.empty or fin.profit_and_loss.empty:
            logger.info("Pass 2: section-aware text scan")
            fin = self._extract_from_sections(doc, fin)

        # ── Pass 3: full-text fallback ────────────────────────────────────────
        if fin.balance_sheet.empty or fin.profit_and_loss.empty:
            logger.info("Pass 3: full-text regex scan")
            fin = self._extract_from_text(doc.text, fin)

        # ── Derive key figures + EBITDA ───────────────────────────────────────
        fin = self._derive_key_figures(fin)
        fin = self._derive_ebitda(fin)

        logger.info(
            "Extraction complete – BS rows=%d, PL rows=%d, EBITDA=%s",
            len(fin.balance_sheet), len(fin.profit_and_loss),
            fin.key_figures.get("ebitda"),
        )
        return fin

    # ── Pass 1: table-based extraction ───────────────────────────────────────

    def _extract_from_tables(
        self, tables: List[pd.DataFrame], fin: FinancialData
    ) -> FinancialData:
        bs_rows: List[Dict] = []
        pl_rows: List[Dict] = []

        for df in tables:
            if df.empty or len(df.columns) < 2:
                continue

            # ── Detect column-oriented (wide) format ─────────────────────────
            # e.g. columns = [Year, Revenue, EBITDA, Total Assets, ...]
            if self._is_column_oriented(df):
                new_bs, new_pl = self._extract_from_wide_table(df)
                bs_rows.extend(new_bs)
                pl_rows.extend(new_pl)
                continue

            # ── Standard row-oriented format ─────────────────────────────────
            score_bs = self._keyword_coverage(df, BS_KEYWORDS)
            score_pl = self._keyword_coverage(df, PL_KEYWORDS)

            if max(score_bs, score_pl) == 0:
                continue

            if score_bs >= score_pl:
                bs_rows.extend(self._map_table_rows(df, BS_KEYWORDS))
            else:
                pl_rows.extend(self._map_table_rows(df, PL_KEYWORDS))

        if bs_rows:
            fin.balance_sheet = (
                pd.DataFrame(bs_rows).drop_duplicates(subset=["label"], keep="first")
            )
        if pl_rows:
            fin.profit_and_loss = (
                pd.DataFrame(pl_rows).drop_duplicates(subset=["label"], keep="first")
            )
        return fin

    def _normalize_col_name(self, col: str) -> str:
        """
        Normalize a column name for keyword matching:
        - Lowercase
        - Insert spaces before uppercase runs (CamelCase → camel case)
        - Replace underscores/hyphens with spaces
        - Strip surrounding whitespace
        """
        # Insert space before uppercase letters that follow lowercase letters
        # e.g. "CurrentAssets" → "Current Assets", "NetProfit" → "Net Profit"
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(col))
        # Insert space before uppercase acronyms, e.g. "EBITDAMargin" → "EBITDA Margin"
        spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
        return spaced.lower().replace("_", " ").replace("-", " ").strip()

    def _is_column_oriented(self, df: pd.DataFrame) -> bool:
        """
        Returns True when financial keyword matches are found in column *headers*
        rather than in the first column's cell values.

        Detection heuristic:
          - At least 2 column headers match BS or PL keywords (after normalizing), AND
          - The first column contains non-keyword values (e.g. years like 2022).
        """
        all_keywords = {**BS_KEYWORDS, **PL_KEYWORDS}
        normalized_headers = [self._normalize_col_name(c) for c in df.columns]
        header_text = " | ".join(normalized_headers)  # separator prevents cross-col matches
        header_matches = sum(
            1 for patterns in all_keywords.values()
            if any(re.search(p, header_text) for p in patterns)
        )
        if header_matches < 2:
            return False

        # Confirm that the *first column values* are not keyword-carrying
        first_col_text = " ".join(
            self._normalize_col_name(v) for v in df.iloc[:, 0].astype(str)
        )
        first_col_kw_matches = sum(
            1 for patterns in all_keywords.values()
            if any(re.search(p, first_col_text) for p in patterns)
        )
        return first_col_kw_matches < 2  # first col looks like years/ids

    def _extract_from_wide_table(
        self, df: pd.DataFrame
    ) -> tuple[List[Dict], List[Dict]]:
        """
        Extract from a column-oriented (transposed) table where column headers
        ARE the financial field names and each row is a different year.

        Strategy:
          - Use the last row (most recent year) as the value source.
          - Normalize column headers (CamelCase → spaced) before keyword matching.
          - Return (bs_rows, pl_rows).
        """
        bs_rows: List[Dict] = []
        pl_rows: List[Dict] = []

        # Use most recent year = last row
        value_row = df.iloc[-1]

        for col_name in df.columns:
            # Normalize: CamelCase → lower with spaces
            raw_label = self._normalize_col_name(col_name)
            value_str = str(value_row.get(col_name, ""))
            value     = self._parse_number(value_str)

            matched = False
            for canonical, patterns in BS_KEYWORDS.items():
                if any(re.search(p, raw_label) for p in patterns):
                    bs_rows.append({"label": canonical, "value": value, "raw_label": raw_label})
                    matched = True
                    break
            if not matched:
                for canonical, patterns in PL_KEYWORDS.items():
                    if any(re.search(p, raw_label) for p in patterns):
                        pl_rows.append({"label": canonical, "value": value, "raw_label": raw_label})
                        break

        return bs_rows, pl_rows

    def _keyword_coverage(
        self, df: pd.DataFrame, keyword_dict: Dict[str, List[str]]
    ) -> int:
        """Count how many canonical labels are present anywhere in the DataFrame."""
        text = " ".join(df.astype(str).values.flatten()).lower()
        return sum(
            1 for patterns in keyword_dict.values()
            if any(re.search(p, text) for p in patterns)
        )

    def _map_table_rows(
        self, df: pd.DataFrame, keyword_dict: Dict[str, List[str]]
    ) -> List[Dict]:
        """
        For each row, try to match the first column (label) against known patterns.
        Returns ``[{label, value, raw_label}]``.
        """
        results: List[Dict] = []
        label_col  = df.columns[0]
        value_cols = df.columns[1:]

        for _, row in df.iterrows():
            raw_label = str(row[label_col]).lower().strip()
            for canonical, patterns in keyword_dict.items():
                if any(re.search(p, raw_label) for p in patterns):
                    value = self._extract_last_numeric(row, value_cols)
                    results.append(
                        {"label": canonical, "value": value, "raw_label": raw_label}
                    )
                    break
        return results

    def _extract_last_numeric(
        self, row: pd.Series, cols: pd.Index
    ) -> Optional[float]:
        """Return the rightmost column with a parseable number."""
        for col in reversed(cols):
            val = self._parse_number(str(row.get(col, "")))
            if val is not None:
                return val
        return None

    # ── Pass 2: section-aware text scan ──────────────────────────────────────

    def _extract_from_sections(
        self, doc: ParsedDocument, fin: FinancialData
    ) -> FinancialData:
        """Use doc.sections to target text extraction to the right slice."""
        bs_text  = doc.sections.get("balance_sheet", "")
        pl_text  = doc.sections.get("profit_and_loss", "")

        if bs_text and fin.balance_sheet.empty:
            bs_items = self._scan_text_for_items(bs_text, BS_KEYWORDS)
            if bs_items:
                fin.balance_sheet = pd.DataFrame(
                    [{"label": k, "value": v} for k, v in bs_items.items()]
                )
        if pl_text and fin.profit_and_loss.empty:
            pl_items = self._scan_text_for_items(pl_text, PL_KEYWORDS)
            if pl_items:
                fin.profit_and_loss = pd.DataFrame(
                    [{"label": k, "value": v} for k, v in pl_items.items()]
                )
        return fin

    # ── Pass 3: full-text scan ────────────────────────────────────────────────

    def _extract_from_text(self, text: str, fin: FinancialData) -> FinancialData:
        """Line-by-line regex scan of the full document text."""
        lines = text.splitlines()
        bs_items: Dict[str, Optional[float]] = {}
        pl_items: Dict[str, Optional[float]] = {}

        in_bs = in_pl = False
        for line in lines:
            lower = line.lower()
            if re.search(r"balance\s+sheet", lower):
                in_bs, in_pl = True, False
            elif re.search(r"profit\s*(and|&)\s*loss|income\s+statement", lower):
                in_bs, in_pl = False, True

            target = BS_KEYWORDS if in_bs else PL_KEYWORDS if in_pl else {}
            items  = bs_items   if in_bs else pl_items    if in_pl else {}

            for canonical, patterns in target.items():
                if canonical in items:
                    continue   # already found
                if any(re.search(p, lower) for p in patterns):
                    nums = self._NUM_RE.findall(line)
                    if nums:
                        val = self._parse_number(nums[-1])
                        items[canonical] = val

        if bs_items and fin.balance_sheet.empty:
            fin.balance_sheet = pd.DataFrame(
                [{"label": k, "value": v} for k, v in bs_items.items()]
            )
        if pl_items and fin.profit_and_loss.empty:
            fin.profit_and_loss = pd.DataFrame(
                [{"label": k, "value": v} for k, v in pl_items.items()]
            )
        return fin

    def _scan_text_for_items(
        self, text: str, keyword_dict: Dict[str, List[str]]
    ) -> Dict[str, Optional[float]]:
        """Scan a text block for all items in keyword_dict."""
        items: Dict[str, Optional[float]] = {}
        for line in text.splitlines():
            lower = line.lower()
            for canonical, patterns in keyword_dict.items():
                if canonical in items:
                    continue
                if any(re.search(p, lower) for p in patterns):
                    nums = self._NUM_RE.findall(line)
                    if nums:
                        items[canonical] = self._parse_number(nums[-1])
        return items

    # ── Derived key figures ───────────────────────────────────────────────────

    def _derive_key_figures(self, fin: FinancialData) -> FinancialData:
        """Populate ``key_figures`` dict from extracted DataFrames."""
        kf: Dict[str, Optional[float]] = {}

        def _get(df: pd.DataFrame, label: str) -> Optional[float]:
            if df.empty or "label" not in df.columns:
                return None
            rows = df[df["label"] == label]
            return None if rows.empty else rows.iloc[0].get("value")

        # Balance sheet
        for label in [
            "total_assets", "total_liabilities", "equity",
            "current_assets", "current_liabilities", "total_debt",
            "cash", "trade_receivables", "inventories", "fixed_assets",
        ]:
            kf[label] = _get(fin.balance_sheet, label) or 0.0

        # P&L
        for label in [
            "revenue", "gross_profit", "ebitda", "ebit",
            "interest_expense", "depreciation", "pbt", "tax", "pat",
        ]:
            kf[label] = _get(fin.profit_and_loss, label) or 0.0

        fin.key_figures = kf
        return fin

    def _derive_ebitda(self, fin: FinancialData) -> FinancialData:
        """
        Derive EBITDA when it is not directly present in the statement.

        Priority
        --------
        1. EBITDA directly extracted     → use as-is
        2. EBIT + D&A                    → compute
        3. PAT + Tax + Interest + D&A    → compute
        4. PBT + Interest + D&A          → compute
        """
        kf = fin.key_figures

        ebitda = kf.get("ebitda") or 0.0
        if ebitda and ebitda != 0.0:
            return fin   # Already have EBITDA

        dep   = float(kf.get("depreciation") or 0.0)
        ebit  = float(kf.get("ebit") or 0.0)
        pbt   = float(kf.get("pbt") or 0.0)
        pat   = float(kf.get("pat") or 0.0)
        tax   = float(kf.get("tax") or 0.0)
        intr  = float(kf.get("interest_expense") or 0.0)

        if ebit and dep:
            derived: float = ebit + dep
            logger.info("EBITDA derived from EBIT + D&A: %.2f", derived)
        elif pat and (tax or intr or dep):
            derived = pat + tax + intr + dep
            logger.info("EBITDA derived from PAT + components: %.2f", derived)
        elif pbt and (intr or dep):
            derived = pbt + intr + dep
            logger.info("EBITDA derived from PBT + components: %.2f", derived)
        else:
            logger.debug("EBITDA could not be derived (insufficient components)")
            return fin

        kf["ebitda"] = derived

        # Also update the profit_and_loss DataFrame
        new_row = pd.DataFrame([{"label": "ebitda", "value": derived, "raw_label": "derived"}])
        if fin.profit_and_loss.empty:
            fin.profit_and_loss = new_row
        else:
            if "ebitda" not in fin.profit_and_loss["label"].values:
                fin.profit_and_loss = pd.concat(
                    [fin.profit_and_loss, new_row], ignore_index=True
                )
        return fin

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_number(text: str) -> Optional[float]:
        """
        Parse a raw string to float.

        Handles:
          - Indian comma formatting: '1,23,456.78' → 123456.78
          - Crore suffix: '12 Cr' → 120000000.0, '1.2 Crores' → 12000000.0
          - Lakh suffix:  '15 Lakhs' → 1500000.0
          - Parentheses as negative: '(45,000)' → -45000.0
          - Bracket negative: '(1,23,456)' → -123456.0
        """
        if not text or not isinstance(text, str):
            return None

        text = text.strip()

        # Negative in parentheses
        negative = text.startswith("(") and text.endswith(")")
        text = text.strip("()")

        # Crore suffix
        cm = _CRORE_RE.search(text)
        if cm:
            try:
                val = float(cm.group(1).replace(",", "")) * 1e7
                return -val if negative else val
            except ValueError:
                pass

        # Lakh suffix
        lm = _LAKH_RE.search(text)
        if lm:
            try:
                val = float(lm.group(1).replace(",", "")) * 1e5
                return -val if negative else val
            except ValueError:
                pass

        # Plain number (strip all non-numeric except . and -)
        cleaned = re.sub(r"[^\d.\-]", "", text)
        try:
            val = float(cleaned) if cleaned else None
            if val is not None and negative:
                val = -val
            return val
        except ValueError:
            return None
