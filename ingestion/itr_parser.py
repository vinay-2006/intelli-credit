"""
ingestion/itr_parser.py
=======================
ITR (Income Tax Return) Parser for Intelli-Credit

Handles two input formats:
  1. ITR-XML (machine-readable XML uploaded by borrower)
  2. Scanned ITR PDF (OCR fallback)

Extracts:
  - Gross Total Income
  - Total Tax Payable / Paid (TDS credit)
  - Net Taxable Income per year
  - Tax Paid vs. GST Revenue cross-check
  - Advance Tax / Self-Assessment Tax paid
  - Director's salary / drawings

Indian Compliance Context
--------------------------
- Cross-validates ITR income with GST turnover (should be ≥ GST outward supplies)
- Flags if ITR income << GST outward → possible income suppression
- Flags if ITR income >> GST turnover → possible GST suppression

Public API
----------
    parser = ITRParser()

    # From XML bytes
    result = parser.parse_xml(xml_bytes)

    # From PDF bytes  
    result = parser.parse_pdf(pdf_bytes, filename="itr_fy24.pdf")

    result.assessment_year        -> str  e.g. "2023-24"
    result.gross_total_income      -> float
    result.net_taxable_income      -> float
    result.tax_paid                -> float
    result.tds_credit              -> float
    result.effective_tax_rate_pct  -> float
    result.to_json()               -> dict
"""

from __future__ import annotations

import io
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ── ITR XML namespace stubs ────────────────────────────────────────────────────
# The Indian Income Tax department uses structured XML tags; we match common ones.
_ITR_TEXT_PATTERNS: Dict[str, List[str]] = {
    "gross_total_income": [
        r"gross\s+total\s+income[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
        r"total\s+income\s+as\s+per\s+return[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
    ],
    "net_taxable_income": [
        r"net\s+taxable\s+income[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
        r"income\s+chargeable\s+to\s+tax[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
    ],
    "total_tax_payable": [
        r"total\s+tax[\s,]+interest[\s,]+(?:and\s+)?fee\s+payable[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
        r"tax\s+payable[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
    ],
    "tds_credit": [
        r"tds[\s/]+tcs\s+credit[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
        r"total\s+tds[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
    ],
    "advance_tax_paid": [
        r"advance\s+tax\s+paid[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
        r"self.assessment\s+tax[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
    ],
    "turnover_reported": [
        r"turnover\s+(?:as\s+per\s+books\s+)?:?\s*([0-9,]+(?:\.[0-9]+)?)",
        r"gross\s+receipts[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
        r"total\s+sales[\s:₹Rs.]*([0-9,]+(?:\.[0-9]+)?)",
    ],
    "assessment_year": [
        r"assessment\s+year[\s:]*(\d{4}[-–]\d{2,4})",
        r"ay[\s:]*(\d{4}[-–]\d{2,4})",
        r"for\s+the\s+year\s+(\d{4}[-–]\d{2,4})",
    ],
}

# XML tag name patterns found in Indian ITR XML files
_XML_TAG_MAP: Dict[str, List[str]] = {
    "gross_total_income":  ["GrossTotalIncome", "GrsTotalIncome"],
    "net_taxable_income":  ["TotalTaxableIncome", "IncomeTaxableAtNormalRate"],
    "total_tax_payable":   ["TotalTaxPayable", "NetTaxPayable"],
    "tds_credit":          ["TDSonSalary", "TDSNonSalary", "TDSonOthThanSal"],
    "advance_tax_paid":    ["AdvanceTax", "SelfAssessmentTax"],
    "turnover_reported":   ["TurnoverGrossReceipts", "Sales", "GrossReceipts"],
}


@dataclass
class ITRData:
    """Extracted ITR data for one assessment year."""
    assessment_year:       str   = ""
    gross_total_income:    Optional[float] = None
    net_taxable_income:    Optional[float] = None
    total_tax_payable:     Optional[float] = None
    tax_paid:              Optional[float] = None   # Advance + TDS
    tds_credit:            Optional[float] = None
    advance_tax_paid:      Optional[float] = None
    turnover_reported:     Optional[float] = None
    parse_method:          str   = "text"           # xml | text | ocr
    extraction_errors:     List[str] = field(default_factory=list)

    @property
    def effective_tax_rate_pct(self) -> Optional[float]:
        if self.total_tax_payable and self.gross_total_income and self.gross_total_income > 0:
            return round(self.total_tax_payable / self.gross_total_income * 100, 2)
        return None

    @property
    def income_gst_variance_pct(self) -> Optional[float]:
        """
        Returns % by which ITR turnover differs from GST turnover.
        Positive = ITR higher than GST (OK), Negative = ITR lower (RED FLAG).
        Set gst_turnover before calling.
        """
        if self.turnover_reported and hasattr(self, "_gst_turnover") and self._gst_turnover:
            return round(
                (self.turnover_reported - self._gst_turnover) / self._gst_turnover * 100, 2
            )
        return None

    def set_gst_turnover(self, gst_turnover: float) -> None:
        self._gst_turnover = gst_turnover

    def to_json(self) -> Dict[str, Any]:
        return {
            "assessment_year":       self.assessment_year,
            "gross_total_income":    self.gross_total_income,
            "net_taxable_income":    self.net_taxable_income,
            "total_tax_payable":     self.total_tax_payable,
            "tax_paid":              self.tax_paid,
            "tds_credit":            self.tds_credit,
            "advance_tax_paid":      self.advance_tax_paid,
            "turnover_reported":     self.turnover_reported,
            "effective_tax_rate_pct": self.effective_tax_rate_pct,
            "parse_method":          self.parse_method,
            "has_errors":            bool(self.extraction_errors),
        }

    def risk_flags(self, gst_outward_supply: Optional[float] = None) -> List[str]:
        """Return list of red-flag strings for credit memo."""
        flags: List[str] = []

        # Low effective tax rate
        etr = self.effective_tax_rate_pct
        if etr is not None and etr < 5:
            flags.append(
                f"Very low effective tax rate ({etr:.1f}%) — possible income suppression"
            )

        # ITR income << GST turnover
        if gst_outward_supply and self.gross_total_income:
            variance = (self.gross_total_income - gst_outward_supply) / gst_outward_supply * 100
            if variance < -20:
                flags.append(
                    f"ITR gross income ({self.gross_total_income/1e7:.1f} Cr) is "
                    f"{abs(variance):.0f}% below GST outward supplies — income suppression risk"
                )
            elif variance > 30:
                flags.append(
                    f"ITR income ({self.gross_total_income/1e7:.1f} Cr) far exceeds "
                    f"GST turnover — possible GST under-reporting"
                )
        return flags


class ITRParser:
    """
    Parses Indian ITR documents (XML or PDF) into structured ITRData.
    """

    def parse_xml(self, xml_bytes: bytes) -> ITRData:
        """Parse an ITR XML file (machine-readable format from IT portal)."""
        data = ITRData(parse_method="xml")
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as e:
            data.extraction_errors.append(f"XML parse error: {e}")
            return data

        # Flatten all tags for easy lookup
        all_tags: Dict[str, str] = {}
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]  # strip namespace
            if elem.text and elem.text.strip():
                all_tags[tag] = elem.text.strip()

        for field_name, possible_tags in _XML_TAG_MAP.items():
            for tag in possible_tags:
                if tag in all_tags:
                    val = self._parse_number(all_tags[tag])
                    if val is not None:
                        setattr(data, field_name, val)
                        break

        # Assessment year from root attributes or tags
        for ay_key in ["AssessmentYear", "AY", "AssYr"]:
            if ay_key in all_tags:
                data.assessment_year = all_tags[ay_key]
                break

        # Compute total tax paid
        data.tax_paid = (data.tds_credit or 0) + (data.advance_tax_paid or 0)
        logger.info("ITR XML parsed: AY=%s, GTI=%.0f", data.assessment_year, data.gross_total_income or 0)
        return data

    def parse_pdf(self, pdf_bytes: bytes, filename: str = "") -> ITRData:
        """Parse an ITR PDF using pdfplumber text extraction."""
        data = ITRData(parse_method="text")
        text = self._extract_text_from_pdf(pdf_bytes, filename)

        if not text:
            data.extraction_errors.append("Could not extract text from ITR PDF")
            data.parse_method = "ocr"
            return data

        for field_name, patterns in _ITR_TEXT_PATTERNS.items():
            for pat in patterns:
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    raw = m.group(1) if field_name != "assessment_year" else m.group(1)
                    if field_name == "assessment_year":
                        data.assessment_year = raw
                    else:
                        val = self._parse_number(raw)
                        if val is not None:
                            setattr(data, field_name, val)
                    break

        data.tax_paid = (data.tds_credit or 0) + (data.advance_tax_paid or 0)
        logger.info("ITR PDF parsed: AY=%s, GTI=%.0f", data.assessment_year, data.gross_total_income or 0)
        return data

    def parse_bytes(self, file_bytes: bytes, filename: str = "") -> ITRData:
        """Auto-detect format (XML vs PDF vs XLSX) and parse accordingly."""
        # Strip UTF-8 BOM (common in Indian IT-portal XML exports)
        if file_bytes[:3] == b"\xef\xbb\xbf":
            file_bytes = file_bytes[3:]

        # XML detection (<?xml or <ITR root tag)
        if file_bytes[:5] == b"<?xml" or file_bytes[:4] == b"<ITR":
            return self.parse_xml(file_bytes)

        # PDF detection
        if file_bytes[:4] == b"%PDF":
            return self.parse_pdf(file_bytes, filename)

        # Excel detection (ZIP/PK magic — xlsx is a zip)
        if file_bytes[:4] == b"PK\x03\x04":
            return self.parse_excel(file_bytes)

        # Try XML anyway (some files lack proper preamble)
        try:
            return self.parse_xml(file_bytes)
        except Exception:
            return self.parse_pdf(file_bytes, filename)

    def parse_excel(self, excel_bytes: bytes) -> ITRData:
        """
        Parse an ITR data Excel file.
        Reads all cells and regex-scans them using the same patterns as PDF text.
        """
        data = ITRData(parse_method="excel")
        try:
            import io as _io
            import pandas as pd
            xl = pd.ExcelFile(_io.BytesIO(excel_bytes))
            text_parts: list[str] = []
            for sheet in xl.sheet_names:
                df = xl.parse(sheet, dtype=str, header=None)
                # Flatten all cells to a single text block
                for col in df.columns:
                    pairs = df[col].dropna().astype(str).tolist()
                    text_parts.extend(pairs)
            text = "\n".join(text_parts)
        except Exception as exc:
            logger.warning("ITR Excel load failed: %s", exc)
            data.extraction_errors.append(f"excel: {exc}")
            return data

        for field_name, patterns in _ITR_TEXT_PATTERNS.items():
            for pat in patterns:
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    raw = m.group(1)
                    if field_name == "assessment_year":
                        data.assessment_year = raw
                    else:
                        val = self._parse_number(raw)
                        if val is not None:
                            setattr(data, field_name, val)
                    break

        data.tax_paid = (data.tds_credit or 0) + (data.advance_tax_paid or 0)
        logger.info("ITR Excel parsed: AY=%s, GTI=%.0f", data.assessment_year, data.gross_total_income or 0)
        return data

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_text_from_pdf(pdf_bytes: bytes, filename: str) -> str:
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                return "\n".join(
                    page.extract_text() or "" for page in pdf.pages
                )
        except Exception as e:
            logger.warning("pdfplumber failed for ITR PDF: %s", e)
            return ""

    @staticmethod
    def _parse_number(text: str) -> Optional[float]:
        if not text:
            return None
        cleaned = re.sub(r"[^\d.]", "", text)
        try:
            return float(cleaned) if cleaned else None
        except ValueError:
            return None
