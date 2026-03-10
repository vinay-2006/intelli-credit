"""
ingestion/pdf_parser.py
=======================
PDF Ingestion Module

Parses raw PDFs (financial statements, GST returns, bank statements) into
structured text, tabular data, and labelled document sections.

Extraction pipeline
-------------------
1. **pdfplumber** — primary native-text and table extractor
2. **Camelot**    — secondary high-accuracy table extractor for bordered/
                     lattice-style financial tables (used when pdfplumber
                     yields few tables or blurry results)
3. **PyMuPDF + pytesseract** — OCR fallback for scanned / image-only PDFs

Document sections
-----------------
The parser attempts to identify major sections in the text and populates
``ParsedDocument.sections`` with a dict mapping section names to text slices:
  - ``"balance_sheet"``
  - ``"profit_and_loss"``
  - ``"notes"``
  - ``"auditor_report"``

Public API
----------
    parser  = PDFParser()
    result  = parser.parse(path_to_pdf)          # from file path
    result  = parser.parse_bytes(bytes, name)    # from Streamlit upload

    result.text      → full extracted text (str)
    result.tables    → list[pd.DataFrame]
    result.sections  → dict[str, str]
    result.strategy  → "native" | "camelot+native" | "ocr"
    result.is_valid  → bool
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from config.settings import settings

logger = logging.getLogger(__name__)


# ── Section boundary regexes ──────────────────────────────────────────────────
_SECTION_PATTERNS: Dict[str, str] = {
    "balance_sheet":    r"balance\s+sheet",
    "profit_and_loss":  r"(statement\s+of\s+)?(profit\s*(and|&)\s*loss|income\s+statement)",
    "cash_flow":        r"cash\s+flow\s+statement",
    "notes":            r"notes?\s+(to|on)\s+(the\s+)?financial",
    "auditor_report":   r"(independent\s+)?auditor.?s\s+report",
}


# ── Data containers ───────────────────────────────────────────────────────────

@dataclass
class ParsedDocument:
    """Holds the result of a PDF parse operation."""
    source_path: str
    text: str = ""
    tables: List[pd.DataFrame] = field(default_factory=list)
    sections: Dict[str, str] = field(default_factory=dict)
    page_count: int = 0
    strategy: str = "native"           # "native" | "camelot+native" | "ocr"
    errors: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return bool(self.text.strip()) or bool(self.tables)

    def section_text(self, section: str) -> str:
        """Return text for a named section, or empty string if not found."""
        return self.sections.get(section, "")


# ── Parser ────────────────────────────────────────────────────────────────────

class PDFParser:
    """
    Unified PDF parser with automatic extraction strategy selection.

    Parameters
    ----------
    ocr_language : str
        Tesseract language code (default from settings, e.g. 'eng').
    dpi : int
        Rasterisation DPI for OCR (higher = more accurate, slower).
    min_text_length : int
        If native text extraction yields fewer than this many characters,
        fall back to OCR.
    use_camelot : bool
        Whether to attempt Camelot table extraction in addition to pdfplumber.
    """

    def __init__(
        self,
        ocr_language: str | None = None,
        dpi: int | None = None,
        min_text_length: int = 50,
        use_camelot: bool = True,
    ) -> None:
        self.ocr_language   = ocr_language or settings.ocr_language
        self.dpi            = dpi or settings.pdf_dpi
        self.min_text_length = min_text_length
        self.use_camelot    = use_camelot

    # ── Public entry points ───────────────────────────────────────────────────

    def parse(self, pdf_path: str | Path) -> ParsedDocument:
        """
        Parse a PDF file from disk.

        Returns
        -------
        ParsedDocument
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        doc = ParsedDocument(source_path=str(path))

        # Stage 1 – native pdfplumber extraction
        doc = self._extract_native(path, doc)

        # Stage 2 – Camelot (additional / better tables)
        if self.use_camelot and len(doc.tables) == 0:
            doc = self._extract_camelot(path, doc)

        # Stage 3 – OCR fallback for scanned docs
        if len(doc.text) < self.min_text_length:
            logger.info(
                "Native text too short (%d chars); switching to OCR for '%s'",
                len(doc.text), path.name,
            )
            doc = self._extract_ocr(path, doc)

        # Stage 4 – segment text into named sections
        doc.sections = self._extract_sections(doc.text)

        logger.info(
            "Parsed '%s': %d chars, %d tables, %d sections, strategy=%s",
            path.name, len(doc.text), len(doc.tables),
            len(doc.sections), doc.strategy,
        )
        return doc

    def parse_bytes(self, pdf_bytes: bytes, filename: str = "upload.pdf") -> ParsedDocument:
        """
        Parse a PDF supplied as raw bytes (e.g. from a Streamlit file uploader).
        Writes to a temp path, parses, then cleans up.
        """
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        try:
            result = self.parse(tmp_path)
            result.source_path = filename      # Override with the original name
            return result
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def parse_excel(self, excel_bytes: bytes, filename: str = "upload.xlsx") -> ParsedDocument:
        """
        Load an Excel file and return a synthetic ParsedDocument whose `tables`
        list contains one DataFrame per worksheet. This allows downstream
        extractors (FinancialExtractor, BankAnalyzer) to treat Excel exactly
        like a parsed PDF table.
        """
        doc = ParsedDocument(source_path=filename, strategy="excel")
        try:
            xl = pd.ExcelFile(io.BytesIO(excel_bytes))
            for sheet in xl.sheet_names:
                df = xl.parse(sheet, dtype=str)
                if not df.empty:
                    # Promote first row to header when it looks like labels
                    df = self._promote_header(df)
                    if not df.empty:
                        doc.tables.append(df)
            doc.page_count = len(doc.tables)
            # Build a minimal text representation for section detection
            doc.text = "\n".join(
                df.to_string(index=False) for df in doc.tables
            )
            doc.sections = self._extract_sections(doc.text)
            logger.info(
                "Excel parsed '%s': %d sheet(s) → %d table(s)",
                filename, len(xl.sheet_names), len(doc.tables),
            )
        except Exception as exc:
            logger.error("Excel parse failed for '%s': %s", filename, exc)
            doc.errors.append(f"excel: {exc}")
        return doc

    # ── Stage 1: pdfplumber native extraction ─────────────────────────────────

    def _extract_native(self, path: Path, doc: ParsedDocument) -> ParsedDocument:
        """Extract text + tables using pdfplumber."""
        try:
            import pdfplumber  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "pdfplumber is required for PDF parsing. "
                "Install it with: pip install pdfplumber"
            ) from exc

        texts: List[str] = []
        tables: List[pd.DataFrame] = []

        try:
            with pdfplumber.open(path) as pdf:
                doc.page_count = len(pdf.pages)
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    texts.append(page_text)

                    for raw_table in page.extract_tables():
                        if not raw_table:
                            continue
                        try:
                            df = self._raw_table_to_df(raw_table)
                            if not df.empty:
                                tables.append(df)
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("pdfplumber table parse error: %s", exc)

            doc.text    = "\n".join(texts)
            doc.tables  = tables
            doc.strategy = "native"

        except Exception as exc:  # noqa: BLE001
            logger.error("pdfplumber failed on '%s': %s", path.name, exc)
            doc.errors.append(f"pdfplumber: {exc}")

        return doc

    # ── Stage 2: Camelot table extraction ─────────────────────────────────────

    def _extract_camelot(self, path: Path, doc: ParsedDocument) -> ParsedDocument:
        """
        Use Camelot to extract bordered (lattice) and stream tables.
        Camelot produces cleaner DataFrames for structured PDFs with visible
        grid lines, common in audited financial statement PDFs.
        """
        try:
            import camelot  # lazy import — optional dependency

            camelot_tables: List[pd.DataFrame] = []

            # Try lattice first (for tables with visible lines)
            try:
                # 'all' can fail on some camelot versions; fall back to '1-end'
                try:
                    lattice_tables = camelot.read_pdf(
                        str(path), flavor="lattice", pages="all", suppress_stdout=True
                    )
                except Exception:
                    lattice_tables = camelot.read_pdf(
                        str(path), flavor="lattice", pages="1-end", suppress_stdout=True
                    )
                for tbl in lattice_tables:
                    df = tbl.df.copy()
                    # Promote first row to header if it looks like a header
                    df = self._promote_header(df)
                    if not df.empty:
                        camelot_tables.append(df)
                logger.info(
                    "Camelot lattice: %d tables from '%s'", len(camelot_tables), path.name
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Camelot lattice failed: %s", exc)

            # If lattice found nothing, try stream (for tables without borders)
            if not camelot_tables:
                try:
                    stream_tables = camelot.read_pdf(
                        str(path), flavor="stream", pages="all", suppress_stdout=True
                    )
                    for tbl in stream_tables:
                        df = self._promote_header(tbl.df.copy())
                        if not df.empty:
                            camelot_tables.append(df)
                    logger.info(
                        "Camelot stream: %d tables from '%s'",
                        len(camelot_tables), path.name,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Camelot stream failed: %s", exc)

            if camelot_tables:
                # Merge with any existing pdfplumber tables (Camelot takes precedence)
                doc.tables = camelot_tables + doc.tables
                doc.strategy = "camelot+native"

        except ImportError:
            logger.info(
                "camelot-py not installed; skipping Camelot extraction. "
                "Install with: pip install camelot-py[cv]"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Camelot extraction failed for '%s': %s", path.name, exc)
            doc.errors.append(f"camelot: {exc}")

        return doc

    # ── Stage 3: OCR fallback ─────────────────────────────────────────────────

    def _extract_ocr(self, path: Path, doc: ParsedDocument) -> ParsedDocument:
        """Rasterise each page with PyMuPDF then run Tesseract OCR."""
        texts: List[str] = []
        try:
            import fitz          # PyMuPDF
            import pytesseract
            from PIL import Image

            pdf_doc = fitz.open(str(path))
            doc.page_count = len(pdf_doc)
            matrix = fitz.Matrix(self.dpi / 72, self.dpi / 72)

            for page_index in range(len(pdf_doc)):
                page = pdf_doc[page_index]
                pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY)
                img_bytes = pix.tobytes("png")
                image = Image.open(io.BytesIO(img_bytes))

                ocr_text = pytesseract.image_to_string(
                    image,
                    lang=self.ocr_language,
                    config="--psm 6 --oem 3",
                )
                texts.append(ocr_text)

            pdf_doc.close()
            doc.text     = "\n".join(texts)
            doc.strategy = "ocr"

        except ImportError as exc:
            logger.warning("OCR deps missing (%s). Install: pip install PyMuPDF pytesseract", exc)
            doc.errors.append(f"ocr-import: {exc}")
        except Exception as exc:  # noqa: BLE001
            logger.error("OCR failed on '%s': %s", path.name, exc)
            doc.errors.append(f"ocr: {exc}")

        return doc

    # ── Stage 4: section detection ────────────────────────────────────────────

    @staticmethod
    def _extract_sections(text: str) -> Dict[str, str]:
        """
        Split the full document text into named sections based on common
        financial statement headings.

        Returns a dict mapping section names to their text content.
        """
        if not text.strip():
            return {}

        lines = text.splitlines()
        sections: Dict[str, str] = {}
        current_section: Optional[str] = None
        section_lines: List[str] = []

        for line in lines:
            lower = line.lower().strip()

            # Check if this line is a section header
            matched_section: Optional[str] = None
            for section_name, pattern in _SECTION_PATTERNS.items():
                if re.search(pattern, lower):
                    matched_section = section_name
                    break

            if matched_section:
                # Save the previous section
                if current_section and section_lines:
                    sections[current_section] = "\n".join(section_lines).strip()
                current_section = matched_section
                section_lines = [line]
            elif current_section:
                section_lines.append(line)

        # Flush the last section
        if current_section and section_lines:
            sections[current_section] = "\n".join(section_lines).strip()

        # If no sections were detected, put everything under "full_text"
        if not sections:
            sections["full_text"] = text.strip()

        return sections

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _raw_table_to_df(raw_table: list) -> pd.DataFrame:
        """Convert a pdfplumber raw table (list-of-lists) to a cleaned DataFrame."""
        if not raw_table:
            return pd.DataFrame()

        header = [
            str(cell).strip() if cell else f"col_{i}"
            for i, cell in enumerate(raw_table[0])
        ]
        rows = [
            [str(cell).strip() if cell is not None else "" for cell in row]
            for row in raw_table[1:]
        ]
        df = pd.DataFrame(rows, columns=header)
        df = df.dropna(how="all").loc[:, (df != "").any()]
        return df

    @staticmethod
    def _promote_header(df: pd.DataFrame) -> pd.DataFrame:
        """
        If the first row of a Camelot DataFrame looks like column labels
        (i.e. contains non-numeric text), promote it to be the header.
        """
        if df.empty:
            return df
        first_row = df.iloc[0].tolist()
        numeric_count = sum(
            1 for v in first_row
            if re.match(r"^\s*-?\d[\d,.]*\s*$", str(v))
        )
        # If fewer than half the cells are purely numeric, treat as header
        if numeric_count < len(first_row) / 2:
            df.columns = [str(v).strip() or f"col_{i}" for i, v in enumerate(first_row)]
            df = df.iloc[1:].reset_index(drop=True)

        # Drop fully empty rows and columns
        df = df.replace("", pd.NA).dropna(how="all").dropna(axis=1, how="all")
        return df.fillna("").reset_index(drop=True)
