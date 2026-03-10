"""
dashboard/upload_ui.py
=======================
Document Upload Page — Stage 1

Accepts: PDF, CSV, XLSX (Excel), XML (ITR only).
All parsing errors are caught and surfaced as Streamlit error messages.

Changes from v1:
  - Multi-format upload for every uploader (PDF / CSV / XLSX).
  - Financial Statements: also accepts CSV and XLSX.
  - GST Returns: also accepts PDF and XLSX.
  - Bank Statement: also accepts XLSX.
  - ITR: also accepts XLSX.
  - Fixed KeyError on company_info not yet set (use .get()).
  - Fixed bank PDF fallback: falls back to text-based parsing when no tables.
  - GST PDF/XLSX routing added.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from ingestion.pdf_parser import PDFParser
from ingestion.financial_extractor import FinancialExtractor
from ingestion.gst_reconciliation import GSTReconciler
from ingestion.bank_analyzer import BankAnalyzer
from ingestion.itr_parser import ITRParser

logger = logging.getLogger(__name__)


# ── Routing helpers ────────────────────────────────────────────────────────────

def _is_pdf(f) -> bool:
    return f.name.lower().endswith(".pdf")

def _is_csv(f) -> bool:
    return f.name.lower().endswith(".csv")

def _is_xlsx(f) -> bool:
    return f.name.lower().endswith((".xlsx", ".xls"))

def _is_xml(f) -> bool:
    return f.name.lower().endswith(".xml")

def _sniff_bytes(raw: bytes) -> str:
    """
    Sniff the actual content type from bytes, regardless of file extension.
    Returns: 'pdf' | 'xlsx' | 'csv' | 'xml' | 'unknown'
    """
    if raw[:4] == b"%PDF":
        return "pdf"
    if raw[:4] == b"PK\x03\x04":  # ZIP = xlsx
        return "xlsx"
    if raw[:3] in (b"\xef\xbb\xbf", ) or raw[:5] in (b"<?xml", b"<ITR "):
        return "xml"
    # Heuristic: if first 512 bytes are mostly printable ASCII → CSV/text
    sample = raw[:512]
    printable = sum(1 for b in sample if 32 <= b <= 126 or b in (9, 10, 13))
    if printable / max(len(sample), 1) > 0.90:
        return "csv"
    return "unknown"


def _load_tabular(uploaded_file, pdf_parser: PDFParser) -> pd.DataFrame | None:
    """
    Load a tabular file (CSV, XLSX, or PDF) to a DataFrame.
    For PDF: uses the largest table extracted.
    Returns None on failure.
    """
    raw = uploaded_file.read()
    name = uploaded_file.name

    if _is_csv(uploaded_file):
        try:
            return pd.read_csv(io.BytesIO(raw))
        except Exception as e:
            st.error(f"❌ CSV read error: {e}")
            return None

    if _is_xlsx(uploaded_file):
        try:
            xl = pd.ExcelFile(io.BytesIO(raw))
            # pick the sheet with the most rows
            best = pd.DataFrame()
            for sheet in xl.sheet_names:
                df = xl.parse(sheet, dtype=str)
                if len(df) > len(best):
                    best = df
            return best if not best.empty else None
        except Exception as e:
            st.error(f"❌ Excel read error: {e}")
            return None

    if _is_pdf(uploaded_file):
        try:
            parsed = pdf_parser.parse_bytes(raw, name)
            if parsed.tables:
                return max(parsed.tables, key=lambda df: len(df))
            st.warning("⚠ No tables found in PDF; trying text extraction.")
            return None
        except Exception as e:
            st.error(f"❌ PDF table extraction error: {e}")
            return None

    st.error(f"❌ Unsupported format: {name}")
    return None


# ── Main render function ───────────────────────────────────────────────────────

def render_upload_page() -> None:
    """Main render function for the document upload page."""
    try:
        pdf_parser = PDFParser()
        fin_ext    = FinancialExtractor()
        gst_recon  = GSTReconciler()
        bank_anal  = BankAnalyzer()
        itr_parser = ITRParser()
    except Exception as exc:
        st.error(f"❌ Failed to initialize ingestion services: {exc}")
        logger.exception("Failed to initialize upload page services")
        return

    st.markdown("## 📤 Document Upload & Ingestion")
    st.caption(
        "Upload financial documents to begin the credit appraisal. "
        "Supported formats: **PDF**, **CSV**, **Excel (XLSX)**, **XML** (ITR)."
    )

    # ── Company identity ───────────────────────────────────────────────────────
    with st.expander("🏢 Company Details", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            company_name = st.text_input("Company Name *", placeholder="ABC Manufacturing Ltd")
        with col2:
            cin = st.text_input("CIN", placeholder="U12345MH2010PLC123456")
        with col3:
            gstin = st.text_input("GSTIN", placeholder="27AAACT2727Q1ZW")

        col4, col5 = st.columns(2)
        with col4:
            loan_amount = st.number_input("Loan Amount (₹)", min_value=0.0, step=100000.0)
        with col5:
            promoters = st.text_input(
                "Promoter Names (comma-separated)",
                placeholder="Rajesh Kumar, Priya Sharma",
            )

        if st.button("💾 Save Company Details", type="primary"):
            company_details = {
                "company_name": company_name,
                "cin":          cin,
                "gstin":        gstin,
                "loan_amount":  loan_amount,
                "promoters":    [p.strip() for p in promoters.split(",") if p.strip()],
            }
            st.session_state.company_data   = company_details  # legacy key
            st.session_state["company_info"] = company_details  # new canonical key
            st.success("✅ Company details saved.")

    st.markdown("---")

    # ── File upload panels ─────────────────────────────────────────────────────
    col_fin, col_gst, col_bank = st.columns(3)

    # ── Financial Statements (PDF / CSV / XLSX) ────────────────────────────────
    with col_fin:
        st.markdown("### 📄 Financial Statements")
        fin_file = st.file_uploader(
            "Balance Sheet & P&L",
            type=["pdf", "csv", "xlsx", "xls"],
            key="fin_upload",
            help="Upload audited financial statements. Accepts PDF, CSV, or Excel.",
        )
        if fin_file and st.button("▶ Parse Financials"):
            with st.spinner("Parsing financial statements…"):
                try:
                    raw  = fin_file.read()
                    name = fin_file.name

                    # Content-sniff: don't trust the file extension alone
                    actual_type = _sniff_bytes(raw)

                    if actual_type == "pdf":
                        parsed = pdf_parser.parse_bytes(raw, name)
                    elif actual_type == "xlsx":
                        parsed = pdf_parser.parse_excel(raw, name)
                    elif actual_type == "csv" or _is_csv(fin_file):
                        # CSV (possibly renamed as .pdf)
                        from ingestion.pdf_parser import ParsedDocument
                        df = pd.read_csv(io.BytesIO(raw))
                        parsed = ParsedDocument(source_path=name)
                        parsed.tables = [df]
                        parsed.text   = df.to_string(index=False)
                    elif _is_xlsx(fin_file):
                        parsed = pdf_parser.parse_excel(raw, name)
                    else:
                        # Last resort: try PDF parser, fallback to CSV
                        try:
                            parsed = pdf_parser.parse_bytes(raw, name)
                        except Exception:
                            from ingestion.pdf_parser import ParsedDocument
                            df = pd.read_csv(io.BytesIO(raw))
                            parsed = ParsedDocument(source_path=name)
                            parsed.tables = [df]
                            parsed.text   = df.to_string(index=False)

                    financials = fin_ext.extract(parsed)
                    st.session_state.financials = financials
                    st.success(
                        f"✅ Extracted {len(financials.balance_sheet)} BS rows, "
                        f"{len(financials.profit_and_loss)} P&L rows."
                    )
                    if not financials.is_valid:
                        st.warning(
                            "⚠ Limited data extracted. Check that the file contains "
                            "Balance Sheet or P&L data in a recognisable format."
                        )
                except Exception as exc:
                    st.error(f"❌ Error parsing financials: {exc}")
                    logger.exception("Financial parse error")

    # ── GST Returns (PDF / CSV / XLSX) ────────────────────────────────────────
    with col_gst:
        st.markdown("### 🧾 GST Returns")
        gstr2a_file = st.file_uploader(
            "GSTR-2A (Inward Supplies)",
            type=["pdf", "csv", "xlsx", "xls"],
            key="gstr2a",
            help="Upload GSTR-2A export. Accepts CSV, Excel, or PDF.",
        )
        gstr3b_file = st.file_uploader(
            "GSTR-3B (Self-declared Return)",
            type=["pdf", "csv", "xlsx", "xls"],
            key="gstr3b",
            help="Upload GSTR-3B export. Accepts CSV, Excel, or PDF.",
        )
        if gstr2a_file and gstr3b_file and st.button("▶ Reconcile GST"):
            with st.spinner("Reconciling GST data…"):
                try:
                    gstr2a_df = _load_tabular(gstr2a_file, pdf_parser)
                    gstr3b_df = _load_tabular(gstr3b_file, pdf_parser)

                    if gstr2a_df is None or gstr3b_df is None:
                        st.error("❌ Could not parse one or both GST files. "
                                 "Ensure the files contain tabular data.")
                    else:
                        report = gst_recon.reconcile(gstr2a_df, gstr3b_df)
                        st.session_state.gst_data = report
                        st.success(
                            f"✅ GST reconciled. ITC variance: "
                            f"{report.summary.get('itc_variance_pct', 0):.1f}%"
                        )
                        if report.has_issues:
                            st.warning(f"⚠ {len(report.flags)} GST flag(s) detected.")
                except Exception as exc:
                    st.error(f"❌ GST reconciliation error: {exc}")
                    logger.exception("GST reconciliation error")

    # ── Bank Statement (PDF / CSV / XLSX) ─────────────────────────────────────
    with col_bank:
        st.markdown("### 🏦 Bank Statements")
        bank_file = st.file_uploader(
            "Bank Statement",
            type=["csv", "pdf", "xlsx", "xls"],
            key="bank_upload",
            help="Upload bank statement. Accepts CSV, Excel, or PDF.",
        )
        if bank_file and st.button("▶ Analyze Bank Statement"):
            with st.spinner("Analyzing bank statement…"):
                try:
                    raw  = bank_file.read()
                    name = bank_file.name

                    if _is_csv(bank_file):
                        bank_df = pd.read_csv(io.BytesIO(raw))

                    elif _is_xlsx(bank_file):
                        bank_df = BankAnalyzer.load_excel(raw)

                    else:  # PDF
                        parsed = pdf_parser.parse_bytes(raw, name)
                        if parsed.tables:
                            bank_df = max(parsed.tables, key=lambda df: len(df))
                        elif parsed.text.strip():
                            # Text-only bank PDF: try to reconstruct a DataFrame
                            # by splitting lines into columns
                            st.info(
                                "ℹ No tables found in PDF. "
                                "Attempting text-based extraction…"
                            )
                            lines = [
                                l.split()
                                for l in parsed.text.splitlines()
                                if l.strip()
                            ]
                            bank_df = pd.DataFrame(lines)
                        else:
                            st.error(
                                "❌ Could not extract data from the PDF. "
                                "Try uploading a CSV or Excel version."
                            )
                            bank_df = None

                    if bank_df is not None and not bank_df.empty:
                        gst_data     = st.session_state.get("gst_data")
                        gst_turnover = None
                        if gst_data:
                            gst_turnover = gst_data.summary.get("gstr3b_outward_taxable")

                        report = bank_anal.analyze(bank_df, gst_annual_turnover=gst_turnover)
                        st.session_state.bank_data = report
                        st.success(
                            f"✅ Bank analyzed. ABB: ₹{report.abb:,.0f} | "
                            f"Credits: ₹{report.credit_turnover:,.0f}"
                        )
                        for flag in report.flags:
                            st.warning(flag)
                    elif bank_df is not None:
                        st.warning("⚠ Bank file parsed but appears empty.")

                except Exception as exc:
                    st.error(f"❌ Bank analysis error: {exc}")
                    logger.exception("Bank analysis error")

    # ── ITR & Databricks ──────────────────────────────────────────────────────
    st.markdown("---")
    col_itr, col_db = st.columns(2)

    with col_itr:
        st.markdown("### 📊 ITR (Income Tax Returns)")
        itr_file = st.file_uploader(
            "ITR file",
            type=["xml", "pdf", "xlsx", "xls"],
            key="itr_upload",
            help=(
                "Upload the ITR XML from income-tax.gov.in, ITR acknowledgement PDF, "
                "or an ITR Excel extract."
            ),
        )
        if itr_file and st.button("▶ Parse ITR"):
            with st.spinner("Parsing ITR…"):
                try:
                    raw  = itr_file.read()
                    name = itr_file.name
                    itr_data = itr_parser.parse_bytes(raw, name)
                    st.session_state["itr_data"] = itr_data

                    gst_data   = st.session_state.get("gst_data")
                    gst_supply = None
                    if gst_data:
                        gst_supply = gst_data.summary.get("gstr3b_outward_taxable")

                    flags = itr_data.risk_flags(gst_supply)
                    st.success(
                        f"✅ ITR parsed | AY: {itr_data.assessment_year} | "
                        f"GTI: ₹{(itr_data.gross_total_income or 0)/1e7:.2f} Cr | "
                        f"Eff. Tax Rate: {itr_data.effective_tax_rate_pct or 0:.1f}%"
                    )
                    for f in flags:
                        st.warning(f"⚠️ {f}")
                    if itr_data.extraction_errors:
                        for e in itr_data.extraction_errors:
                            st.warning(f"Parse warning: {e}")
                except Exception as exc:
                    st.error(f"❌ ITR parse error: {exc}")
                    logger.exception("ITR parse error")

    with col_db:
        st.markdown("### 🏛️ Databricks Data Lake")
        st.info(
            "Connect to a Databricks workspace to auto-load GST, bank, MCA, "
            "ITR, and CIBIL data from the corporate data lake."
        )
        db_toggle = st.toggle("Use Databricks as data source", value=False)
        if db_toggle:
            db_gstin = st.text_input(
                "GSTIN for auto-load",
                value=st.session_state.get("company_info", {}).get("gstin", ""),
            )
            if st.button("▶ Load from Databricks"):
                with st.spinner("Connecting to Databricks…"):
                    try:
                        from ingestion.databricks_connector import DatabricksConnector
                        connector = DatabricksConnector()
                        status    = connector.get_connection_status()
                        gst_dfs   = connector.load_gst(db_gstin)
                        bank_df   = connector.load_bank_statements()
                        gst_report = GSTReconciler().reconcile(
                            gst_dfs["gstr2a"], gst_dfs["gstr3b"]
                        )
                        st.session_state.gst_data  = gst_report
                        st.session_state.bank_data = BankAnalyzer().analyze(
                            bank_df, gst_annual_turnover=None
                        )
                        mode_str = status.get("mode", "simulation")
                        st.success(
                            f"✅ Data loaded from Databricks ({mode_str} mode). "
                            f"GST invoices: {len(gst_dfs['gstr2a'])}"
                        )
                        if mode_str == "simulation":
                            st.info(
                                "🔬 Running in **simulation mode**. "
                                "Set `DATABRICKS_WORKSPACE_URL` and `DATABRICKS_ACCESS_TOKEN` "
                                "in `.env` to connect to a real workspace."
                            )
                    except Exception as exc:
                        st.error(f"❌ Databricks error: {exc}")
        else:
            st.caption("Configure `DATABRICKS_WORKSPACE_URL` in `.env` to enable.")

    # ── Status summary ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Ingestion Status")
    status_cols = st.columns(6)
    status_cols[0].metric("Company Details",
        "✅ Set"        if st.session_state.get("company_info") else "⬜ Pending")
    status_cols[1].metric("Financials",
        "✅ Parsed"     if st.session_state.get("financials")   else "⬜ Pending")
    status_cols[2].metric("GST Data",
        "✅ Reconciled" if st.session_state.get("gst_data")     else "⬜ Pending")
    status_cols[3].metric("Bank Data",
        "✅ Analyzed"   if st.session_state.get("bank_data")    else "⬜ Pending")
    status_cols[4].metric("ITR",
        "✅ Parsed"     if st.session_state.get("itr_data")     else "⬜ Pending")
    status_cols[5].metric("Databricks",
        "✅ Connected"  if (
            st.session_state.get("gst_data") and st.session_state.get("bank_data")
        ) else "⬜ Pending")
