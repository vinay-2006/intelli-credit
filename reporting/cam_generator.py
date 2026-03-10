"""
reporting/cam_generator.py
===========================
Credit Appraisal Memo (CAM) Generator

Renders a structured, bank-grade PDF using:
  - Jinja2  → HTML rendering with a professional template
  - WeasyPrint → HTML-to-PDF conversion (A4, paginated)

Seven required sections
-----------------------
  1  Executive Summary
  2  Company Overview
  3  Financial Analysis
  4  Research Findings
  5  Fraud Detection Insights
  6  Credit Score Explanation  (Five Cs + SHAP NL)
  7  Loan Recommendation

Public API
----------
    generator = CAMGenerator()
    pdf_bytes = generator.generate(cam_data)

    # Convenience builder from typed module outputs:
    cam_data = CAMGenerator.build_cam_data(
        company_name, cin, gstin, loan_amount,
        ratio_result    = ratio_result,       # RatioResult
        gst_summary     = gst_result,         # dict
        bank_summary    = bank_result,        # dict
        research_result = research_pkg,       # ResearchPackage / dict
        fraud_result    = fraud_report,       # FraudGraphReport / dict
        five_cs_result  = five_cs_result,     # FiveCsResult
        ml_score        = ml_score_dict,      # dict from CreditMLModel.score()
        shap_result     = shap_result,        # ExplanationResult / None
        prepared_by     = "Credit Officer",
        conditions      = "...",
        remarks         = "...",
    )
    pdf_bytes = generator.generate(cam_data)
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from jinja2 import Environment, FileSystemLoader, select_autoescape

try:
    from config.settings import settings as _settings
    _TEMPLATE_DIR  = _settings.cam_template_path.parent
    _OUTPUT_DIR    = _settings.report_output_dir
    _APP_VERSION   = getattr(_settings, "app_version", "1.0.0")
except Exception:
    _TEMPLATE_DIR  = Path(__file__).parent / "templates"
    _OUTPUT_DIR    = Path("reports")
    _APP_VERSION   = "1.0.0"

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# CAMGenerator
# ══════════════════════════════════════════════════════════════════════════════

class CAMGenerator:
    """
    Generates a professional Credit Appraisal Memo as a PDF.

    Parameters
    ----------
    template_dir : Path, optional
        Directory containing ``cam_template.html``.
    output_dir : Path, optional
        Directory where output PDFs are saved.
    """

    def __init__(
        self,
        template_dir: Optional[Path] = None,
        output_dir:   Optional[Path] = None,
    ) -> None:
        self.template_dir = template_dir or _TEMPLATE_DIR
        self.output_dir   = output_dir   or _OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=select_autoescape(["html", "xml"]),
        )
        # Custom filter: format float safely
        self._env.filters["fmt_float"] = lambda v, n=2: (
            f"{v:.{n}f}" if isinstance(v, (int, float)) else str(v or "N/A")
        )
        self._env.filters["fmt_pct"] = lambda v: (
            f"{v:.1f}%" if isinstance(v, (int, float)) else str(v or "N/A")
        )

    # ── Main entry point ──────────────────────────────────────────────────────

    def generate(self, cam_data: Dict) -> bytes:
        """
        Render the Jinja2 template and convert to PDF.

        Parameters
        ----------
        cam_data : dict
            Full context dict (use ``build_cam_data`` to construct it).

        Returns
        -------
        bytes
            Raw PDF bytes (ready for Streamlit download or disk storage).
        """
        # Inject metadata
        cam_data.setdefault("prepared_date", datetime.now().strftime("%d %B %Y"))
        cam_data.setdefault("prepared_time", datetime.now().strftime("%H:%M"))
        cam_data.setdefault("prepared_by",   "Intelli-Credit System")
        cam_data.setdefault("app_version",   _APP_VERSION)

        template     = self._env.get_template("cam_template.html")
        rendered_html = template.render(**cam_data)

        pdf_bytes = self._html_to_pdf(rendered_html)

        # Persist to disk
        safe_name = (cam_data.get("company_name", "company") or "company").replace(" ", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path  = self.output_dir / f"{safe_name}_CAM_{timestamp}.pdf"
        out_path.write_bytes(pdf_bytes)
        logger.info("CAM PDF generated: %s  (%d bytes)", out_path, len(pdf_bytes))

        return pdf_bytes

    def render_html(self, cam_data: Dict) -> str:
        """Render the template to HTML string (useful for preview/testing)."""
        cam_data.setdefault("prepared_date", datetime.now().strftime("%d %B %Y"))
        cam_data.setdefault("prepared_time", datetime.now().strftime("%H:%M"))
        cam_data.setdefault("prepared_by",   "Intelli-Credit System")
        cam_data.setdefault("app_version",   _APP_VERSION)
        return self._env.get_template("cam_template.html").render(**cam_data)

    # ── HTML → PDF ────────────────────────────────────────────────────────────

    @staticmethod
    def _html_to_pdf(html: str) -> bytes:
        """
        Convert rendered HTML to PDF bytes using WeasyPrint.
        Falls back to UTF-8-encoded HTML if WeasyPrint is unavailable.
        """
        try:
            from weasyprint import HTML as WeasyHTML
            return WeasyHTML(string=html).write_pdf()
        except ImportError:
            logger.warning(
                "WeasyPrint not installed — returning HTML bytes. "
                "Install: pip install weasyprint"
            )
            return html.encode("utf-8")
        except Exception as exc:
            logger.error("WeasyPrint error: %s — returning HTML fallback.", exc)
            return html.encode("utf-8")

    # ── Convenience builder ───────────────────────────────────────────────────

    @staticmethod
    def build_cam_data(
        company_name:    str,
        cin:             str = "",
        gstin:           str = "",
        loan_amount:     float = 0.0,
        industry:        str = "",
        constitution:    str = "",
        promoters:       Optional[List[str]] = None,
        vintage_years:   int = 0,
        # Financial
        ratio_result:    Any = None,
        gst_summary:     Optional[Dict] = None,
        bank_summary:    Optional[Dict] = None,
        # Research
        research_result: Any = None,
        # Fraud
        fraud_result:    Any = None,
        # Scoring
        five_cs_result:  Any = None,
        ml_score:        Optional[Dict] = None,
        shap_result:     Any = None,
        # NEW: Loan recommendation + qualitative
        loan_recommendation: Any = None,   # scoring.loan_recommender.LoanRecommendation
        qualitative_result:  Any = None,   # scoring.qualitative_adjuster.QualitativeResult
        # Recommendation metadata
        prepared_by:     str = "Credit Officer",
        conditions:      Optional[str] = None,
        remarks:         Optional[str] = None,
        loan_tenure_months: int = 0,
        loan_purpose:    str = "",
    ) -> Dict:
        """
        Assemble a ``cam_data`` dict from typed module outputs.

        All heavy objects are safely serialised to primitives/dicts that
        the Jinja2 template can render.  Missing inputs produce graceful
        N/A placeholders.
        """

        # ── 1. Company Overview ───────────────────────────────────────────────
        company = {
            "name":         company_name,
            "cin":          cin  or "N/A",
            "gstin":        gstin or "N/A",
            "industry":     industry or "N/A",
            "constitution": constitution or "N/A",
            "promoters":    promoters or [],
            "vintage_years": vintage_years,
            "loan_amount":  f"₹ {loan_amount:,.2f}" if loan_amount else "N/A",
            "loan_purpose": loan_purpose or "N/A",
            "loan_tenure":  f"{loan_tenure_months} months" if loan_tenure_months else "N/A",
        }

        # ── 2. Financial ratios scorecard ─────────────────────────────────────
        financial_ratios_rows: List[Dict] = []
        key_ratios: Dict = {}
        debt_service_risk  = False
        leverage_risk      = False

        if ratio_result is not None:
            # RatioResult object
            if hasattr(ratio_result, "scorecard") and not ratio_result.scorecard.empty:
                financial_ratios_rows = ratio_result.scorecard.to_dict(orient="records")
            if hasattr(ratio_result, "all_ratios"):
                key_ratios = {
                    k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in ratio_result.all_ratios.items() if v is not None
                }
            debt_service_risk = getattr(ratio_result, "has_debt_service_risk", False)
            leverage_risk     = getattr(ratio_result, "leverage_risk",          False)
        elif isinstance(ratio_result, dict):
            key_ratios = ratio_result

        # ── 3. GST summary ────────────────────────────────────────────────────
        gst_data: Dict = {}
        if gst_summary is not None:
            gst_data = gst_summary if isinstance(gst_summary, dict) else {}
            if hasattr(gst_summary, "summary"):
                gst_data = gst_summary.summary

        # ── 4. Bank summary ───────────────────────────────────────────────────
        bank_data: Dict = {}
        if bank_summary is not None:
            if isinstance(bank_summary, dict):
                bank_data = bank_summary
            else:
                bank_data = {
                    "Average Bank Balance":  getattr(bank_summary, "abb", "N/A"),
                    "Credit Turnover":       getattr(bank_summary, "credit_turnover", "N/A"),
                    "Cheque Bounce Count":   getattr(bank_summary, "bounce_count", "N/A"),
                    "Bank Risk Score":       getattr(bank_summary, "risk_score", "N/A"),
                }

        # ── 5. Research findings ──────────────────────────────────────────────
        research: Dict = {}
        red_flags: List[str] = []

        if research_result is not None:
            if isinstance(research_result, dict):
                research = research_result
            else:
                if hasattr(research_result, "to_json"):
                    research = research_result.to_json()
                red_flags = getattr(research_result, "red_flags", [])

        # ── 6. Fraud detection ────────────────────────────────────────────────
        fraud: Dict = {
            "fraud_score":        0.0,
            "has_cycles":         False,
            "suspicious_cycles":  [],
            "dominant_entities":  [],
            "shell_candidates":   [],
            "flags":              [],
            "total_nodes":        0,
            "total_edges":        0,
        }

        if fraud_result is not None:
            if isinstance(fraud_result, dict):
                fraud.update(fraud_result)
            else:
                # FraudGraphReport object
                fraud.update({
                    "fraud_score":       round(getattr(fraud_result, "fraud_score", 0.0), 4),
                    "has_cycles":        getattr(fraud_result, "has_circular_trading", False),
                    "suspicious_cycles": getattr(fraud_result, "suspicious_cycles", []),
                    "dominant_entities": getattr(fraud_result, "dominant_entities", []),
                    "shell_candidates":  getattr(fraud_result, "shell_candidates", []),
                    "flags":             getattr(fraud_result, "flags", []),
                    "total_nodes":       getattr(fraud_result, "total_nodes", 0),
                    "total_edges":       getattr(fraud_result, "total_edges", 0),
                    "suspicious_scc_count": getattr(fraud_result, "suspicious_scc_count", 0),
                })

        fraud_risk_label = _fraud_risk_label(fraud.get("fraud_score", 0.0))

        # ── 7. Five Cs credit score ───────────────────────────────────────────
        five_cs: Dict = {
            "composite_score": 0.0,
            "credit_score":    0,
            "grade":           "N/A",
            "decision":        "N/A",
            "risk_category":   "N/A",
            "breakdown":       {},
            "explanation":     [],
        }

        if five_cs_result is not None:
            if isinstance(five_cs_result, dict):
                five_cs.update(five_cs_result)
            else:
                five_cs.update({
                    "composite_score": getattr(five_cs_result, "composite_score", 0.0),
                    "credit_score":    getattr(five_cs_result, "credit_score",    0),
                    "grade":           getattr(five_cs_result, "grade",           "N/A"),
                    "decision":        getattr(five_cs_result, "decision",        "N/A"),
                    "risk_category":   getattr(five_cs_result, "risk_category",   "N/A"),
                    "breakdown":       getattr(five_cs_result, "breakdown",       {}),
                    "explanation":     getattr(five_cs_result, "explanation",     []),
                })

        # ── 8. ML model score ─────────────────────────────────────────────────
        ml: Dict = {
            "credit_score":        five_cs.get("credit_score", 0),
            "default_probability": 0.0,
            "pd_pct":              "N/A",
            "risk_category":       "N/A",
        }
        if ml_score is not None:
            ml.update(ml_score if isinstance(ml_score, dict) else {})
            if "default_probability" in ml:
                ml["pd_pct"] = f"{ml['default_probability'] * 100:.1f}%"

        # ── 9. SHAP explanation ───────────────────────────────────────────────
        shap: Dict = {
            "natural_language_summary": "",
            "top_risk_drivers":         [],
            "top_mitigating_factors":   [],
            "predicted_proba":          None,
            "source":                   "N/A",
        }
        if shap_result is not None:
            if isinstance(shap_result, dict):
                shap.update(shap_result)
            elif hasattr(shap_result, "to_json"):
                shap.update(shap_result.to_json())
            else:
                shap.update({
                    "natural_language_summary": getattr(shap_result, "natural_language_summary", ""),
                    "predicted_proba":          getattr(shap_result, "predicted_proba", None),
                    "source":                   getattr(shap_result, "source", "N/A"),
                })

        # ── 10. Loan Recommendation (NEW) ─────────────────────────────────────
        loan_rec: Dict = {
            "decision":             five_cs.get("decision", "N/A"),
            "recommended_limit":    loan_amount,
            "recommended_limit_fmt": f"₹ {loan_amount/1e7:.2f} Cr" if loan_amount else "N/A",
            "interest_rate_pct":    0.0,
            "tenor_months":         loan_tenure_months,
            "rationale":            "",
            "conditions_list":      [],
            "rejection_reasons":    [],
            "base_rate_pct":        9.5,
            "spread_pct":           0.0,
            "default_probability":  ml.get("default_probability", 0.0),
            "risk_category":        ml.get("risk_category", "N/A"),
        }
        if loan_recommendation is not None:
            if isinstance(loan_recommendation, dict):
                loan_rec.update(loan_recommendation)
            else:
                lr = loan_recommendation
                loan_rec.update({
                    "decision":             getattr(lr, "decision",             loan_rec["decision"]),
                    "recommended_limit":    getattr(lr, "recommended_limit",    0.0),
                    "recommended_limit_fmt": getattr(lr, "fmt_limit", lambda: "N/A")(),
                    "interest_rate_pct":    getattr(lr, "interest_rate_pct",    0.0),
                    "tenor_months":         getattr(lr, "tenor_months",         60),
                    "rationale":            getattr(lr, "rationale",            ""),
                    "conditions_list":      getattr(lr, "conditions",           []),
                    "rejection_reasons":    getattr(lr, "rejection_reasons",    []),
                    "base_rate_pct":        getattr(lr, "base_rate_pct",        9.5),
                    "spread_pct":           getattr(lr, "spread_pct",           0.0),
                })

        # ── 11. Qualitative Adjustments (NEW) ─────────────────────────────────
        qual: Dict = {
            "summary":      "",
            "signal_count": 0,
            "score_deltas": {},
            "llm_used":     False,
            "signals":      [],
        }
        if qualitative_result is not None:
            if isinstance(qualitative_result, dict):
                qual.update(qualitative_result)
            elif hasattr(qualitative_result, "to_json"):
                qual.update(qualitative_result.to_json())
            else:
                qual.update({
                    "summary":      getattr(qualitative_result, "llm_summary",   ""),
                    "signal_count": getattr(qualitative_result, "signal_count",  0),
                    "score_deltas": getattr(qualitative_result, "score_deltas",  {}),
                    "llm_used":     getattr(qualitative_result, "llm_used",     False),
                })

        # ── Assemble final context dict ────────────────────────────────────────
        return {
            # Meta
            "company_name":     company_name,
            "prepared_by":      prepared_by,
            # Section data
            "company":          company,
            "key_ratios":       key_ratios,
            "financial_ratios": financial_ratios_rows,
            "debt_service_risk": debt_service_risk,
            "leverage_risk":     leverage_risk,
            "gst_summary":      gst_data,
            "bank_summary":     bank_data,
            "research":         research,
            "red_flags":        red_flags,
            "fraud":            fraud,
            "fraud_risk_label": fraud_risk_label,
            "five_cs":          five_cs,
            "ml":               ml,
            "shap":             shap,
            "loan_rec":         loan_rec,      # NEW
            "qual":             qual,          # NEW
            "conditions":       conditions or "",
            "remarks":          remarks or "",
            # Convenience shortcuts
            "grade":    five_cs.get("grade",    "N/A"),
            "decision": loan_rec.get("decision", five_cs.get("decision", "N/A")),
            "ml_pd":    ml.get("pd_pct",        "N/A"),
        }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fraud_risk_label(score: float) -> str:
    if score >= 0.70:
        return "CRITICAL"
    if score >= 0.40:
        return "HIGH"
    if score >= 0.15:
        return "MODERATE"
    return "LOW"
