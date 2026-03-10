"""
dashboard/shap_view.py
=======================
AI Explainability Dashboard Page

Renders SHAP-based explanations of the credit model's decision for the
currently appraised company.

Features
--------
  - SHAP waterfall plot (why this applicant got this score)
  - SHAP contribution table (sortable, downloadable)
  - Feature importance bar chart
  - CAM PDF generation and download

Rendered by app.py when the user progressive unlocks this step.
"""

from __future__ import annotations

import io
import logging

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from scoring.ml_credit_model import CreditMLModel, FEATURE_SCHEMA
from scoring.explainability import SHAPExplainer
from reporting.cam_generator import CAMGenerator

logger = logging.getLogger(__name__)

_ml_model     = CreditMLModel()
_explainer    = SHAPExplainer(ml_model=_ml_model)
_cam_generator = CAMGenerator()


def render_shap_page() -> None:
    """Main render function for the AI explainability and CAM generation page."""
    st.markdown("## 🧠 AI Explainability – SHAP Analysis")

    credit_score = st.session_state.get("credit_score")
    financials   = st.session_state.get("financials")
    company_data = st.session_state.get("company_data", {})

    if credit_score is None:
        st.info(
            "📊 Please complete the **Financial Analysis** tab first to compute "
            "a credit score before running SHAP explanations."
        )
        return

    company_name = company_data.get("name", "Unknown Company")

    # ── Build feature dict for SHAP ────────────────────────────────────────────
    ratio_result = st.session_state.get("ratio_result")
    if not ratio_result and financials and financials.key_figures:
        from analytics.financial_ratios import RatioEngine
        ratio_result = RatioEngine(key_figures=financials.key_figures).compute()

    def _safe(key: str) -> float:
        if ratio_result:
            return ratio_result.all_ratios.get(key) or 0.0
        return 0.0

    feature_dict = {feat: 0.0 for feat in FEATURE_SCHEMA}
    feature_dict.update({
        "current_ratio":           _safe("current_ratio"),
        "quick_ratio":             _safe("quick_ratio"),
        "dscr":                    ratio_result.dscr if ratio_result else 0.0,
        "debt_to_equity":          _safe("debt_to_equity"),
        "interest_coverage":       _safe("interest_coverage"),
        "net_profit_margin":       _safe("net_profit_margin"),
        "roa":                     _safe("roa"),
        "roe":                     _safe("roe"),
        "ebitda_margin":           _safe("ebitda_margin"),
        "asset_turnover":          _safe("asset_turnover"),
        "debt_to_assets":          _safe("debt_to_assets"),
        "five_cs_character":       credit_score.breakdown.get("character", 0),
        "five_cs_capacity":        credit_score.breakdown.get("capacity", 0),
        "five_cs_capital":         credit_score.breakdown.get("capital", 0),
        "five_cs_collateral":      credit_score.breakdown.get("collateral", 0),
        "five_cs_conditions":      credit_score.breakdown.get("conditions", 0),
    })

    # ── Run SHAP ───────────────────────────────────────────────────────────────
    if st.button("🔬 Generate SHAP Explanation", type="primary"):
        with st.spinner("Computing SHAP values…"):
            try:
                exp_result = _explainer.explain(feature_dict)
                st.session_state["shap_result"] = exp_result
            except RuntimeError as exc:
                st.warning(
                    f"No trained ML model found: {exc}\n\n"
                    "**Tip:** Train the model with historical loan data first. "
                    "The SHAP explanation uses the heuristic fallback for now."
                )
                st.session_state["shap_result"] = None
            except Exception as exc:
                st.error(f"SHAP computation error: {exc}")
                logger.error("SHAP error: %s", exc)

    shap_result = st.session_state.get("shap_result")

    if shap_result is not None:
        # ── Predicted PD ─────────────────────────────────────────────────────
        st.markdown(f"### 🎯 Predicted Default Probability: **{shap_result.predicted_proba:.1%}**")

        col1, col2 = st.columns(2)

        # ── Waterfall plot ────────────────────────────────────────────────────
        with col1:
            st.markdown("#### SHAP Waterfall Plot")
            try:
                fig_wf = shap_result.plot_waterfall(max_display=12)
                st.pyplot(fig_wf, use_container_width=True)
                plt.close(fig_wf)
            except Exception as exc:
                st.warning(f"Waterfall plot unavailable: {exc}")

        # ── Bar chart ──────────────────────────────────────────────────────
        with col2:
            st.markdown("#### Feature Contributions")
            try:
                fig_bar = shap_result.plot_bar(top_n=12)
                st.pyplot(fig_bar, use_container_width=True)
                plt.close(fig_bar)
            except Exception as exc:
                st.warning(f"Bar chart unavailable: {exc}")

        # ── Contribution table ────────────────────────────────────────────────
        st.markdown("#### Full SHAP Contribution Table")
        contrib_df = shap_result.to_dataframe()
        st.dataframe(
            contrib_df.style.background_gradient(
                subset="SHAP Contribution", cmap="RdYlGn", vmin=-0.1, vmax=0.1
            ),
            use_container_width=True,
            hide_index=True,
        )

        # ── Download ──────────────────────────────────────────────────────────
        csv_bytes = contrib_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download SHAP Contributions (CSV)",
            data=csv_bytes,
            file_name=f"{company_name}_shap.csv",
            mime="text/csv",
        )

    st.markdown("---")

    # ── CAM PDF Generation ─────────────────────────────────────────────────────
    st.markdown("### 📄 Generate Credit Appraisal Memo (CAM)")

    if credit_score is None:
        st.info("📊 Credit score not yet computed. Run scoring on the Financial Analysis section.")
        return

    col_l, col_r = st.columns(2)
    with col_l:
        conditions = st.text_area(
            "Loan Conditions / Covenants",
            placeholder="1. First charge on plant & machinery\n2. Quarterly DSCR monitoring…",
        )
    with col_r:
        remarks = st.text_area(
            "Credit Officer Remarks",
            placeholder="Company shows stable revenue growth…",
        )

    prepared_by = st.text_input("Prepared By", value="Intelli-Credit System")

    if st.button("📄 Generate CAM PDF", type="primary"):
        with st.spinner("Generating Credit Appraisal Memo PDF…"):
            try:
                # Compile all session data
                ratio_data = st.session_state.get("ratio_result")
                gst_data   = st.session_state.get("gst_data")
                bank_data  = st.session_state.get("bank_data")
                research   = st.session_state.get("research_results")
                fraud_data = st.session_state.get("fraud_data")
                
                # Derive ML probability (using SHAP result if available, otherwise raw model score)
                pd_prob = shap_result.predicted_proba if shap_result else _ml_model.predict_proba(feature_dict)
                risk_cat = credit_score.risk_category if credit_score else "N/A"
                if pd_prob >= 0.50: risk_cat = "High"
                elif pd_prob >= 0.15: risk_cat = "Medium"

                cam_data = CAMGenerator.build_cam_data(
                    company_name=company_name,
                    cin=company_data.get("cin", ""),
                    gstin=company_data.get("gstin", ""),
                    loan_amount=float(company_data.get("loan_amount", 0)),
                    promoters=company_data.get("promoter_names", []),
                    ratio_result=ratio_data,
                    gst_summary=gst_data,
                    bank_summary=bank_data,
                    research_result=research,
                    fraud_result=fraud_data,
                    five_cs_result=credit_score,
                    ml_score={"default_probability": pd_prob, "risk_category": risk_cat},
                    shap_result=shap_result,
                    prepared_by=prepared_by,
                    conditions=conditions,
                    remarks=remarks,
                )

                pdf_bytes = _cam_generator.generate(cam_data)

                st.success("✅ CAM PDF generated successfully!")
                st.download_button(
                    label="⬇ Download CAM PDF",
                    data=pdf_bytes,
                    file_name=f"{company_name.replace(' ', '_')}_CAM.pdf",
                    mime="application/pdf",
                )

            except Exception as exc:
                st.error(f"❌ CAM generation failed: {exc}")
                logger.error("CAM generation error: %s", exc)
