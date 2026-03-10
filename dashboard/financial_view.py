"""
dashboard/financial_view.py
============================
Financial Analysis Dashboard Page

Displays computed financial ratios, trend charts, scorecard table, and
Five-Cs + ML credit scores.

Rendered by app.py when the user selects "📊 Financial Analysis".
"""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.financial_ratios import RatioEngine
from analytics.anomaly_detection import AnomalyDetector
from scoring.five_cs_model import FiveCsModel, FiveCsInputs
from scoring.ml_credit_model import CreditMLModel

logger = logging.getLogger(__name__)

_anomaly_detector = AnomalyDetector()
_five_cs_model    = FiveCsModel()
_ml_model         = CreditMLModel()


def render_financial_page() -> None:
    """Main render function for the financial analysis page."""
    st.markdown("## 📊 Financial Analysis & Credit Scoring")

    fin = st.session_state.get("financials")
    if fin is None:
        st.info("📤 Please upload and parse financial documents on the **Document Upload** tab first.")
        return

    # ── Key figures overview ───────────────────────────────────────────────────
    st.markdown("### 🔢 Key Figures")
    kf = fin.key_figures
    cols = st.columns(5)
    metrics = [
        ("Revenue", kf.get("revenue", 0), "₹"),
        ("Net Profit", kf.get("pat", 0), "₹"),
        ("EBITDA", kf.get("ebitda", 0), "₹"),
        ("Total Assets", kf.get("total_assets", 0), "₹"),
        ("Total Debt", kf.get("total_debt", 0), "₹"),
    ]
    for col, (label, value, prefix) in zip(cols, metrics):
        col.metric(label, f"{prefix}{value:,.0f}")

    st.markdown("---")

    # ── Compute ratios ─────────────────────────────────────────────────────────
    engine = RatioEngine(key_figures=kf)
    ratio_result = engine.compute()
    st.session_state.ratio_result = ratio_result

    st.markdown("### 📋 Financial Ratio Scorecard")
    scorecard = ratio_result.scorecard
    if not scorecard.empty:
        # Colorful table via Streamlit
        def _highlight(row: pd.Series) -> list[str]:
            status = row.get("Status", "")
            if "✅" in status:
                return ["background-color: #dcfce7"] * len(row)
            elif "⚠️" in status:
                return ["background-color: #fef9c3"] * len(row)
            elif "❌" in status:
                return ["background-color: #fee2e2"] * len(row)
            return [""] * len(row)
        st.dataframe(
            scorecard.style.apply(_highlight, axis=1),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("Scorecard could not be computed.")

    # ── DSCR & D/E alerts ─────────────────────────────────────────────────────
    if ratio_result.has_debt_service_risk:
        st.error(f"🚨 DSCR = {ratio_result.dscr:.2f} — Below minimum threshold. Debt service risk is HIGH.")
    if ratio_result.leverage_risk:
        de = ratio_result.all_ratios.get("debt_to_equity", 0)
        st.warning(f"⚠ D/E Ratio = {de:.2f} — Exceeds maximum threshold.")

    st.markdown("---")

    # ── Radar chart of key ratios ─────────────────────────────────────────────
    st.markdown("### 🕸️ Ratio Radar Chart")
    radar_metrics = {
        "DSCR":        min((ratio_result.dscr or 0) / 2 * 100, 100),
        "Current Ratio": min((ratio_result.all_ratios.get("current_ratio") or 0) / 2 * 100, 100),
        "EBITDA Margin": min(abs(ratio_result.all_ratios.get("ebitda_margin") or 0), 100),
        "ICR":           min((ratio_result.all_ratios.get("interest_coverage") or 0) / 5 * 100, 100),
        "ROE":           min(abs(ratio_result.all_ratios.get("roe") or 0), 100),
    }
    categories = list(radar_metrics.keys())
    values     = list(radar_metrics.values()) + [list(radar_metrics.values())[0]]
    categories_closed = categories + [categories[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values, theta=categories_closed,
        fill="toself", fillcolor="rgba(14,165,233,0.2)",
        line=dict(color="#0ea5e9", width=2),
        name="Ratios",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=350,
        margin=dict(l=40, r=40, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Anomaly detection ──────────────────────────────────────────────────────
    st.markdown("### 🔍 Anomaly Detection")
    all_data = pd.concat([fin.balance_sheet, fin.profit_and_loss], ignore_index=True)
    numeric_df = all_data.select_dtypes(include=["number"])
    if not numeric_df.empty:
        anom_result = _anomaly_detector.run(numeric_df)
        if anom_result.alerts:
            with st.expander(f"⚠ {len(anom_result.alerts)} anomalies detected (score: {anom_result.anomaly_score:.0f}/100)"):
                for alert in anom_result.alerts:
                    badge = "🔴" if alert.severity == "high" else "🟡"
                    st.markdown(f"{badge} **{alert.metric}** ({alert.method}): {alert.description}")
        else:
            st.success("✅ No significant anomalies detected in financial data.")
    else:
        st.info("Insufficient numeric data for anomaly detection.")

    st.markdown("---")

    # ── Five Cs & ML Scoring panel ─────────────────────────────────────────────
    st.markdown("### 🎯 Credit Scoring")
    with st.form("five_cs_form"):
        st.markdown("**Provide additional context for scoring:**")
        c1, c2, c3 = st.columns(3)
        with c1:
            years_biz   = st.number_input("Years in Business", 0, 100, 5)
            lit_risk    = st.selectbox("Litigation Risk", ["LOW", "MEDIUM", "HIGH", "CRITICAL"])
        with c2:
            promoter_stake = st.slider("Promoter Stake %", 0, 100, 51)
            collateral_cover = st.number_input("Collateral Cover Ratio", 0.0, 5.0, 1.5, 0.1)
        with c3:
            collateral_type = st.selectbox("Collateral Type", ["land", "plant", "stocks", "guarantee", "none"])
            industry_outlook = st.selectbox("Industry Outlook", ["positive", "neutral", "negative"])

        submitted = st.form_submit_button("🚀 Compute Credit Score", type="primary")

    if submitted:
        bank_data = st.session_state.get("bank_data")
        research  = st.session_state.get("research_results", {})

        inputs = FiveCsInputs(
            years_in_business=years_biz,
            litigation_risk_level=lit_risk,
            news_sentiment_score=research.get("sentiment_score", 0.0),
            promoter_experience_years=years_biz,
            regulatory_compliance_score=research.get("regulatory_compliance", 100.0),
            dscr=ratio_result.dscr,
            revenue_cagr_pct=0.0,
            ebitda_margin_pct=ratio_result.all_ratios.get("ebitda_margin") or 0.0,
            net_profit_margin_pct=ratio_result.all_ratios.get("net_profit_margin") or 0.0,
            bank_risk_score=bank_data.risk_score if bank_data else 0.0,
            debt_to_equity=ratio_result.all_ratios.get("debt_to_equity"),
            net_worth=kf.get("equity", 0),
            promoter_stake_pct=float(promoter_stake),
            collateral_cover_ratio=float(collateral_cover),
            collateral_type=collateral_type,
            industry_outlook=industry_outlook,
        )
        five_cs = _five_cs_model.score(inputs)
        st.session_state.credit_score = five_cs

        # ML probability of default
        feature_dict = {
            "dscr": ratio_result.dscr or 0,
            "debt_to_equity": ratio_result.all_ratios.get("debt_to_equity") or 0,
            "current_ratio": ratio_result.all_ratios.get("current_ratio") or 0,
            "net_profit_margin": ratio_result.all_ratios.get("net_profit_margin") or 0,
            "ebitda_margin": ratio_result.all_ratios.get("ebitda_margin") or 0,
            "five_cs_character": five_cs.breakdown.get("character", 0),
            "five_cs_capacity":  five_cs.breakdown.get("capacity", 0),
            "five_cs_capital":   five_cs.breakdown.get("capital", 0),
            "five_cs_collateral":five_cs.breakdown.get("collateral", 0),
            "five_cs_conditions":five_cs.breakdown.get("conditions", 0),
        }
        pd_prob = _ml_model.predict_proba(feature_dict)

        # ── Display results ────────────────────────────────────────────────────
        res_cols = st.columns(3)
        res_cols[0].metric("🎯 Credit Score", f"{five_cs.composite_score:.1f} / 100")
        res_cols[1].metric("📊 Credit Grade", five_cs.grade)
        decision_color = {"APPROVE": "success", "CONDITIONAL": "warning", "REJECT": "error"}
        getattr(st, decision_color.get(five_cs.decision, "info"))(
            f"**Decision: {five_cs.decision}**"
        )
        res_cols[2].metric("🤖 ML Default Prob.", f"{pd_prob:.1%}")

        with st.expander("📝 Detailed Explanation"):
            for line in five_cs.explanation:
                st.text(line)
