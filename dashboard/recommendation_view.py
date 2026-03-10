"""
dashboard/recommendation_view.py
==================================
Loan Recommendation Dashboard Page

Displays the final, explainable loan recommendation including:
  - Decision banner (APPROVE / APPROVE_WITH_CONDITIONS / REJECT)
  - Recommended limit and pricing
  - Transparent decision logic waterfall
  - Conditions Precedent list
  - Risk-adjusted pricing breakdown
  - Download button for Recommendation Summary

Session State Keys Read
-----------------------
  five_cs_result      : FiveCsResult
  ml_result           : dict
  fraud_data          : FraudGraphReport
  ratio_result        : RatioResult
  fin_data            : FinancialData
  qualitative_result  : QualitativeResult
  company_info        : dict

Session State Keys Written
--------------------------
  loan_recommendation : LoanRecommendation
  recommendation_done : bool
"""

from __future__ import annotations

import json

import streamlit as st


_DECISION_CONFIG = {
    "APPROVE":                  ("✅", "Approved",                   "success",  "#16a34a"),
    "APPROVE_WITH_CONDITIONS":  ("⚠️", "Approved with Conditions",  "warning",  "#d97706"),
    "REJECT":                   ("❌", "Rejected",                   "error",    "#dc2626"),
}


def render() -> None:
    """Render the Loan Recommendation page."""
    st.header("🏦 Loan Recommendation Engine")
    st.markdown(
        "*Transparent, rule-based loan limit and pricing recommendation "
        "using DSCR analysis, Five Cs scoring, and ML default probability.*"
    )

    # ── Gather Inputs ─────────────────────────────────────────────────────────
    company_info      = st.session_state.get("company_info", {})
    five_cs_result    = st.session_state.get("five_cs_result")
    ml_result         = st.session_state.get("ml_result", {})
    fraud_result      = st.session_state.get("fraud_data")
    ratio_result      = st.session_state.get("ratio_result")
    fin_data          = st.session_state.get("fin_data")
    qualitative_result = st.session_state.get("qualitative_result")

    requested_amount = float(company_info.get("loan_amount", 0) or 0)
    annual_revenue   = 0.0
    collateral_value = 0.0

    if fin_data is not None:
        try:
            annual_revenue = float(fin_data.key_figures.get("revenue") or 0)
        except Exception:
            pass

    # Collateral input (allow manual override)
    st.subheader("📌 Collateral & Loan Details")
    col1, col2, col3 = st.columns(3)
    with col1:
        requested_amount = st.number_input(
            "Loan Amount Requested (₹)",
            value=requested_amount or 5_00_00_000.0,
            min_value=0.0,
            step=10_00_000.0,
            format="%.0f",
            help="The amount the borrower has applied for",
        )
    with col2:
        collateral_value = st.number_input(
            "Net Realisable Value of Collateral (₹)",
            value=8_00_00_000.0,
            min_value=0.0,
            step=10_00_000.0,
            format="%.0f",
            help="Current market value of security offered (land, building, machinery)",
        )
    with col3:
        annual_revenue = st.number_input(
            "Annual Revenue (₹) — from financials",
            value=annual_revenue or 12_00_00_000.0,
            min_value=0.0,
            step=10_00_000.0,
            format="%.0f",
            help="Annual turnover / revenue from operations",
        )

    compute_btn = st.button(
        "🚀 Generate Loan Recommendation", type="primary", use_container_width=True
    )
    if not compute_btn and "loan_recommendation" not in st.session_state:
        st.info("👆 Fill in collateral and loan details above, then click Generate.")
        return

    # ── Compute Recommendation ────────────────────────────────────────────────
    with st.spinner("Computing recommendation…"):
        try:
            from scoring.loan_recommender import LoanRecommender
            recommender = LoanRecommender()
            rec = recommender.recommend(
                requested_amount=requested_amount,
                ratio_result=ratio_result,
                five_cs_result=five_cs_result,
                ml_result=ml_result,
                fraud_result=fraud_result,
                collateral_value=collateral_value,
                annual_revenue=annual_revenue,
                qualitative_result=qualitative_result,
            )
            st.session_state["loan_recommendation"] = rec
            st.session_state["recommendation_done"] = True
        except Exception as e:
            st.error(f"Recommendation failed: {e}")
            return

    rec = st.session_state["loan_recommendation"]
    icon, label, msg_type, color = _DECISION_CONFIG.get(
        rec.decision, ("❓", rec.decision, "info", "#6366f1")
    )

    # ── Decision Banner ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        f"""
        <div style="background:{color}20;border:2px solid {color};border-radius:12px;
                    padding:24px;text-align:center;margin-bottom:20px;">
            <h1 style="color:{color};margin:0;font-size:2.5rem">{icon} {label}</h1>
            <p style="color:{color};margin:8px 0 0;font-size:1.1rem;opacity:0.9;">
                {company_info.get('company_name', 'Applicant')} — Credit Decision
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Key Metrics ───────────────────────────────────────────────────────────
    if rec.decision != "REJECT":
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Recommended Limit", rec.fmt_limit())
        with m2:
            st.metric("Interest Rate", f"{rec.interest_rate_pct:.2f}% p.a.")
        with m3:
            st.metric("Tenor", f"{rec.tenor_months} months ({rec.tenor_months//12} yrs)")
        with m4:
            st.metric("Risk Category", rec.risk_category)

    # ── Rationale ─────────────────────────────────────────────────────────────
    st.subheader("📖 Decision Rationale")
    st.info(rec.rationale)

    # ── Pricing Waterfall ─────────────────────────────────────────────────────
    if rec.decision != "REJECT":
        st.subheader("💹 Interest Rate Pricing Breakdown")
        pricing_col, detail_col = st.columns([3, 2])
        with pricing_col:
            import plotly.graph_objects as go
            fig = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "total"],
                x=["Base Rate (Repo-linked)", f"Risk Spread ({rec.risk_category})", "All-In Rate"],
                y=[rec.base_rate_pct, rec.spread_pct, 0],
                connector={"line": {"color": "rgb(63, 63, 63)"}},
                increasing={"marker": {"color": "#f97316"}},
                decreasing={"marker": {"color": "#16a34a"}},
                totals={"marker": {"color": "#3b82f6"}},
                text=[f"{rec.base_rate_pct}%", f"+{rec.spread_pct}%", f"{rec.interest_rate_pct}%"],
                textposition="outside",
            ))
            fig.update_layout(
                title="Interest Rate Build-up",
                yaxis_title="Rate (%)",
                height=320,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

        with detail_col:
            st.markdown("**Pricing Components:**")
            st.write(f"- Base Rate: **{rec.base_rate_pct}%** (Repo-linked benchmark)")
            st.write(f"- Risk Spread: **+{rec.spread_pct:.2f}%** ({rec.risk_category} risk tier)")
            st.write(f"- **All-In Rate: {rec.interest_rate_pct}%** p.a.")
            st.markdown("---")
            st.write(f"- ML Default Probability: **{rec.default_probability:.1%}**")
            st.write(f"- DSCR-adjusted Capacity Limit: **₹ {rec.capacity_limit/1e7:.2f} Cr**")
            st.write(f"- Collateral Cover Limit: **₹ {rec.collateral_limit/1e7:.2f} Cr**")

    # ── Limit Constraint Waterfall ────────────────────────────────────────────
    if rec.decision != "REJECT" and rec.capacity_limit > 0:
        st.subheader("📉 Recommended Limit Determination")
        limits = {
            "Requested Amount":       requested_amount,
            "DSCR Capacity Limit":    rec.capacity_limit,
            "Collateral Cover Limit": rec.collateral_limit,
            "Recommended Limit":      rec.recommended_limit,
        }
        import plotly.graph_objects as go
        fig2 = go.Figure(go.Bar(
            x=list(limits.keys()),
            y=[v / 1e7 for v in limits.values()],
            marker_color=["#94a3b8", "#60a5fa", "#34d399", "#f97316"],
            text=[f"₹{v/1e7:.2f} Cr" for v in limits.values()],
            textposition="outside",
        ))
        fig2.update_layout(
            title="Limit Analysis (₹ Crore)",
            yaxis_title="Amount (₹ Cr)",
            height=320,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Rejection Reasons ─────────────────────────────────────────────────────
    if rec.rejection_reasons:
        st.subheader("❌ Rejection Reasons")
        for i, reason in enumerate(rec.rejection_reasons, 1):
            st.error(f"**{i}.** {reason}")
        st.info(
            "💡 The borrower may reapply after addressing the above concerns. "
            "The credit committee may reconsider with additional collateral cover "
            "or improved financials."
        )

    # ── Conditions Precedent ──────────────────────────────────────────────────
    if rec.conditions:
        st.subheader("📋 Conditions Precedent")
        for cond in rec.conditions:
            st.markdown(f"- {cond}")

    # ── JSON Download ─────────────────────────────────────────────────────────
    st.markdown("---")
    json_str = json.dumps(rec.to_json(), indent=2, default=str)
    st.download_button(
        label="⬇️ Download Recommendation JSON",
        data=json_str,
        file_name=f"loan_recommendation_{company_info.get('company_name', 'applicant').replace(' ', '_')}.json",
        mime="application/json",
        use_container_width=True,
    )
