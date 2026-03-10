"""
dashboard/research_view.py
===========================
Research Intelligence Dashboard Page

Triggers the ResearchOrchestrator pipeline and displays:
  - News article list with sentiment badges
  - Litigation case summary
  - Regulatory compliance status
  - Consolidated red flags

Rendered by app.py when the user selects "🔍 Research Intelligence".
"""

from __future__ import annotations

import logging

import streamlit as st

from research.orchestrator import ResearchOrchestrator

logger = logging.getLogger(__name__)
_orchestrator = ResearchOrchestrator()


def render_research_page() -> None:
    """Main render function for the research intelligence page."""
    st.markdown("## 🔍 Research Intelligence")

    company_data = st.session_state.get("company_data", {})
    company_name = company_data.get("name", "")
    cin          = company_data.get("cin", "")
    gstin        = company_data.get("gstin", "")
    promoters    = company_data.get("promoter_names", [])

    if not company_name:
        st.info("📤 Please enter company details on the **Document Upload** tab first.")
        return

    st.markdown(f"**Researching:** {company_name}")

    if st.button("🚀 Run Full Research Pipeline", type="primary"):
        with st.spinner("Running news, litigation, and regulatory checks (parallel)…"):
            try:
                package = _orchestrator.run(
                    company_name=company_name,
                    cin=cin or None,
                    gstin=gstin or None,
                    promoter_names=promoters or None,
                )
                st.session_state.research_results = package
                st.success("✅ Research complete!")
            except Exception as exc:
                st.error(f"Research pipeline error: {exc}")
                logger.error("Research pipeline failed: %s", exc)

    package = st.session_state.get("research_results")
    if package is None:
        return

    # ── Overall risk banner ────────────────────────────────────────────────────
    risk_colors = {"LOW": "success", "MEDIUM": "warning", "HIGH": "error", "CRITICAL": "error"}
    getattr(st, risk_colors.get(package.overall_risk, "info"))(
        f"**Overall Research Risk: {package.overall_risk}** "
        f"(Composite Score: {package.composite_score:.1f}/100)"
    )

    # ── Red flags ─────────────────────────────────────────────────────────────
    if package.red_flags:
        with st.expander(f"🚩 {len(package.red_flags)} Red Flag(s)", expanded=True):
            for flag in package.red_flags:
                st.markdown(f"- {flag}")

    st.markdown("---")

    # ── News ──────────────────────────────────────────────────────────────────
    with st.expander("📰 News Intelligence", expanded=True):
        news = package.news
        if news is None:
            st.info("News data unavailable.")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Articles", len(news.articles))
            col2.metric("Positive", news.positive_count)
            col3.metric("Negative", news.negative_count)

            sentiment_label = (
                "🟢 Positive" if news.sentiment_score > 0.2
                else "🔴 Negative" if news.sentiment_score < -0.2
                else "🟡 Neutral"
            )
            st.markdown(f"**Sentiment:** {sentiment_label} ({news.sentiment_score:.2f})")

            if news.articles:
                st.markdown("**Recent Articles:**")
                for article in news.articles[:10]:
                    badge = {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}.get(
                        article.sentiment, "⚪"
                    )
                    st.markdown(
                        f"{badge} [{article.title}]({article.url}) "
                        f"<span style='color:#94a3b8;font-size:0.8rem;'>— {article.source}</span>",
                        unsafe_allow_html=True,
                    )

    # ── Litigation ────────────────────────────────────────────────────────────
    with st.expander("⚖ Litigation Summary"):
        lit = package.litigation
        if lit is None:
            st.info("Litigation data unavailable.")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Cases Found", len(lit.cases))
            col2.metric("Pending Cases", lit.pending_count)
            col3.metric("Criminal Cases", lit.criminal_count)

            risk_badge = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}
            st.markdown(
                f"**Litigation Risk:** {risk_badge.get(lit.risk_level,'⚪')} "
                f"{lit.risk_level} ({lit.risk_score:.0f}/100)"
            )
            if lit.summary_text:
                st.caption(lit.summary_text)

            if lit.cases:
                import pandas as pd
                case_df = pd.DataFrame([
                    {
                        "Case Ref": c.case_ref[:20],
                        "Court": c.court[:30],
                        "Type": c.case_type,
                        "Status": c.status,
                        "Description": c.description[:80] + "…" if len(c.description) > 80 else c.description,
                    }
                    for c in lit.cases[:15]
                ])
                st.dataframe(case_df, use_container_width=True, hide_index=True)

    # ── Regulatory ────────────────────────────────────────────────────────────
    with st.expander("🏛 Regulatory & MCA Status"):
        reg = package.regulatory
        if reg is None:
            st.info("Regulatory data unavailable.")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Compliance Score", f"{reg.compliance_score:.0f}/100")
            col2.metric("GSTIN Valid", "✅ Yes" if reg.gst_valid else "❌ No")
            col3.metric("Open Charges", len(reg.open_charges))

            company_status = reg.mca_status.get("company_status", "Unknown")
            status_icon = "✅" if company_status.lower() == "active" else "⚠"
            st.markdown(f"**MCA Status:** {status_icon} {company_status}")

            if reg.directors:
                st.markdown("**Directors:**")
                import pandas as pd
                dir_df = pd.DataFrame([
                    {
                        "DIN": d.din,
                        "Name": d.name,
                        "Designation": d.designation,
                        "Disqualified": "🚨 Yes" if d.disqualified else "✅ No",
                    }
                    for d in reg.directors
                ])
                st.dataframe(dir_df, use_container_width=True, hide_index=True)

            if reg.debarment_flags:
                for flag in reg.debarment_flags:
                    st.error(flag)
