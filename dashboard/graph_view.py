"""
dashboard/graph_view.py
========================
Network & Fraud Graph Dashboard Page

Displays:
  1. Circular trading detection graph (pyvis interactive HTML)
  2. Promoter network map (bipartite director-company graph)
  3. Anomaly alerts panel

Rendered by app.py when the user selects "🕸️ Network & Fraud Graph".
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from analytics.fraud_graph import FraudGraphDetector
from analytics.promoter_network import PromoterNetworkMapper

logger = logging.getLogger(__name__)
_fraud_detector = FraudGraphDetector()


def render_graph_page() -> None:
    """Main render function for the fraud graph and promoter network page."""
    st.markdown("## 🕸️ Network Graph & Fraud Detection")

    tab_fraud, tab_promoter = st.tabs(["🔴 Circular Trading", "👤 Promoter Network"])

    # ════════════════════════════════════════════════
    # TAB 1 – Circular Trading Detection
    # ════════════════════════════════════════════════
    with tab_fraud:
        st.markdown("### Circular Trading Graph")
        st.caption(
            "Upload a GST transaction register (CSV) to detect "
            "circular billing rings and shell entities."
        )

        txn_file = st.file_uploader(
            "Transaction Register (CSV: from_gstin, to_gstin, invoice_value)",
            type=["csv"],
            key="txn_upload",
        )

        if txn_file:
            try:
                txn_df = pd.read_csv(txn_file)
                st.success(f"Loaded {len(txn_df):,} transactions.")

                with st.spinner("Building transaction graph and detecting cycles…"):
                    report = _fraud_detector.analyze(txn_df)
                    st.session_state.fraud_data = report

                # ── Summary metrics ────────────────────────────────────────────
                mc = st.columns(4)
                mc[0].metric("Nodes (GSTINs)", report.graph.number_of_nodes())
                mc[1].metric("Edges (Transactions)", report.graph.number_of_edges())
                mc[2].metric("Circular Rings", len(report.circular_rings))
                mc[3].metric("Shell Candidates", len(report.shell_candidates))

                if report.flags:
                    for flag in report.flags:
                        st.warning(flag)
                else:
                    st.success("✅ No circular trading patterns detected.")

                # ── Risk score gauge ───────────────────────────────────────────
                st.metric("Fraud Risk Score", f"{report.risk_score:.0f} / 100")

                # ── Interactive graph ──────────────────────────────────────────
                if report.graph.number_of_nodes() > 0:
                    st.markdown("#### Interactive Transaction Graph")
                    html_content = report.render_html(height="550px")
                    components.html(html_content, height=560, scrolling=False)

                # ── Circular ring details ──────────────────────────────────────
                if report.circular_rings:
                    with st.expander(f"⚠ Detected Rings ({len(report.circular_rings)})"):
                        for i, ring in enumerate(report.circular_rings[:20], 1):
                            st.markdown(f"**Ring {i}:** {' → '.join(ring)} → *(back to start)*")

                # ── Shell candidates table ─────────────────────────────────────
                if report.shell_candidates:
                    with st.expander(f"🟠 Shell Entity Candidates ({len(report.shell_candidates)})"):
                        st.dataframe(
                            pd.DataFrame(
                                {"GSTIN": report.shell_candidates,
                                 "Signal": ["High in-flow, low out-flow"] * len(report.shell_candidates)}
                            ),
                            use_container_width=True, hide_index=True,
                        )

            except Exception as exc:
                st.error(f"Error analyzing transactions: {exc}")
                logger.error("Fraud graph error: %s", exc)
        else:
            st.info(
                "📎 Upload a transaction CSV to run the circular trading detection.\n\n"
                "**Required columns:** `from_gstin`, `to_gstin`, `invoice_value`"
            )

    # ════════════════════════════════════════════════
    # TAB 2 – Promoter Network
    # ════════════════════════════════════════════════
    with tab_promoter:
        st.markdown("### Promoter & Director Network")
        st.caption(
            "Visualise the director-company relationship network for "
            "the company under appraisal."
        )

        company_data = st.session_state.get("company_data", {})
        company_name = company_data.get("name", "Target Company")

        # Manual director entry if regulatory data not available
        reg_data = st.session_state.get("research_results")

        directors = []
        if reg_data and reg_data.regulatory and reg_data.regulatory.directors:
            directors = [
                {"din": d.din, "name": d.name, "designation": d.designation}
                for d in reg_data.regulatory.directors
            ]
            st.success(f"✅ {len(directors)} directors loaded from regulatory data.")
        else:
            st.info("No regulatory data available. Enter directors manually below.")
            raw_input = st.text_area(
                "Directors (one per line: DIN,Name,Designation)",
                placeholder="DIN00001234,Rajesh Kumar,Managing Director\nDIN00005678,Priya Sharma,Director",
            )
            if raw_input.strip():
                for line in raw_input.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        directors.append({
                            "din": parts[0],
                            "name": parts[1],
                            "designation": parts[2] if len(parts) > 2 else "Director",
                        })

        if directors and st.button("🗺 Build Promoter Network", type="primary"):
            with st.spinner("Mapping promoter-company network…"):
                mapper = PromoterNetworkMapper(primary_company=company_name)
                pn_report = mapper.build(directors)

            mc2 = st.columns(4)
            mc2[0].metric("Directors", len(pn_report.promoter_nodes))
            mc2[1].metric("Companies", sum(
                1 for _, d in pn_report.graph.nodes(data=True)
                if d.get("type") == "company"
            ))
            mc2[2].metric("Overlapping Clusters", len(pn_report.overlapping_companies))
            mc2[3].metric("Network Risk", f"{pn_report.risk_score:.0f}/100")

            if pn_report.flags:
                for flag in pn_report.flags:
                    st.warning(flag)

            # Interactive graph
            st.markdown("#### Promoter-Company Network Map")
            pn_html = pn_report.render_html(height="480px")
            components.html(pn_html, height=490, scrolling=False)

            # Top promoters by centrality
            if pn_report.central_promoters:
                st.markdown("#### Key Influencers (by Betweenness Centrality)")
                import pandas as pd
                cent_df = pd.DataFrame([
                    {
                        "Name": p.name,
                        "DIN": p.din,
                        "Companies": len(p.companies),
                        "Betweenness": f"{p.betweenness:.4f}",
                    }
                    for p in pn_report.central_promoters
                ])
                st.dataframe(cent_df, use_container_width=True, hide_index=True)
