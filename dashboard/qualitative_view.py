"""
dashboard/qualitative_view.py
==============================
Primary Insights Portal — Streamlit Dashboard Page

Allows the Credit Officer to enter qualitative field notes from:
  - Factory / site visits
  - Management interviews (Due Diligence)
  - Collateral inspection reports
  - Channel partner / banker checks
  - Personal observations

The AI (rule-based + optional LLM) analyses the notes and:
  1. Displays detected risk signals with severity badges
  2. Shows score adjustments per Five C component
  3. Generates a professional NL summary
  4. Feeds adjusted scores into the CAM

Session State Keys Written
--------------------------
  qualitative_notes      : str   — raw notes text
  qualitative_result     : QualitativeResult — structured output
  qualitative_done       : bool
"""

from __future__ import annotations

import streamlit as st


# ── Severity color map ────────────────────────────────────────────────────────
_SEV_COLOR = {
    "critical": "🔴",
    "high":     "🟠",
    "medium":   "🟡",
    "low":      "🟢",
}

_COMPONENT_ICONS = {
    "character":   "👤",
    "capacity":    "⚙️",
    "capital":     "💰",
    "collateral":  "🏛️",
    "conditions":  "🌐",
}

# ── Canned example notes ──────────────────────────────────────────────────────
_EXAMPLE_NOTES = """\
Factory Visit (15 Feb 2024):
- Factory found operating at 35% capacity. Reason given: seasonal demand slowdown.
- Equipment appears dated (2008 vintage). Some machines under maintenance.
- Labour headcount was 80 vs 120 as reported in staff strength. Labour union issues noted.
- Promoter was cooperative and transparent during the visit.

Management Interview:
- MD Mr. Rajesh Kumar has 18 years of industry experience, good track record.
- Company has a confirmed export order worth ₹8 Cr from a UAE buyer (seen PO copy).
- No previous default with any lender as confirmed by banker interaction.

Collateral Inspection:
- Factory land and building valued at ₹12 Cr by bank-approved valuer.
- No encumbrance certificate issues found. Title is clear.

Risk Observations:
- Sector is facing headwinds due to Chinese competition in export markets.
- One competitor received a GST notice last quarter (industry-level risk).
"""


def render() -> None:
    """Render the Primary Insights portal."""
    st.header("📋 Primary Insights — Field Notes Portal")
    st.markdown(
        "*Enter qualitative observations from factory visits, management interviews, "
        "and collateral inspections. The AI will analyse and adjust credit scores.*"
    )

    # ── Input Panel ───────────────────────────────────────────────────────────
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("📄 Load Example Notes", use_container_width=True):
            st.session_state["qualitative_notes_input"] = _EXAMPLE_NOTES

    notes_key = "qualitative_notes_input"
    notes = st.text_area(
        "Credit Officer Field Notes",
        value=st.session_state.get(notes_key, ""),
        height=320,
        placeholder="Enter observations from factory visit, management DD, collateral inspection...",
        key=notes_key,
        help="Write in plain English. The AI will identify risks and positives automatically.",
    )

    company_name = ""
    if "company_info" in st.session_state:
        company_name = st.session_state["company_info"].get("company_name", "")

    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        analyse_btn = st.button(
            "🧠 Analyse Notes with AI", type="primary", use_container_width=True
        )
    with col_b:
        skip_btn = st.button(
            "⏭ Skip — No Field Notes", use_container_width=True
        )

    if skip_btn:
        st.session_state["qualitative_notes"] = ""
        st.session_state["qualitative_result"] = None
        st.session_state["qualitative_done"] = True
        st.info("Qualitative notes skipped. Continuing without primary insights adjustment.")
        return

    if not analyse_btn:
        _show_hint_panel()
        return

    if not notes.strip():
        st.warning("⚠️ Please enter some field notes before analysing.")
        return

    # ── Analysis ──────────────────────────────────────────────────────────────
    st.session_state["qualitative_notes"] = notes

    with st.spinner("🔍 Analysing field notes…"):
        try:
            from scoring.qualitative_adjuster import QualitativeAdjuster
            adjuster = QualitativeAdjuster()
            result = adjuster.process(notes, company_name=company_name)
            st.session_state["qualitative_result"] = result
            st.session_state["qualitative_done"] = True
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            return

    # ── Results Display ───────────────────────────────────────────────────────
    st.success("✅ Analysis complete!")

    # Summary card
    st.subheader("📝 AI Summary")
    st.info(result.llm_summary)
    if result.llm_used:
        st.caption("✨ Enhanced with LLM semantic analysis")
    else:
        st.caption("📐 Rule-based signal detection (add OpenAI/Gemini API key for richer analysis)")

    # Score adjustments
    if result.score_deltas:
        st.subheader("⚖️ Five Cs Score Adjustments")
        cols = st.columns(len(result.score_deltas))
        for idx, (comp, delta) in enumerate(result.score_deltas.items()):
            with cols[idx]:
                icon = _COMPONENT_ICONS.get(comp, "📊")
                color = "🟢" if delta > 0 else "🔴" if delta < 0 else "⚪"
                st.metric(
                    label=f"{icon} {comp.title()}",
                    value=f"{delta:+.1f}",
                    delta=f"{'Positive' if delta > 0 else 'Negative'} adjustment",
                    delta_color="normal" if delta > 0 else "inverse",
                )

    # Signal table
    if result.risk_signals:
        st.subheader(f"🔎 Detected Signals ({result.signal_count})")
        signals_data = []
        for s in result.risk_signals:
            signals_data.append({
                "Severity":    _SEV_COLOR.get(s.severity, "⚪") + " " + s.severity.title(),
                "Component":   _COMPONENT_ICONS.get(s.component, "") + " " + s.component.title(),
                "Finding":     s.description,
                "Score Δ":     f"{s.delta:+.1f}",
            })
        st.dataframe(signals_data, use_container_width=True, hide_index=True)

    # Impact on base Five Cs (if available from session)
    five_cs_result = st.session_state.get("five_cs_result")
    if five_cs_result and result.score_deltas:
        _show_adjusted_five_cs(five_cs_result, result)


def _show_adjusted_five_cs(five_cs_result: object, qual_result: object) -> None:
    """Show before/after Five Cs comparison."""
    st.subheader("📊 Impact on Five Cs Scores")
    try:
        base = {
            "character":  getattr(five_cs_result, "character", 60),
            "capacity":   getattr(five_cs_result, "capacity", 60),
            "capital":    getattr(five_cs_result, "capital", 60),
            "collateral": getattr(five_cs_result, "collateral", 60),
            "conditions": getattr(five_cs_result, "conditions", 60),
        }
        adjusted = qual_result.adjusted_five_cs(base)

        rows = []
        for comp in base:
            b = base[comp]
            a = adjusted[comp]
            rows.append({
                "Component": _COMPONENT_ICONS.get(comp, "") + " " + comp.title(),
                "Original":  f"{b:.1f}",
                "Adjusted":  f"{a:.1f}",
                "Δ":         f"{a-b:+.1f}",
                "Status":    "✅ Improved" if a > b else "⚠️ Reduced" if a < b else "—",
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)
    except Exception:
        pass


def _show_hint_panel() -> None:
    """Show guidance examples before analysis."""
    with st.expander("💡 What to include in field notes", expanded=False):
        st.markdown("""
**Factory / Site Visit**
- Capacity utilisation (e.g. "Factory running at 60%")
- Asset condition & age
- Headcount vs reported

**Management Interview**
- Promoter experience and transparency
- Order book status
- Succession planning

**Collateral Inspection**
- Current market value vs book value
- Title clarity and encumbrances
- Condition of assets

**Channel Checks**
- Supplier/customer feedback
- Industry reputation of promoters

**Risk Observations**
- Sector headwinds/tailwinds
- Regulatory risks observed
- Any ongoing disputes or litigation mentioned by management
        """)
