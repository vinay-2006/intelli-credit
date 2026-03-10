"""
app.py
======
Intelli-Credit – Streamlit Dashboard Entry Point

Run with:
    streamlit run app.py

A step-by-step unified pipeline UI that progresses from Document Upload
to the final Credit Appraisal Memo (CAM) generation.
"""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from dashboard.upload_ui import render_upload_page
from dashboard.financial_view import render_financial_page
from dashboard.research_view import render_research_page
from dashboard.graph_view import render_graph_page
from dashboard.qualitative_view import render as render_qualitative_page
from dashboard.recommendation_view import render as render_recommendation_page
from dashboard.shap_view import render_shap_page

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intelli-Credit Pipeline",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for premium look ───────────────────────────────────────────────
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .css-1d391kg { background-color: #0f172a; }
    .stMetric label { font-size: 0.8rem; color: #94a3b8; }
    .hero-banner {
        background: linear-gradient(135deg, #1e3a5f 0%, #0ea5e9 100%);
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 2rem;
        color: white;
    }
    hr {
        margin: 3rem 0;
        border: 0;
        height: 1px;
        background-image: linear-gradient(to right, rgba(0,0,0,0), rgba(14,165,233,0.5), rgba(0,0,0,0));
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state initialisation ──────────────────────────────────────────────
_DEFAULTS = {
    "company_data":        None,
    "financials":          None,
    "fin_data":            None,
    "gst_data":            None,
    "bank_data":           None,
    "itr_data":            None,
    "research_results":    None,
    "fraud_data":          None,
    "ratio_result":        None,
    "five_cs_result":      None,
    "ml_result":           None,
    "credit_score":        None,
    "shap_result":         None,
    "qualitative_result":  None,
    "qualitative_done":    False,
    "loan_recommendation": None,
    "recommendation_done": False,
    "company_info":        {},
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar Tracker ───────────────────────────────────────────────────────────
st.sidebar.image(
    "https://placehold.co/260x60/0f172a/38bdf8?text=Intelli-Credit",
    width=260,
)
st.sidebar.markdown("---")
st.sidebar.markdown("### 🚦 Pipeline Progress")


def _step_icon(done: bool) -> str:
    return "✅" if done else "⏳"


st.sidebar.markdown(f"{_step_icon(st.session_state.financials is not None)} 1. Document Upload")
st.sidebar.markdown(f"{_step_icon(st.session_state.credit_score is not None)} 2. Financials & Scoring")
st.sidebar.markdown(f"{_step_icon(st.session_state.research_results is not None)} 3. Research Intelligence")
st.sidebar.markdown(f"{_step_icon(st.session_state.fraud_data is not None)} 4. Fraud Detection")
st.sidebar.markdown(f"{_step_icon(bool(st.session_state.qualitative_done))} 5. Primary Insights")
st.sidebar.markdown(f"{_step_icon(st.session_state.loan_recommendation is not None)} 6. Loan Recommendation")
st.sidebar.markdown(f"{_step_icon(st.session_state.shap_result is not None)} 7. AI Explainability & CAM")
st.sidebar.markdown("---")
st.sidebar.caption(
    "⚠️ For authorised banking & credit professionals only. "
    "All outputs are AI-assisted and must be reviewed by a qualified credit officer."
)

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="hero-banner">
        <h1 style="margin:0;font-size:2rem;">🏦 Intelli-Credit Appraisal Pipeline</h1>
        <p style="margin:0.5rem 0 0;opacity:0.9;font-size:1.1rem;">
            Step-by-step end-to-end corporate credit evaluation &nbsp;|&nbsp;
            Version {settings.app_version}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Stage 1: Document Upload ──────────────────────────────────────────────────
with st.container():
    render_upload_page()

if st.session_state.financials is None:
    st.info("📂 Upload Financial Statements above to unlock the pipeline stages.")
    st.stop()

st.markdown("---")

# ── Stage 2: Financial Analysis & Scoring ────────────────────────────────────
with st.container():
    render_financial_page()

if st.session_state.credit_score is None:
    st.info("⚡ Complete the Financial Analysis above to continue.")
    st.stop()

st.markdown("---")

# ── Stage 3: Research Intelligence Panel ─────────────────────────────────────
with st.container():
    render_research_page()

st.markdown("---")

# ── Stage 4: Fraud Graph Visualization ───────────────────────────────────────
with st.container():
    render_graph_page()

st.markdown("---")

# ── Stage 5: Primary Insights – Qualitative Input Portal (NEW) ───────────────
with st.container():
    render_qualitative_page()

st.markdown("---")

# ── Stage 6: Loan Recommendation Engine (NEW) ────────────────────────────────
with st.container():
    render_recommendation_page()

st.markdown("---")

# ── Stage 7: SHAP Explainability & CAM Download ──────────────────────────────
with st.container():
    render_shap_page()
