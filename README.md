# Intelli-Credit 🏦

> **AI-Powered Corporate Credit Appraisal Engine**  
> Built for modern lending institutions requiring fast, auditable, and explainable credit decisions.

---

## Overview

Intelli-Credit is a production-grade **financial decisioning system** that automates the end-to-end corporate credit appraisal workflow:

| Stage | What it does |
|-------|-------------|
| **Ingestion** | Parses PDFs (Balance Sheet, P&L, GST returns, Bank statements) |
| **Research** | Crawls public web for news, litigation & MCA regulatory data |
| **Analytics** | Computes DSCR, D/E, fraud graphs, anomaly detection |
| **Scoring** | Five-Cs model + XGBoost ML + SHAP explainability |
| **Reporting** | Auto-generates a Credit Appraisal Memo (CAM) as a PDF |

---

## Architecture

```
intelli_credit/
├── app.py                    # Streamlit entry point
├── config/settings.py        # Env-variable configuration (Pydantic)
├── ingestion/                # Document parsing & data extraction
├── research/                 # Automated intelligence gathering
├── analytics/                # Financial ratios, graphs, anomalies
├── scoring/                  # ML model + Five-Cs + SHAP
├── reporting/                # CAM PDF generation
├── dashboard/                # Streamlit UI pages
├── data/                     # Sample documents
└── tests/                    # Unit tests
```

---

## Quick Start

### 1 · Clone & install dependencies

```bash
git clone https://github.com/yourorg/intelli-credit.git
cd intelli_credit

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2 · Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

`.env.example`:
```
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...
NEWS_API_KEY=...
DEBUG=false
LOG_LEVEL=INFO
```

### 3 · Run the dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Module Guide

### `ingestion/`
| File | Purpose |
|------|---------|
| `pdf_parser.py` | Extract raw text & tables from PDF using pdfplumber + pytesseract OCR |
| `financial_extractor.py` | Parse Balance Sheet & P&L into structured DataFrames |
| `gst_reconciliation.py` | Compare GSTR-2A vs GSTR-3B; flag discrepancies |
| `bank_analyzer.py` | Cross-validate bank credits vs GST turnover; ABB computation |

### `research/`
| File | Purpose |
|------|---------|
| `news_agent.py` | Fetch news via NewsAPI + Google News RSS |
| `litigation_agent.py` | Discover court cases from eCourts & web |
| `regulatory_agent.py` | Pull MCA21 filing status, DIN/CIN validation |
| `orchestrator.py` | Runs all agents in parallel; merges results |

### `analytics/`
| File | Purpose |
|------|---------|
| `financial_ratios.py` | DSCR, D/E, Current Ratio, ICR, NWC, etc. |
| `fraud_graph.py` | NetworkX circular-trading detection using Girvan-Newman |
| `anomaly_detection.py` | Z-score + Isolation Forest on financial time-series |
| `promoter_network.py` | DIN-based director relationship graph |

### `scoring/`
| File | Purpose |
|------|---------|
| `five_cs_model.py` | Rule-based scoring of Character, Capacity, Capital, Collateral, Conditions |
| `ml_credit_model.py` | XGBoost classifier; train + predict risk probability |
| `explainability.py` | SHAP waterfall & summary plots |

### `reporting/`
| File | Purpose |
|------|---------|
| `cam_generator.py` | Renders Jinja2 HTML template → WeasyPrint PDF |
| `templates/cam_template.html` | Styled CAM report template |

---

## Technology Stack

- **Python 3.11+** · **Streamlit** · **XGBoost** · **SHAP**
- **NetworkX** · **pdfplumber** / **camelot-py** · **pytesseract**
- **Jinja2** · **WeasyPrint** · **Pydantic-Settings**
- **LangChain** · **OpenAI GPT-4o** / **Gemini 1.5 Flash**

---

## Compliance & Disclaimer

> This tool is designed to **assist** credit officers — not replace their judgement.  
> All AI-generated outputs must be reviewed and signed off by a qualified credit professional  
> before any lending decision is made. Outputs are not legal or financial advice.

---

## License

MIT License © 2025 YourOrg
