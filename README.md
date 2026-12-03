# Intelli-Credit

Intelli-Credit is a corporate credit appraisal prototype. It brings together document extraction, financial ratio analysis, credit-risk scoring, and a draft Credit Appraisal Memo in a Streamlit workspace for analyst review.

| Step | What the repository implements |
| --- | --- |
| [Ingestion](ingestion/) | Extract figures from financial PDFs and reconcile supporting data. |
| [Analysis](analytics/) | Calculate financial ratios and flag anomalies or relationships for further review. |
| [Research](research/) | Gather supplementary public information where providers are configured. |
| [Scoring](scoring/) | Combine rule-based Five Cs scoring with model and SHAP components. |
| [Reporting](reporting/) | Generate a draft appraisal memo from the analysis. |

## Run locally

Python 3.11+ is recommended. Clone the repo, then run these commands with a virtual environment active:

```bash
git clone https://github.com/vinay-2006/intelli-credit.git
cd intelli-credit
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard runs at [localhost:8501](http://localhost:8501). Use [`.env.example`](.env.example) to configure local keys for any external providers you use. Scanned-PDF OCR and PDF export may require system dependencies in addition to Python packages.

## Explore and verify

- [Streamlit entry point](app.py)
- [Demo script](run_demo.py)
- [Tests and standalone smoke checks](tests/)

Use sample or synthetic documents. Extracted values, external research, scores, and memo content should all be reviewed before use. This prototype is not a production underwriting system or a source of financial or legal advice.
