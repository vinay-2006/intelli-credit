"""
tests/probe_imports.py
Probe all modules for import errors without Unicode in output.
Run from: intelli_credit/
"""
import sys, types, pathlib, tempfile

sys.path.insert(0, '.')

MODULES = [
    'config.settings',
    'ingestion.pdf_parser',
    'ingestion.financial_extractor',
    'ingestion.gst_reconciliation',
    'ingestion.bank_analyzer',
    'analytics.financial_ratios',
    'analytics.fraud_graph',
    'research.news_agent',
    'research.litigation_agent',
    'research.regulatory_agent',
    'research.orchestrator',
    'scoring.five_cs_model',
    'scoring.ml_credit_model',
    'scoring.explainability',
    'reporting.cam_generator',
    'dashboard.upload_ui',
    'dashboard.financial_view',
    'dashboard.graph_view',
    'dashboard.research_view',
    'dashboard.shap_view',
]

ok, fail = [], []

for mod in MODULES:
    try:
        __import__(mod)
        ok.append(mod)
        print(f'[OK  ] {mod}')
    except Exception as e:
        fail.append((mod, type(e).__name__, str(e)[:120]))
        print(f'[FAIL] {mod}  --  {type(e).__name__}: {str(e)[:120]}')

print()
print(f'Passed: {len(ok)}   Failed: {len(fail)}')
