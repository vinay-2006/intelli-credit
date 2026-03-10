"""
Comprehensive audit: security, perf, data contracts
"""
import sys, pathlib, re
sys.path.insert(0, '.')

issues = []

# -- Security: scan all py files
for f in pathlib.Path('.').rglob('*.py'):
    if any(skip in str(f) for skip in ['__pycache__', 'probe', 'audit']):
        continue
    try:
        code = f.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        continue
    path = str(f)

    if 'shell=True' in code:
        issues.append(('[SEC]', f'shell=True in {path}'))
    # Check for eval/exec misuse (not in string literals)
    stripped = re.sub(r'#.*', '', code)  # remove comments
    if re.search(r'\beval\s*\(', stripped):
        issues.append(('[SEC]', f'eval() in {path}'))
    if re.search(r'\bexec\s*\(', stripped):
        issues.append(('[SEC]', f'exec() in {path}'))

    # HTTP without timeout
    if 'requests.get(' in code or 'requests.post(' in code:
        if 'timeout' not in code:
            issues.append(('[PERF]', f'HTTP call without timeout in {path}'))

    # Missing exception handling on file I/O
    if 'open(' in code and 'except' not in code:
        issues.append(('[RISK]', f'open() without except in {path}'))

# -- Data contract: check dashboard.financial_view calls predict_proba / predict_default_probability
fv = pathlib.Path('dashboard/financial_view.py').read_text(encoding='utf-8', errors='ignore')
if 'predict_proba' not in fv and 'predict_default_probability' not in fv and 'score(' not in fv:
    issues.append(('[CONTRACT]', 'financial_view.py does not call any CreditMLModel method'))

# -- Check that upload_ui module-level instantiation doesn't break on missing pdfplumber
up = pathlib.Path('dashboard/upload_ui.py').read_text(encoding='utf-8', errors='ignore')
if 'import pdfplumber' in up or '_pdf_parser = PDFParser(' in up:
    issues.append(('[IMPORT]', 'dashboard/upload_ui.py: module-level PDFParser() will crash without pdfplumber'))

# -- Check ingestion module-level imports
for fname in ['ingestion/pdf_parser.py', 'ingestion/financial_extractor.py']:
    code = pathlib.Path(fname).read_text(encoding='utf-8', errors='ignore')
    if 'import pdfplumber' in code[:2000] and 'try' not in code[:200]:
        issues.append(('[IMPORT]', f'{fname}: top-level import pdfplumber crashes without package'))

# -- Check requirements.txt completeness
req = pathlib.Path('requirements.txt').read_text(encoding='utf-8', errors='ignore').lower()
needed = ['pdfplumber', 'streamlit', 'jinja2', 'xgboost', 'shap', 'plotly', 'networkx', 'pandas', 'numpy', 'scikit-learn']
for pkg in needed:
    if pkg not in req:
        issues.append(('[REQ]', f'{pkg} missing from requirements.txt'))

# -- Check that session_state keys written in graph_view are read in shap_view (fraud_data)
gv = pathlib.Path('dashboard/graph_view.py').read_text(encoding='utf-8', errors='ignore')
sv = pathlib.Path('dashboard/shap_view.py').read_text(encoding='utf-8', errors='ignore')
if 'fraud_data' not in gv:
    issues.append(('[CONTRACT]', 'graph_view does not write fraud_data to session_state'))
if 'fraud_data' not in sv:
    issues.append(('[CONTRACT]', 'shap_view does not read fraud_data from session_state'))

# Summary
categories = {}
for cat, msg in issues:
    categories.setdefault(cat, []).append(msg)

print(f"\nAUDIT COMPLETE: {len(issues)} issue(s) found\n" + "="*50)
for cat, msgs in sorted(categories.items()):
    print(f"\n{cat} ({len(msgs)} issue(s))")
    for m in msgs:
        print(f"  - {m}")

if not issues:
    print("ALL CLEAR")
