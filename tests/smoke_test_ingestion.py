"""Smoke test for ingestion pipeline — runs without pip-installed packages."""
import sys, json, types
sys.path.insert(0, '.')

# Stub unavailable C-extension modules before any project import
for mod_name in ['pdfplumber', 'fitz', 'pytesseract', 'PIL', 'PIL.Image', 'camelot']:
    sys.modules[mod_name] = types.ModuleType(mod_name)

# Minimal settings stub
cs_mod = types.ModuleType('config.settings')
class _Settings:
    ocr_language = 'eng'
    pdf_dpi = 300
    gst_tolerance_pct = 5.0
cs_mod.settings = _Settings()
sys.modules['config.settings'] = cs_mod
sys.modules['config'] = types.ModuleType('config')
sys.modules['config'].settings = cs_mod

import pandas as pd

PASS = "[PASS]"
FAIL = "[FAIL]"

errors = []

# ── 1. FinancialExtractor ─────────────────────────────────────────────────────
print("\n=== 1. FinancialExtractor ===")
from ingestion.pdf_parser import ParsedDocument, PDFParser
from ingestion.financial_extractor import FinancialExtractor

TEXT = """
Balance Sheet
Total Assets 1,00,00,000
Total Debt    40,00,000
Shareholders Equity 60,00,000
Current Assets 30,00,000
Current Liabilities 15,00,000

Profit and Loss
Revenue from Operations 1,20,00,000
Profit After Tax 12,00,000
Finance Costs 4,00,000
Depreciation 2,00,000
Tax Expense 3,00,000
"""

doc = ParsedDocument(source_path='test.pdf', text=TEXT, tables=[])
fin = FinancialExtractor().extract(doc)
j = fin.to_json()

required_keys = ['revenue', 'ebitda', 'pat', 'total_debt',
                 'equity', 'current_assets', 'current_liabilities']
for k in required_keys:
    if k not in j:
        errors.append(f"Missing key in to_json(): {k}")
        print(f"  {FAIL} missing key: {k}")
    else:
        print(f"  {PASS} {k}: {j[k]}")

# EBITDA derivation (PAT+Tax+Interest+Dep = 12+3+4+2 = 21 lakh)
ebitda = j['ebitda']
if ebitda and ebitda > 0:
    print(f"  {PASS} EBITDA derived: {ebitda:,.0f}")
else:
    errors.append("EBITDA not derived")
    print(f"  {FAIL} EBITDA not derived from components")

# Number parsing
tests = [
    ("12 Cr",     12e7),
    ("15 Lakhs",  1_500_000),
    ("(45,000)",  -45000),
    ("1,23,456.78", 123456.78),
    ("N/A",        None),
]
for text, expected in tests:
    v = FinancialExtractor._parse_number(text)
    if expected is None:
        ok = v is None
    else:
        ok = v is not None and abs(v - expected) < 1
    status = PASS if ok else FAIL
    print(f"  {status} _parse_number('{text}') = {v}")
    if not ok:
        errors.append(f"_parse_number('{text}') expected {expected}, got {v}")

# Sections
sections = PDFParser._extract_sections(TEXT)
print(f"  {PASS} Sections detected: {list(sections.keys())}")
if not sections:
    errors.append("No sections detected")

# ── 2. GSTReconciler ──────────────────────────────────────────────────────────
print("\n=== 2. GSTReconciler ===")
from ingestion.gst_reconciliation import GSTReconciler

gstr2a = pd.DataFrame({
    'supplier_gstin': ['27A'] * 3,
    'taxable_value':  [100000, 200000, 150000],
    'igst':           [18000, 36000, 27000],
    'cgst':           [0, 0, 0],
    'sgst':           [0, 0, 0],
    'invoice_value':  [118000, 236000, 177000],
    'invoice_number': ['I1', 'I2', 'I3'],
})
gstr3b = pd.DataFrame({
    'period':                ['2024-01'],
    'outward_taxable_value': [500000],
    'itc_igst':              [100000],
    'itc_cgst':              [0],
    'itc_sgst':              [0],
    'net_tax_payable':       [10000],
})
rec = GSTReconciler().reconcile(gstr2a, gstr3b)
gj = rec.to_json()

checks = [
    ("gst_mismatch in range [0,1]",    0 <= rec.gst_mismatch <= 1),
    ("gst_mismatch_pct == mismatch*100", abs(rec.gst_mismatch_pct - rec.gst_mismatch * 100) < 0.01),
    ("gst_mismatch in to_json",        'gst_mismatch' in gj),
    ("gst_mismatch_pct in to_json",    'gst_mismatch_pct' in gj),
    ("has_issues in to_json",          'has_issues' in gj),
    ("risk_score >= 0",                rec.risk_score >= 0),
]
for label, ok in checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(label)

# Zero ITC edge case
gstr2a_zero = gstr2a.copy()
gstr2a_zero['igst'] = 0; gstr2a_zero['cgst'] = 0; gstr2a_zero['sgst'] = 0
rec_z = GSTReconciler().reconcile(gstr2a_zero, gstr3b)
ok_z = rec_z.gst_mismatch == 1.0
print(f"  {PASS if ok_z else FAIL} Zero 2A ITC => mismatch=1.0 (got {rec_z.gst_mismatch})")
if not ok_z:
    errors.append(f"Zero ITC mismatch expected 1.0, got {rec_z.gst_mismatch}")

# ── 3. BankAnalyzer ───────────────────────────────────────────────────────────
print("\n=== 3. BankAnalyzer ===")
from ingestion.bank_analyzer import BankAnalyzer

bank_df = pd.DataFrame({
    'date':        ['2024-01-01', '2024-01-05', '2024-01-10'],
    'description': ['NEFT PAYMENT', 'NACH DEBIT EMI HDFC', 'CHQ RTN DISHONOURED'],
    'debit':       [10000, 50000, 0],
    'credit':      [200000, 0, 0],
    'balance':     [500000, 450000, 450000],
})

ba = BankAnalyzer(inflation_excess_pct=30.0)
report = ba.analyze(bank_df, gst_annual_turnover=100000)   # bank 2x GST
bj = report.to_json()

required_bj = ['bank_credits', 'bank_debits', 'abb',
                'bank_gst_discrepancy', 'revenue_inflation_risk',
                'bounce_count', 'risk_score']
all_keys_ok = all(k in bj for k in required_bj)
print(f"  {PASS if all_keys_ok else FAIL} All required keys in to_json()")
if not all_keys_ok:
    for k in required_bj:
        if k not in bj:
            errors.append(f"Missing bank key: {k}")

flag_checks = [
    ("bank_gst_discrepancy=True when bank>>GST",    report.bank_gst_discrepancy == True),
    ("revenue_inflation_risk=True when excess>30%", report.revenue_inflation_risk == True),
    ("emi_detected from NACH DEBIT",                report.emi_detected),
    ("bounce_count >= 1 (CHQ RTN)",                 report.bounce_count >= 1),
]
for label, ok in flag_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(label)

# No-risk case
report_ok = BankAnalyzer(inflation_excess_pct=40.0).analyze(bank_df, gst_annual_turnover=200000)
ok_nr = report_ok.revenue_inflation_risk == False
print(f"  {PASS if ok_nr else FAIL} No inflation risk when bank==GST")
if not ok_nr:
    errors.append("revenue_inflation_risk should be False when equal")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
if errors:
    print(f"FAILURES ({len(errors)}):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
