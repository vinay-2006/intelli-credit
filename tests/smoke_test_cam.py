"""
Smoke test for the CAM (Credit Appraisal Memo) generator.

Tests:
  1. build_cam_data(): populates all 7 sections correctly
  2. render_html(): Jinja2 template renders without error
  3. HTML contains all 7 required section headings
  4. Key data from all inputs appears in rendered HTML
  5. generate() produces bytes (HTML fallback when WeasyPrint unavailable)
  6. Fraud section: cycle table, fraud score, risk label
  7. SHAP section: NL summary, risk drivers
  8. Five Cs section: score cards, composite
"""
import sys, io, types, json, pathlib, tempfile
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')

# ── Stubs ──────────────────────────────────────────────────────────────────────
for mod in ['pydantic', 'pydantic_settings', 'streamlit', 'camelot',
            'pdfplumber', 'fitz', 'pytesseract', 'PIL', 'PIL.Image',
            'feedparser', 'httpx']:
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)

# Real jinja2 must be importable (no stub)
import importlib
try:
    _j2 = importlib.import_module('jinja2')
    sys.modules['jinja2'] = _j2
except ImportError:
    print("[SKIP] jinja2 not installed -- skipping template tests")
    sys.exit(0)

cs_mod = types.ModuleType('config.settings')
class _Settings:
    cam_template_path   = pathlib.Path('reporting/templates/cam_template.html')
    report_output_dir   = pathlib.Path(tempfile.mkdtemp())
    app_version         = "1.0.0-test"
    dscr_min            = 1.25
    de_ratio_max        = 3.0
    score_good          = 65.0
    score_fair          = 50.0
    xgboost_model_path  = pathlib.Path('models/credit_model.json')
    shap_background_samples = 50
cs_mod.settings = _Settings()
sys.modules['config.settings'] = cs_mod
sys.modules.setdefault('config', types.ModuleType('config'))
sys.modules['config'].settings = cs_mod

PASS = "[PASS]";  FAIL = "[FAIL]"
errors = []

# ─────────────────────────────────────────────────────────────────────────────
# Build rich synthetic inputs
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np

# ── FiveCsResult mock ─────
class MockFiveCs:
    composite_score = 72.3
    credit_score    = 72
    grade           = "B+"
    decision        = "CONDITIONAL"
    risk_category   = "Medium"
    breakdown = {
        "character":  78.0,
        "capacity":   68.0,
        "capital":    72.0,
        "collateral": 80.0,
        "conditions": 76.0,
    }
    explanation = [
        "✅ Strong promoter experience",
        "⚠ DSCR is below preferred threshold",
        "⚠ High Debt-to-Equity ratio",
    ]

# ── ExplanationResult mock ─────
class MockShap:
    natural_language_summary = (
        "Loan risk is MODERATE due to high Debt-to-Equity ratio (3.20×) and "
        "high litigation risk score (38.0/100). Risk is partly offset by healthy "
        "3-year revenue CAGR (12.0%). Predicted default probability: 24.0%."
    )
    predicted_proba = 0.24
    source = "heuristic"

    def to_json(self):
        return {
            "predicted_proba":          0.24,
            "source":                   "heuristic",
            "natural_language_summary": self.natural_language_summary,
            "top_risk_drivers": [
                {"feature": "debt_to_equity", "display": "Debt-to-Equity ratio", "value": 3.2,  "shap": 0.06},
                {"feature": "litigation_risk_score", "display": "Litigation Risk",  "value": 38.0, "shap": 0.046},
            ],
            "top_mitigating_factors": [
                {"feature": "revenue_cagr_3yr", "display": "3yr Revenue CAGR", "value": 12.0, "shap": -0.04},
            ],
        }

# ── FraudGraphReport mock ─────
class MockFraud:
    fraud_score           = 0.42
    has_circular_trading  = True
    suspicious_cycles     = [["A", "B", "C", "A"], ["X", "Y", "Z", "X"]]
    dominant_entities     = ["Company B", "Company Z"]
    shell_candidates      = ["Entity XY Holdings"]
    flags                 = ["Circular trading pattern detected", "Suspicious SCC among 3 entities"]
    total_nodes           = 15
    total_edges           = 22
    suspicious_scc_count  = 2

# ── RatioResult mock ─────
class MockRatioResult:
    class _Empty:
        empty = True
        def to_dict(self, orient=None): return []
    scorecard = _Empty()
    all_ratios = {
        "dscr":             1.18,
        "debt_to_equity":   2.85,
        "current_ratio":    1.55,
        "interest_coverage":2.90,
        "ebitda_margin":    13.2,
        "net_profit_margin": 7.1,
        "roa":               5.8,
        "roe":              12.3,
    }
    has_debt_service_risk = True
    leverage_risk         = False

    def to_json(self):
        return self.all_ratios

# ── Research dict ─────
research_dict = {
    "negative_news_score":     0.38,
    "litigation_cases":         3,
    "composite_risk_score":    0.51,
    "regulatory_flags":        ["director_in_multiple_companies"],
    "news": {"sentiment_score": "-0.38", "positive_count": 4, "negative_count": 7},
    "litigation": {"risk_level": "MEDIUM", "case_count": 3, "pending_count": 2},
    "regulatory": {"compliance_score": "78", "gst_valid": True, "open_charge_count": 1},
}

# ── Build cam_data ─────────────────────────────────────────────────────────────
from reporting.cam_generator import CAMGenerator, _fraud_risk_label

print("=== 1. build_cam_data() ===")
cam_data = CAMGenerator.build_cam_data(
    company_name    = "Acme Manufacturing Pvt Ltd",
    cin             = "U12345MH2010PTC210000",
    gstin           = "27AABCA1234M1ZH",
    loan_amount     = 50_000_000,
    industry        = "Manufacturing",
    constitution    = "Private Limited",
    promoters       = ["Ravi Kumar (MD)", "Priya Sharma (CFO)"],
    vintage_years   = 14,
    loan_tenure_months = 60,
    loan_purpose    = "Working capital expansion",
    ratio_result    = MockRatioResult(),
    gst_summary     = {"GSTR-2A Total": "₹ 42.5L", "GSTR-3B Total": "₹ 39.1L", "ITC Mismatch": "7.9%"},
    bank_summary    = {"Average Bank Balance": "₹ 18.2L", "Credit Turnover": "₹ 4.8Cr", "Bounce Count": 2},
    research_result = research_dict,
    fraud_result    = MockFraud(),
    five_cs_result  = MockFiveCs(),
    ml_score        = {"credit_score": 72, "default_probability": 0.24, "risk_category": "Medium"},
    shap_result     = MockShap(),
    prepared_by     = "Deepa Nair (Credit Officer)",
    conditions      = "1. First charge on factory assets\n2. Quarterly DSCR monitoring\n3. Personal guarantee from MD",
    remarks         = "Company shows stable revenue growth but elevated leverage. Conditional approval recommended with enhanced monitoring.",
)

build_checks = [
    ("company.name populated",              cam_data["company"]["name"] == "Acme Manufacturing Pvt Ltd"),
    ("company.cin populated",               cam_data["company"]["cin"] != ""),
    ("company.loan_amount formatted",       "₹" in str(cam_data["company"]["loan_amount"])),
    ("key_ratios.dscr present",             "dscr" in cam_data["key_ratios"]),
    ("key_ratios.debt_to_equity present",   "debt_to_equity" in cam_data["key_ratios"]),
    ("gst_summary populated",               len(cam_data["gst_summary"]) > 0),
    ("bank_summary populated",              len(cam_data["bank_summary"]) > 0),
    ("research populated",                  len(cam_data["research"]) > 0),
    ("fraud.fraud_score > 0",               cam_data["fraud"]["fraud_score"] > 0),
    ("fraud.has_cycles = True",             cam_data["fraud"]["has_cycles"] == True),
    ("fraud.suspicious_cycles has entries", len(cam_data["fraud"]["suspicious_cycles"]) >= 2),
    ("fraud.dominant_entities present",     len(cam_data["fraud"]["dominant_entities"]) >= 1),
    ("fraud_risk_label = HIGH",             cam_data["fraud_risk_label"] == "HIGH"),
    ("five_cs.credit_score = 72",           cam_data["five_cs"]["credit_score"] == 72),
    ("five_cs.breakdown has all Cs",        len(cam_data["five_cs"]["breakdown"]) == 5),
    ("five_cs.decision = CONDITIONAL",      cam_data["five_cs"]["decision"] == "CONDITIONAL"),
    ("five_cs.grade = B+",                  cam_data["five_cs"]["grade"] == "B+"),
    ("ml.pd_pct formatted",                 "%" in cam_data["ml"]["pd_pct"]),
    ("shap.natural_language_summary filled",len(cam_data["shap"]["natural_language_summary"]) > 20),
    ("shap.top_risk_drivers present",       len(cam_data["shap"]["top_risk_drivers"]) > 0),
    ("shap.top_mitigating_factors present", len(cam_data["shap"]["top_mitigating_factors"]) > 0),
    ("conditions populated",                len(cam_data["conditions"]) > 0),
    ("remarks populated",                   len(cam_data["remarks"]) > 0),
    ("debt_service_risk = True",            cam_data["debt_service_risk"] == True),
]

for label, ok in build_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"build_cam_data: {label}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. fraud_risk_label helper
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 2. _fraud_risk_label() ===")
label_checks = [
    (0.05, "LOW"),
    (0.20, "MODERATE"),
    (0.55, "HIGH"),
    (0.85, "CRITICAL"),
]
for score, expected in label_checks:
    got = _fraud_risk_label(score)
    ok  = got == expected
    print(f"  {PASS if ok else FAIL} fraud_score={score} → {got} (expected {expected})")
    if not ok:
        errors.append(f"fraud_risk_label: {score}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. render_html() — Jinja2 template rendering
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 3. render_html() (Jinja2 template) ===")
gen = CAMGenerator()
html = gen.render_html(cam_data)

# Check all 7 required sections are present
section_checks = [
    ("§1 Executive Summary",             "1. Executive Summary" in html),
    ("§2 Company Overview",              "2. Company Overview" in html),
    ("§3 Financial Analysis",            "3. Financial Analysis" in html),
    ("§4 Research Findings",             "4. Research Findings" in html),
    ("§5 Fraud Detection Insights",      "5. Fraud Detection" in html),
    ("§6 Credit Score Explanation",      "6. Credit Score" in html),
    ("§7 Loan Recommendation",           "7. Loan Recommendation" in html),
]
for label, ok in section_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"render_html: {label}")

# Check key data appears in HTML
content_checks = [
    ("company name in HTML",            "Acme Manufacturing" in html),
    ("CIN in HTML",                     "U12345MH2010PTC210000" in html),
    ("GSTIN in HTML",                   "27AABCA1234M1ZH" in html),
    ("loan amount in HTML",             "50,000,000" in html or "50000000" in html),
    ("DSCR value in HTML",              "1.18" in html),
    ("D/E ratio in HTML",               "2.85" in html),
    ("EBITDA margin in HTML",           "13.2" in html),
    ("fraud score in HTML",             "42" in html),   # 0.42 × 100 = 42%
    ("circular trading flag",           "Circular" in html),
    ("dominant entity B in HTML",       "Company B" in html),
    ("Five Cs breakdown in HTML",       "character" in html.lower() or "Character" in html),
    ("composite score 72 in HTML",      "72" in html),
    ("NL summary in HTML",              "Debt-to-Equity" in html),
    ("risk drivers in HTML",            "Debt-to-Equity ratio" in html),
    ("conditions in HTML",              "First charge" in html),
    ("decision CONDITIONAL in HTML",    "CONDITIONAL" in html),
    ("grade B+ in HTML",                "B+" in html),
    ("footer disclaimer in HTML",       "Intelli-Credit" in html and "confidential" in html.lower()),
    ("prepared_by in HTML",             "Deepa Nair" in html),
    ("news sentiment data in HTML",     "News" in html and "Sentiment" in html),
    ("litigation data in HTML",         "Litigation" in html),
]
for label, ok in content_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"render_html content: {label}")

print(f"\n  Rendered HTML: {len(html):,} characters")


# ─────────────────────────────────────────────────────────────────────────────
# 4. generate() → bytes
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 4. generate() → bytes ===")
pdf_or_html_bytes = gen.generate(cam_data)

gen_checks = [
    ("output is bytes",              isinstance(pdf_or_html_bytes, bytes)),
    ("output length > 1000 bytes",   len(pdf_or_html_bytes) > 1000),
    ("non-empty output",             len(pdf_or_html_bytes) > 0),
]
for label, ok in gen_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"generate: {label}")

# Check whether it produced a real PDF or HTML fallback
is_pdf  = pdf_or_html_bytes[:4] == b'%PDF'
is_html = b'<!DOCTYPE html>' in pdf_or_html_bytes[:200] or b'<html' in pdf_or_html_bytes[:200]
print(f"  {'[INFO]'} Output type: {'PDF' if is_pdf else ('HTML fallback' if is_html else 'unknown')}  ({len(pdf_or_html_bytes):,} bytes)")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Minimal empty inputs — no crash
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 5. Minimal inputs (graceful N/A handling) ===")
minimal = CAMGenerator.build_cam_data(
    company_name="Test Co",
    loan_amount=10_000_000,
)
html_min = gen.render_html(minimal)

min_checks = [
    ("renders without error",        len(html_min) > 500),
    ("no Python exception",          True),  # reaching here means no crash
    ("company name present",         "Test Co" in html_min),
    ("all 7 sections still present", all(
        f"{i}." in html_min for i in range(1, 8)
    )),
]
for label, ok in min_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"minimal inputs: {label}")


# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
if errors:
    print(f"FAILURES ({len(errors)}):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
