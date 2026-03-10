"""
Smoke test for the credit scoring engine (no real data, no file I/O).

Covers:
  1. financial_ratios: DSCR, D/E, current_ratio, interest_coverage, to_json()
  2. five_cs_model: weight spec, composite, credit_score, risk_category, to_json()
  3. ml_credit_model: synthetic dataset, train, score() canonical output, heuristic
"""
import sys, io, json, types
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')

# ── Stubs for unavailable packages ────────────────────────────────────────────
for mod in ['pydantic', 'pydantic_settings', 'streamlit', 'camelot',
            'pdfplumber', 'fitz', 'pytesseract', 'PIL', 'PIL.Image']:
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)

# Config stub
cs_mod = types.ModuleType('config.settings')
class _Settings:
    dscr_min      = 1.25
    de_ratio_max  = 3.0
    score_good    = 65.0
    score_fair    = 50.0
    xgboost_model_path = __import__('pathlib').Path('models/credit_model.json')
cs_mod.settings = _Settings()
sys.modules['config.settings'] = cs_mod
sys.modules.setdefault('config', types.ModuleType('config'))
sys.modules['config'].settings = cs_mod

PASS = "[PASS]"
FAIL = "[FAIL]"
errors = []

# ════════════════════════════════════════════════════════════
# 1. financial_ratios
# ════════════════════════════════════════════════════════════
print("\n=== 1. financial_ratios ===")
from analytics.financial_ratios import RatioEngine

# Healthy company
kf = {
    "current_assets":      50_000_000,
    "current_liabilities": 30_000_000,
    "total_assets":       150_000_000,
    "equity":              60_000_000,
    "total_debt":          70_000_000,
    "revenue":            200_000_000,
    "pat":                 18_000_000,
    "ebitda":              32_000_000,
    "interest_expense":     7_000_000,
    "depreciation":         4_000_000,
}
engine = RatioEngine(kf, annual_debt_service=14_000_000)
result = engine.compute()
j = result.to_json()

ratio_checks = [
    # DSCR = (PAT + interest + depr) / annual_debt_service = 29M / 14M ≈ 2.07
    ("dscr computed",               result.dscr is not None),
    ("dscr > 1 (healthy)",          result.dscr is not None and result.dscr > 1.0),
    # D/E = 70M / 60M = 1.167
    ("debt_to_equity in range",     result.debt_to_equity is not None and 1.0 < result.debt_to_equity < 2.0),
    # Current = 50M / 30M = 1.667
    ("current_ratio > 1",           result.current_ratio is not None and result.current_ratio > 1.0),
    # ICR = EBITDA / interest = 32/7 ≈ 4.57
    ("interest_coverage > 3",       result.interest_coverage is not None and result.interest_coverage > 3.0),
    ("no debt service risk",        result.has_debt_service_risk == False),
    ("no leverage risk",            result.leverage_risk == False),
    # to_json keys
    ("to_json: dscr",               "dscr" in j),
    ("to_json: debt_to_equity",     "debt_to_equity" in j),
    ("to_json: current_ratio",      "current_ratio" in j),
    ("to_json: interest_coverage",  "interest_coverage" in j),
    ("to_json: ebitda_margin",      "ebitda_margin" in j),
    ("to_json: roa",                "roa" in j),
    ("to_json: has_debt_service_risk","has_debt_service_risk" in j),
]
for label, ok in ratio_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"financial_ratios: {label}")

print(f"  dscr={result.dscr} D/E={result.debt_to_equity} CR={result.current_ratio} ICR={result.interest_coverage}")

# Stressed company — should flag risks
kf_stressed = {**kf,
    "total_debt": 250_000_000,
    "equity":      60_000_000,
    "interest_expense": 20_000_000,
    "pat": -5_000_000, "ebitda": 12_000_000,
}
stressed = RatioEngine(kf_stressed).compute()
stress_checks = [
    ("stressed: leverage_risk",          stressed.leverage_risk == True),
    ("stressed: de > 3.0",               stressed.debt_to_equity is not None and stressed.debt_to_equity > 3.0),
]
for label, ok in stress_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"financial_ratios stressed: {label}")


# ════════════════════════════════════════════════════════════
# 2. five_cs_model
# ════════════════════════════════════════════════════════════
print("\n=== 2. five_cs_model ===")
from scoring.five_cs_model import FiveCsModel, FiveCsInputs, WEIGHTS

# Verify weights sum exactly to 1.0 and match spec values
weight_checks = [
    ("weights sum to 1.0",          abs(sum(WEIGHTS.values()) - 1.0) < 1e-9),
    ("character weight = 0.25",     WEIGHTS["character"]  == 0.25),
    ("capacity weight = 0.25",      WEIGHTS["capacity"]   == 0.25),
    ("capital weight = 0.20",       WEIGHTS["capital"]    == 0.20),
    ("collateral weight = 0.15",    WEIGHTS["collateral"] == 0.15),
    ("conditions weight = 0.15",    WEIGHTS["conditions"] == 0.15),
]
for label, ok in weight_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"five_cs_model weights: {label}")

# Score a medium-quality applicant
model_5c = FiveCsModel()
inputs = FiveCsInputs(
    years_in_business=8,
    litigation_risk_level="LOW",
    news_sentiment_score=0.1,
    promoter_experience_years=12,
    regulatory_compliance_score=85.0,
    dscr=1.3,
    revenue_cagr_pct=7.0,
    ebitda_margin_pct=12.0,
    net_profit_margin_pct=7.0,
    bank_risk_score=20.0,
    debt_to_equity=2.0,
    net_worth=50_000_000,
    promoter_stake_pct=55.0,
    collateral_cover_ratio=1.5,
    collateral_type="land",
    industry_outlook="neutral",
    loan_purpose_risk="low",
    macro_risk="low",
)
res5c = model_5c.score(inputs)
j5c   = res5c.to_json()

cs_checks = [
    ("composite_score > 0",         res5c.composite_score > 0),
    ("composite_score <= 100",      res5c.composite_score <= 100),
    ("grade is a string",           isinstance(res5c.grade, str)),
    ("decision in valid set",       res5c.decision in ("APPROVE","CONDITIONAL","REJECT")),
    ("credit_score is int",         isinstance(res5c.credit_score, int)),
    ("risk_category is str",        isinstance(res5c.risk_category, str)),
    ("risk_category in valid set",  res5c.risk_category in ("Low","Medium","High","Very High")),
    ("to_json: credit_score",       "credit_score" in j5c),
    ("to_json: risk_category",      "risk_category" in j5c),
    ("to_json: character",          "character" in j5c),
    ("to_json: capacity",           "capacity" in j5c),
    ("to_json: capital",            "capital" in j5c),
    ("to_json: collateral",         "collateral" in j5c),
    ("to_json: conditions",         "conditions" in j5c),
    ("credit_score == round(composite)", res5c.credit_score == int(round(res5c.composite_score))),
    # Verify formula: sum(w * score) with spec weights
    ("weighted composite correct",  abs(
        0.25 * res5c.breakdown["character"] +
        0.25 * res5c.breakdown["capacity"]  +
        0.20 * res5c.breakdown["capital"]   +
        0.15 * res5c.breakdown["collateral"]+
        0.15 * res5c.breakdown["conditions"]
        - res5c.composite_score
    ) < 0.01),
]
for label, ok in cs_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"five_cs_model: {label}")

print(f"  composite={res5c.composite_score:.1f} grade={res5c.grade} "
      f"decision={res5c.decision} credit_score={res5c.credit_score} "
      f"risk={res5c.risk_category}")
print(f"  breakdown: { {k: round(v,1) for k,v in res5c.breakdown.items()} }")

# Risk category bands
for score, expected_cat in [(85, "Low"), (65, "Medium"), (45, "High"), (30, "Very High")]:
    from scoring.five_cs_model import FiveCsResult, RISK_CATEGORIES
    r = FiveCsResult(composite_score=float(score))
    ok = r.risk_category == expected_cat
    print(f"  {PASS if ok else FAIL} score={score} -> risk_category={r.risk_category} (expected {expected_cat})")
    if not ok:
        errors.append(f"five_cs risk_category: score={score}")


# ════════════════════════════════════════════════════════════
# 3. ml_credit_model
# ════════════════════════════════════════════════════════════
print("\n=== 3. ml_credit_model ===")
from scoring.ml_credit_model import CreditMLModel, FEATURE_SCHEMA, _pd_to_risk_category

ml = CreditMLModel()

# 3a. Synthetic dataset shape
X, y = CreditMLModel.build_synthetic_dataset(n_samples=500, default_rate=0.10)
dataset_checks = [
    ("X has 500 rows",              len(X) == 500),
    ("y has 500 labels",            len(y) == 500),
    ("X has all FEATURE_SCHEMA cols",all(c in X.columns for c in FEATURE_SCHEMA)),
    ("y contains only 0/1",         set(y.unique()) == {0, 1}),
    ("~10% default rate",           0.07 <= y.mean() <= 0.13),
    ("no NaN in X",                 X.isna().sum().sum() == 0),
    ("DSCR > 0 for all",            (X["dscr"] > 0).all()),
]
for label, ok in dataset_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"ml synthetic dataset: {label}")

# 3b. Train → eval metrics
try:
    import xgboost, sklearn
    metrics = ml.train(X, y, eval_fraction=0.20, verbose=False)
    model_trained = True
    ml_train_checks = [
        ("roc_auc in metrics",      "roc_auc" in metrics),
        ("roc_auc > 0.5",           metrics.get("roc_auc", 0) > 0.5),
        ("roc_auc <= 1.0",          metrics.get("roc_auc", 0) <= 1.0),
        ("f1_score in metrics",     "f1_score" in metrics),
        ("n_train in metrics",      "n_train" in metrics),
    ]
    for label, ok in ml_train_checks:
        print(f"  {PASS if ok else FAIL} {label}")
        if not ok:
            errors.append(f"ml train metrics: {label}")
    print(f"  Train metrics: {metrics}")
except ImportError:
    print("  [SKIP] xgboost/sklearn not installed -- skipping train test")
    model_trained = False

# 3c. score() canonical output
if model_trained:
    features = dict(zip(FEATURE_SCHEMA, [0.0] * len(FEATURE_SCHEMA)))
    # typical medium-risk profile
    features.update({
        "dscr": 1.2, "debt_to_equity": 2.5, "current_ratio": 1.4,
        "interest_coverage": 2.8, "ebitda_margin": 11.0,
        "net_profit_margin": 6.0, "news_sentiment_score": -0.1,
        "litigation_risk_score": 30.0, "regulatory_compliance_score": 75.0,
    })
    result_ml = ml.score(features, credit_score=67)
else:
    # Heuristic fallback test
    features = {
        "dscr": 0.9,     # below 1 = stressed
        "debt_to_equity": 4.0,
        "ebitda_margin": 3.0,
        "litigation_risk_score": 60.0,
        "news_sentiment_score": -0.4,
    }
    result_ml = ml.score(features, credit_score=40)

ml_score_checks = [
    ("credit_score in output",          "credit_score" in result_ml),
    ("default_probability in output",   "default_probability" in result_ml),
    ("risk_category in output",         "risk_category" in result_ml),
    ("credit_score is int",             isinstance(result_ml["credit_score"], int)),
    ("default_probability in [0,1]",    0 <= result_ml["default_probability"] <= 1),
    ("risk_category is string",         isinstance(result_ml["risk_category"], str)),
    ("risk_category in valid set",      result_ml["risk_category"] in ("Low","Medium","High","Very High")),
]
for label, ok in ml_score_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"ml score(): {label}")

print("\n  -- Spec canonical output --")
print(json.dumps({
    "credit_score":        result_ml["credit_score"],
    "default_probability": result_ml["default_probability"],
    "risk_category":       result_ml["risk_category"],
}, indent=2))

# 3d. PD-to-risk mapping
pd_mapping_checks = [
    ("PD=0.05 -> Low",       _pd_to_risk_category(0.05) == "Low"),
    ("PD=0.20 -> Medium",    _pd_to_risk_category(0.20) == "Medium"),
    ("PD=0.50 -> High",      _pd_to_risk_category(0.50) == "High"),
    ("PD=0.80 -> Very High", _pd_to_risk_category(0.80) == "Very High"),
]
for label, ok in pd_mapping_checks:
    print(f"  {PASS if ok else FAIL} PD mapping: {label}")
    if not ok:
        errors.append(f"ml pd_to_risk: {label}")

# 3e. Heuristic: stressed profile should have higher PD than healthy
pd_stressed = ml._heuristic_score({"dscr": 0.5, "debt_to_equity": 8.0, "ebitda_margin": 1.0,
                                    "litigation_risk_score": 80.0, "news_sentiment_score": -0.9})
pd_healthy  = ml._heuristic_score({"dscr": 2.0, "debt_to_equity": 1.0, "ebitda_margin": 20.0,
                                    "litigation_risk_score": 5.0,  "news_sentiment_score":  0.5})
ok = pd_stressed > pd_healthy
print(f"  {PASS if ok else FAIL} heuristic: stressed_PD ({pd_stressed:.3f}) > healthy_PD ({pd_healthy:.3f})")
if not ok:
    errors.append("ml heuristic: stressed not > healthy")

# ────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
if errors:
    print(f"FAILURES ({len(errors)}):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
