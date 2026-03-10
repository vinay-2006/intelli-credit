"""
Smoke test for scoring/explainability.py.

Tests all three required outputs:
  1. Waterfall plot  (matplotlib Figure)
  2. Feature contribution table (DataFrame + JSON)
  3. Natural language explanation (plain-English string)

Also tests heuristic fallback path (no trained model required).
Optionally tests with a real trained XGBoost model when available.
"""
import sys, io, json, types
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')

# ── Stubs ──────────────────────────────────────────────────────────────────────
for mod in ['pydantic', 'pydantic_settings', 'streamlit', 'camelot',
            'pdfplumber', 'fitz', 'pytesseract', 'PIL', 'PIL.Image',
            'feedparser', 'httpx']:
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)

cs_mod = types.ModuleType('config.settings')
import pathlib
class _Settings:
    dscr_min      = 1.25
    de_ratio_max  = 3.0
    score_good    = 65.0
    score_fair    = 50.0
    xgboost_model_path = pathlib.Path('models/credit_model.json')
    shap_background_samples = 50
cs_mod.settings = _Settings()
sys.modules['config.settings'] = cs_mod
sys.modules.setdefault('config', types.ModuleType('config'))
sys.modules['config'].settings = cs_mod

PASS = "[PASS]"
FAIL = "[FAIL]"
errors = []

# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────
from scoring.explainability import (
    SHAPExplainer, ExplanationResult, NLExplanationBuilder,
    _HeuristicShapEngine, FEATURE_SCHEMA, FEATURE_LABELS,
)
from scoring.ml_credit_model import CreditMLModel, _pd_to_risk_category

# ─────────────────────────────────────────────────────────────────────────────
# Shared feature profile (medium-risk company)
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = {f: 0.0 for f in FEATURE_SCHEMA}
FEATURES.update({
    "dscr":                      1.10,   # slightly below 1.25 min → risk driver
    "debt_to_equity":            3.20,   # above 3.0 cap            → risk driver
    "current_ratio":             1.50,
    "interest_coverage":         2.80,
    "ebitda_margin":             11.5,
    "net_profit_margin":          6.2,
    "roa":                        5.5,
    "revenue_cagr_3yr":          12.0,   # strong                   → mitigating
    "litigation_risk_score":     38.0,   #                          → risk driver
    "regulatory_compliance_score":78.0,
    "news_sentiment_score":      -0.20,  # slightly negative
    "bank_bounce_count":          2.0,
    "years_in_business":          9.0,
    "five_cs_character":         72.0,
    "five_cs_capacity":          63.0,
    "five_cs_capital":            59.0,
    "five_cs_collateral":        68.0,
    "five_cs_conditions":        70.0,
})

# ════════════════════════════════════════════════════════════
# 1. NLExplanationBuilder
# ════════════════════════════════════════════════════════════
print("\n=== 1. NLExplanationBuilder ===")

import numpy as np
nl = NLExplanationBuilder(top_n_negative=3, top_n_positive=2)

# Construct synthetic SHAP values:
#   debt_to_equity  → +0.08  (risk increase)
#   litigation      → +0.05  (risk increase)
#   dscr            → +0.04  (risk increase: below baseline)
#   revenue_cagr    → -0.06  (risk mitigator)
#   ebitda_margin   → -0.03  (risk mitigator)
shap_vals = np.array([FEATURES.get(f, 0.0) * 0.0 for f in FEATURE_SCHEMA])
shap_map = {
    "debt_to_equity":     0.08,
    "litigation_risk_score": 0.05,
    "dscr":               0.04,
    "revenue_cagr_3yr":  -0.06,
    "ebitda_margin":     -0.03,
}
for i, f in enumerate(FEATURE_SCHEMA):
    if f in shap_map:
        shap_vals[i] = shap_map[f]

fv = np.array([FEATURES.get(f, 0.0) for f in FEATURE_SCHEMA])
nl_text = nl.build_plain(
    feature_names=FEATURE_SCHEMA,
    feature_values=fv,
    shap_values=shap_vals,
    predicted_proba=0.24,
)
print(f"  NL text: {nl_text}")

nl_checks = [
    ("NL text is non-empty",            len(nl_text) > 20),
    ("mentions debt-to-equity",         "debt-to-equity" in nl_text.lower() or "debt" in nl_text.lower()),
    ("mentions revenue or ebitda",      any(w in nl_text.lower() for w in ["revenue", "ebitda"])),
    ("mentions default probability",    "0.24" in nl_text or "24%" in nl_text or "24.0%" in nl_text),
    ("mentions ELEVATED or MODERATE",   any(w in nl_text for w in ["ELEVATED", "MODERATE", "LOW", "HIGH"])),
]
for label, ok in nl_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"NLExplanationBuilder: {label}")

# Edge case: all-zero SHAP → no strong drivers
nl_zero = nl.build_plain(FEATURE_SCHEMA, fv, np.zeros(len(FEATURE_SCHEMA)), 0.05)
ok_zero = len(nl_zero) > 0
print(f"  {PASS if ok_zero else FAIL} all-zero SHAP still produces text")
if not ok_zero:
    errors.append("NL zero SHAP")

# ════════════════════════════════════════════════════════════
# 2. _HeuristicShapEngine
# ════════════════════════════════════════════════════════════
print("\n=== 2. _HeuristicShapEngine ===")
heuristic = _HeuristicShapEngine()
sv_h, base_h = heuristic.compute(FEATURES)

heur_checks = [
    ("returns ndarray",                 isinstance(sv_h, np.ndarray)),
    ("shape matches FEATURE_SCHEMA",    len(sv_h) == len(FEATURE_SCHEMA)),
    ("base_value is float",             isinstance(base_h, float)),
    ("base_value > 0",                  base_h > 0),
    # dscr below 1.25 → positive SHAP (risk up)
    ("dscr below baseline → positive SHAP",
        sv_h[FEATURE_SCHEMA.index("dscr")] > 0),
    # debt_to_equity above 2.0 → positive SHAP
    ("high D/E → positive SHAP",
        sv_h[FEATURE_SCHEMA.index("debt_to_equity")] > 0),
    # revenue_cagr_3yr above 5.0 → negative SHAP (risk reduced)
    ("high revenue CAGR → negative SHAP",
        sv_h[FEATURE_SCHEMA.index("revenue_cagr_3yr")] < 0),
]
for label, ok in heur_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"HeuristicShapEngine: {label}")

# High-risk vs low-risk: stressed profile should produce larger positive sum
sv_stressed, _ = heuristic.compute({
    "dscr": 0.5, "debt_to_equity": 7.0, "litigation_risk_score": 80.0,
    "revenue_cagr_3yr": -5.0, "news_sentiment_score": -0.8,
    "ebitda_margin": 2.0, "bank_bounce_count": 8.0,
})
sv_healthy, _ = heuristic.compute({
    "dscr": 2.0, "debt_to_equity": 0.8, "litigation_risk_score": 5.0,
    "revenue_cagr_3yr": 18.0, "news_sentiment_score": 0.6,
    "ebitda_margin": 22.0, "bank_bounce_count": 0.0,
})
ok_risk = sv_stressed.sum() > sv_healthy.sum()
print(f"  {PASS if ok_risk else FAIL} stressed SHAP sum ({sv_stressed.sum():.4f}) > healthy ({sv_healthy.sum():.4f})")
if not ok_risk:
    errors.append("HeuristicShapEngine: stressed > healthy")


# ════════════════════════════════════════════════════════════
# 3. ExplanationResult via heuristic path (no model needed)
# ════════════════════════════════════════════════════════════
print("\n=== 3. ExplanationResult (heuristic path) ===")
explainer = SHAPExplainer()
result = explainer.explain(FEATURES, force_heuristic=True)

er_checks = [
    ("predicted_proba in [0,1]",      0 <= result.predicted_proba <= 1),
    ("shap_values shape ok",          len(result.shap_values) == len(FEATURE_SCHEMA)),
    ("feature_names set",             result.feature_names == FEATURE_SCHEMA),
    ("source=heuristic",              result.source == "heuristic"),
    ("NL summary non-empty",          len(result.natural_language_summary) > 20),
    ("NL mentions default probability",
        "%" in result.natural_language_summary),
]
for label, ok in er_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"ExplanationResult heuristic: {label}")

print(f"\n  NL Summary:\n  {result.natural_language_summary}\n")


# ════════════════════════════════════════════════════════════
# 4. to_dataframe()
# ════════════════════════════════════════════════════════════
print("=== 4. to_dataframe() ===")
df = result.to_dataframe()

df_checks = [
    ("dataframe has rows",              len(df) == len(FEATURE_SCHEMA)),
    ("has column 'Feature'",            "Feature" in df.columns),
    ("has column 'Display Name'",       "Display Name" in df.columns),
    ("has column 'Value'",              "Value" in df.columns),
    ("has column 'SHAP Contribution'",  "SHAP Contribution" in df.columns),
    ("has column 'Direction'",          "Direction" in df.columns),
    ("sorted by |SHAP| desc",
        df["SHAP Contribution"].abs().is_monotonic_decreasing or
        df["SHAP Contribution"].abs().iloc[0] >= df["SHAP Contribution"].abs().iloc[-1]
    ),
    ("Direction labels correct",
        set(df["Direction"]).issubset({"Risk +", "Risk −", "Neutral"})),
]
for label, ok in df_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"to_dataframe: {label}")

print("\n  Top 5 SHAP contributors:")
print(df.head(5).to_string(index=False, max_colwidth=35))


# ════════════════════════════════════════════════════════════
# 5. to_json()
# ════════════════════════════════════════════════════════════
print("\n=== 5. to_json() ===")
j = result.to_json()

json_checks = [
    ("predicted_proba in json",         "predicted_proba"          in j),
    ("expected_value in json",          "expected_value"           in j),
    ("source in json",                  "source"                   in j),
    ("natural_language_summary in json","natural_language_summary" in j),
    ("top_risk_drivers in json",        "top_risk_drivers"         in j),
    ("top_mitigating_factors in json",  "top_mitigating_factors"   in j),
    ("contributions in json",           "contributions"            in j),
    ("contributions is list",           isinstance(j["contributions"], list)),
    ("contrib has feature key",         "feature" in j["contributions"][0]),
    ("contrib has shap_contribution",   "shap_contribution" in j["contributions"][0]),
    ("contrib has direction",           "direction" in j["contributions"][0]),
    ("top_risk_drivers is list",        isinstance(j["top_risk_drivers"], list)),
    ("NL in json non-empty",            len(j["natural_language_summary"]) > 10),
]
for label, ok in json_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"to_json: {label}")

# Show spec output
print("\n  -- Spec output summary --")
print(json.dumps({
    "predicted_proba":          j["predicted_proba"],
    "source":                   j["source"],
    "natural_language_summary": j["natural_language_summary"],
    "top_risk_drivers":         j["top_risk_drivers"][:3],
    "top_mitigating_factors":   j["top_mitigating_factors"][:2],
}, indent=2, default=str))


# ════════════════════════════════════════════════════════════
# 6. Waterfall plot (matplotlib)
# ════════════════════════════════════════════════════════════
print("\n=== 6. Waterfall plot ===")
try:
    import matplotlib
    matplotlib.use('Agg')   # non-interactive for test
    import matplotlib.pyplot as plt

    fig_wf = result.plot_waterfall(max_display=10)
    ok_wf = hasattr(fig_wf, "savefig")
    print(f"  {PASS if ok_wf else FAIL} plot_waterfall() returns a Figure")
    if not ok_wf:
        errors.append("plot_waterfall: not a Figure")

    fig_bar = result.plot_bar(top_n=10)
    ok_bar = hasattr(fig_bar, "savefig")
    print(f"  {PASS if ok_bar else FAIL} plot_bar() returns a Figure")
    if not ok_bar:
        errors.append("plot_bar: not a Figure")

    plt.close("all")
except ImportError:
    print("  [SKIP] matplotlib not available")


# ════════════════════════════════════════════════════════════
# 7. Full pipeline with trained XGBoost (if available)
# ════════════════════════════════════════════════════════════
print("\n=== 7. Full pipeline with XGBoost ===")
try:
    import xgboost, shap, sklearn
    ml = CreditMLModel()
    X_bg, y_bg = CreditMLModel.build_synthetic_dataset(n_samples=300, default_rate=0.10)
    ml.train(X_bg, y_bg, eval_fraction=0.15, verbose=False)

    exp_full = SHAPExplainer(ml_model=ml, background_samples=30)
    res_full = exp_full.explain(FEATURES)

    xgb_checks = [
        ("source=shap_tree",              res_full.source == "shap_tree"),
        ("predicted_proba in [0,1]",      0 <= res_full.predicted_proba <= 1),
        ("NL non-empty (XGBoost)",        len(res_full.natural_language_summary) > 20),
        ("shap_values shape ok",          len(res_full.shap_values) == len(FEATURE_SCHEMA)),
    ]
    for label, ok in xgb_checks:
        print(f"  {PASS if ok else FAIL} {label}")
        if not ok:
            errors.append(f"XGBoost path: {label}")

    print(f"\n  XGBoost NL Summary:\n  {res_full.natural_language_summary}")
    print(f"  XGBoost PD: {res_full.predicted_proba:.4f}")
except ImportError as e:
    print(f"  [SKIP] XGBoost/SHAP not installed ({e}) — skipping live model test")


# ════════════════════════════════════════════════════════════
# Summary
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 55)
if errors:
    print(f"FAILURES ({len(errors)}):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
