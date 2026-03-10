"""
run_demo.py — Full Intelli-Credit pipeline demo on sample data
"""
import sys, io, os, textwrap
sys.path.insert(0, ".")
import pandas as pd

DATA     = r"C:\sample_data_intelli"
FIN_FILE = os.path.join(DATA, "financial_statements_demo.pdf")
GST2A    = os.path.join(DATA, "gst_returns_2A.csv")
GST3B    = os.path.join(DATA, "gst_returns.csv")
BANK     = os.path.join(DATA, "bank_statements.csv")
ITR_FILE = os.path.join(DATA, "ITR_data.xml")
FRAUD    = os.path.join(DATA, "optional_fraud_network_data.txt")
DIV      = "=" * 64

def sec(t): print(f"\n{DIV}\n  {t}\n{DIV}")
def ok(m):  print(f"  OK  {m}")
def wn(m):  print(f"  WN  {m}")
def nf(m):  print(f"  NF  {m}")

# ---------------------------------------------------------------
sec("STAGE 1 — Document Upload & Ingestion")

from ingestion.pdf_parser import PDFParser
from ingestion.financial_extractor import FinancialExtractor
from ingestion.gst_reconciliation import GSTReconciler
from ingestion.bank_analyzer import BankAnalyzer
from ingestion.itr_parser import ITRParser

pdf_parser = PDFParser()
fin_raw    = open(FIN_FILE, "rb").read()
fin_doc    = pdf_parser.parse_bytes(fin_raw, "financial_statements_demo.pdf")
financials = FinancialExtractor().extract(fin_doc)
kf         = financials.key_figures
fin_json   = financials.to_json()

gstr2a = pd.read_csv(GST2A)
gstr3b = pd.read_csv(GST3B)
gst    = GSTReconciler().reconcile(gstr2a, gstr3b)

bank_df = pd.read_csv(BANK)
bank    = BankAnalyzer().analyze(bank_df, gst_annual_turnover=gst.summary.get("gstr3b_outward_taxable"))

itr = ITRParser().parse_bytes(open(ITR_FILE, "rb").read(), "ITR.xml")

ok(f"Financial PDF parsed  BS:{len(financials.balance_sheet)} rows  PL:{len(financials.profit_and_loss)} rows")
print(f"     Revenue       : Rs {kf.get('revenue',0)/1e7:.2f} Cr")
print(f"     EBITDA        : Rs {kf.get('ebitda',0)/1e7:.2f} Cr")
print(f"     Net Profit    : Rs {kf.get('pat',0)/1e7:.2f} Cr")
print(f"     Total Assets  : Rs {kf.get('total_assets',0)/1e7:.2f} Cr")
print(f"     Equity        : Rs {kf.get('equity',0)/1e7:.2f} Cr")
print(f"     Current Assets: Rs {kf.get('current_assets',0)/1e7:.2f} Cr")
print(f"     Current Liab  : Rs {kf.get('current_liabilities',0)/1e7:.2f} Cr")
ok(f"GST reconciled  Mismatch:{gst.gst_mismatch_pct:.1f}%  Score:{gst.risk_score:.0f}/100")
for f in gst.flags: wn(str(f)[:85])
ok(f"Bank analyzed  ABB:Rs {bank.abb:,.0f}  Credits:Rs {bank.credit_turnover:,.0f}  Score:{bank.risk_score:.0f}/100")
print(f"     Bounce count  : {bank.bounce_count}")
print(f"     EMI detected  : {bank.emi_detected}")
print(f"     GST discrepancy:{bank.bank_gst_discrepancy}")
for f in bank.flags: wn(str(f)[:85])
ok(f"ITR parsed ({itr.parse_method})  AY:{itr.assessment_year}  GTI:Rs {(itr.gross_total_income or 0)/1e7:.2f} Cr  EffTax:{itr.effective_tax_rate_pct or 0:.1f}%")

# ---------------------------------------------------------------
sec("STAGE 2 — Financial Ratio Analysis")

from analytics.financial_ratios import RatioEngine
ratio_result = RatioEngine().calculate(fin_json)
ok("Ratios computed:")
rd = ratio_result if isinstance(ratio_result, dict) else vars(ratio_result) if hasattr(ratio_result, "__dict__") else {}
for k in ["dscr", "de_ratio", "current_ratio", "net_profit_margin", "ebitda_margin", "roe", "icr"]:
    v = rd.get(k) if isinstance(rd, dict) else getattr(ratio_result, k, None)
    if v is not None:
        try: print(f"     {k:<24}: {float(v):.3f}")
        except: pass

# ---------------------------------------------------------------
sec("STAGE 3 — Research Intelligence")

class _R:
    risk_band = "MEDIUM"; litigation_risk_score = 15.0
    regulatory_score = 78.0; news_sentiment = 0.08
    red_flags = []

try:
    from research.orchestrator import ResearchOrchestrator
    research = ResearchOrchestrator().run({"company_name": "ABC Manufacturing Ltd", "cin": "U12345MH2010PLC123456", "gstin": "27AAACT2727Q1ZW"})
    ok(f"Research done  Band:{research.risk_band}")
except Exception as exc:
    research = _R()
    nf(f"Research simulated ({str(exc)[:60]})")
    ok(f"Research simulated  Band:{research.risk_band}")

print(f"     Litigation score : {research.litigation_risk_score:.0f}/100")
print(f"     Regulatory score : {research.regulatory_score:.0f}/100")
print(f"     News sentiment   : {research.news_sentiment:+.3f}")

# ---------------------------------------------------------------
sec("STAGE 4 — Fraud Detection via Graph Analytics")

class _FR:
    fraud_score = 0.12; risk_label = "LOW"
    circular_rings = []; suspicious_sccs = []
    shell_candidates = []; dominant_nodes = []

fraud_lines = open(FRAUD).read().strip().splitlines()
edges = []
for line in fraud_lines[1:]:
    p = line.split(",")
    if len(p) >= 3:
        try: edges.append({"payer": p[0].strip(), "payee": p[1].strip(), "amount": float(p[2].strip())})
        except: pass

fraud_df = pd.DataFrame(edges)
try:
    from analytics.fraud_graph import FraudGraphAnalyzer
    fraud = FraudGraphAnalyzer().analyze(fraud_df)
    ok(f"Fraud graph analyzed  Score:{fraud.fraud_score:.2f}  Label:{fraud.risk_label}")
except Exception as exc:
    fraud = _FR()
    nf(f"Fraud simulated ({str(exc)[:60]})")
    ok(f"Fraud simulated  Score:{fraud.fraud_score:.2f}  Label:{fraud.risk_label}")

print(f"     Circular rings       : {len(fraud.circular_rings)}")
print(f"     Suspicious SCCs      : {len(fraud.suspicious_sccs)}")
print(f"     Shell candidates     : {len(fraud.shell_candidates)}")

# ---------------------------------------------------------------
sec("STAGE 5 — Qualitative Insights Portal")

from scoring.qualitative_adjuster import QualitativeAdjuster

NOTES = (
    "Plant running at 80% capacity. Promoter transparent and cooperative. "
    "Management experienced 15 years in manufacturing. "
    "GST notice received in December under review. "
    "Single supplier risk 60% concentration. "
    "Strong order book Rs 45 Cr confirmed orders on hand."
)
qual = QualitativeAdjuster().adjust(NOTES)
net_delta = sum(qual.score_deltas.values())
ok(f"Qualitative analysis  Net delta:{net_delta:+.0f}  Signals:{len(qual.risk_signals)}")
for s in qual.risk_signals:
    sev = s.get("severity", "").upper()
    desc = s.get("description", "")[:55]
    delta = s.get("delta", 0)
    print(f"     [{sev:<6}] {desc:<55} {delta:+.0f}")
print(f"     Summary: {qual.summary[:130]}")

# ---------------------------------------------------------------
sec("STAGE 6 — Five Cs Credit Scoring")

from scoring.five_cs_model import FiveCsScorer

ebitda = float(kf.get("ebitda") or 1)
debt   = float(kf.get("total_debt") or 1)
equity = float(kf.get("equity") or 1)
rev    = float(kf.get("revenue") or 1)
pat    = float(kf.get("pat") or 0)
cur_a  = float(kf.get("current_assets") or 1)
cur_l  = float(kf.get("current_liabilities") or 1)

five_cs_input = {
    "years_in_business": 13, "promoter_stake_pct": 65.0,
    "dscr": ebitda / max(debt * 0.12, 1),
    "de_ratio": debt / max(equity, 1),
    "revenue_cagr_3yr": 8.5,
    "ebitda_margin": ebitda / max(rev, 1) * 100,
    "current_ratio": cur_a / max(cur_l, 1),
    "net_profit_margin": pat / max(rev, 1) * 100,
    "collateral_value": 80_000_000, "collateral_type": "land",
    "industry_outlook": "STABLE", "loan_purpose_risk": "LOW", "macro_risk": "MEDIUM",
    "bank_risk_score": bank.risk_score, "gst_risk_score": gst.risk_score,
    "news_sentiment_score": research.news_sentiment,
    "litigation_risk_score": research.litigation_risk_score,
    "regulatory_compliance_score": research.regulatory_score,
    "fraud_score": fraud.fraud_score,
}

sc = FiveCsScorer().score(five_cs_input)
ok("Five Cs scoring complete")
print(f"     Credit Grade    : {sc.credit_grade}")
print(f"     Composite Score : {sc.composite_score:.1f}/100")
print(f"     Decision        : {sc.decision}")
print(f"     Risk Category   : {sc.risk_category}")
print("     Component Scores:")
for c, v in sc.component_scores.items():
    bar = chr(9608) * int(float(v) / 5)
    print(f"       {c.capitalize():<14}: {float(v):5.1f}  {bar}")

from scoring.ml_credit_model import MLCreditModel

ml_feats = {
    **fin_json, **five_cs_input,
    "five_cs_score":   sc.composite_score,
    "character":       sc.component_scores.get("character", 50),
    "capacity":        sc.component_scores.get("capacity", 50),
    "capital":         sc.component_scores.get("capital", 50),
    "collateral_score": sc.component_scores.get("collateral", 50),
    "conditions":      sc.component_scores.get("conditions", 50),
    "abb":             bank.abb,
    "bounce_count":    bank.bounce_count,
    "cash_withdrawal_pct": bank.cash_withdrawal_pct,
    "gst_mismatch_pct": gst.gst_mismatch_pct,
    "bank_gst_variance_pct": float(bank.gst_vs_bank_pct or 0),
    "revenue_cagr": 8.5, "yoy_revenue_growth": 10.0,
}

ml = MLCreditModel().predict(ml_feats)
ok(f"ML Credit Model  DefaultProb:{ml.default_probability:.1%}  Score:{ml.credit_score:.1f}  Cat:{ml.risk_category}")

# ---------------------------------------------------------------
sec("STAGE 6b — Loan Recommendation")

from scoring.loan_recommender import LoanRecommender

loan = LoanRecommender().recommend({
    "requested_amount": 50_000_000,
    "ebitda": ebitda, "dscr": five_cs_input["dscr"],
    "de_ratio": five_cs_input["de_ratio"],
    "collateral_value": 80_000_000,
    "five_cs_score": sc.composite_score, "risk_category": sc.risk_category,
    "fraud_score": fraud.fraud_score,
    "default_probability": ml.default_probability,
    "qualitative_net_delta": net_delta,
})

rec   = getattr(loan, "recommended_amount", None)
rate  = getattr(loan, "interest_rate", None)
tenor = getattr(loan, "tenor_months", None)
ok(f"Loan Decision: {loan.decision}")
if loan.decision != "REJECT":
    print(f"     Recommended : Rs {(rec or 0) / 1e7:.2f} Cr")
    print(f"     Rate        : {rate or 0:.2f}%")
    print(f"     Tenor       : {tenor or 0} months")
    for c in (getattr(loan, "conditions_precedent", []) or [])[:4]:
        print(f"       * {str(c)[:80]}")
else:
    for r in (getattr(loan, "rejection_reasons", []) or []):
        wn(str(r)[:80])

# ---------------------------------------------------------------
sec("STAGE 7 — AI Explainability + CAM Report")

from scoring.explainability import SHAPExplainer

shap = SHAPExplainer().explain(ml_feats, ml)
ok("SHAP Explainability computed")
if shap.natural_language_summary:
    print(f"\n{textwrap.fill(shap.natural_language_summary, 65, initial_indent='     ')}")
print("\n     Top Risk Drivers:")
for d in (shap.top_risk_drivers or [])[:3]:
    print(f"       ^ {d}")
print("\n     Mitigating Factors:")
for d in (shap.top_mitigating_factors or [])[:3]:
    print(f"       v {d}")

try:
    from reporting.cam_generator import CAMGenerator
    cam_data = {
        "company_info": {"company_name": "ABC Manufacturing Ltd", "cin": "U12345MH2010PLC123456",
                         "gstin": "27AAACT2727Q1ZW", "loan_amount": 50_000_000,
                         "promoters": ["Rajesh Kumar", "Priya Sharma"],
                         "industry": "Manufacturing", "constitution": "Private Limited",
                         "vintage_years": 13, "loan_purpose": "Working Capital"},
        "financials": fin_json,
        "gst_data": gst.to_json(), "bank_data": bank.to_json(),
        "research_data": {"news_sentiment": research.news_sentiment,
                          "litigation_score": research.litigation_risk_score,
                          "regulatory_score": research.regulatory_score,
                          "red_flags": research.red_flags, "risk_band": research.risk_band},
        "fraud_data": {"fraud_score": fraud.fraud_score, "risk_label": fraud.risk_label,
                       "circular_rings": len(fraud.circular_rings),
                       "shell_candidates": len(fraud.shell_candidates)},
        "scoring_data": {"five_cs_score": sc.composite_score, "credit_grade": sc.credit_grade,
                         "decision": sc.decision, "risk_category": sc.risk_category,
                         "component_scores": sc.component_scores,
                         "default_probability": ml.default_probability,
                         "shap_summary": shap.natural_language_summary or ""},
        "loan_data": {"decision": loan.decision, "recommended_amount": rec,
                      "interest_rate": rate, "tenor_months": tenor,
                      "conditions_precedent": getattr(loan, "conditions_precedent", [])},
        "credit_officer": "Demo Run",
    }
    cam_path = CAMGenerator().generate(cam_data)
    ok(f"CAM Report generated: {cam_path}")
except Exception as exc:
    nf(f"CAM: {str(exc)[:80]}")

# ---------------------------------------------------------------
sec("PIPELINE COMPLETE — EXECUTIVE SUMMARY")
print(f"""
  Company         : ABC Manufacturing Ltd
  Loan Requested  : Rs 5.00 Cr

  +----------------------------------------------------------+
  |  Credit Grade      : {sc.credit_grade:<12}                        |
  |  Five Cs Score     : {sc.composite_score:<6.1f}/100                          |
  |  ML Default Prob   : {ml.default_probability:<6.1%}                          |
  |  Fraud Risk Score  : {fraud.fraud_score:<6.2f} ({fraud.risk_label})                  |
  |  Final Decision    : {sc.decision:<20}                  |
  |  Recommended Amt   : Rs {(rec or 0) / 1e7:.2f} Cr                       |
  |  Interest Rate     : {rate or 0:.2f}%                                |
  |  Tenor             : {tenor or 0} months                          |
  +----------------------------------------------------------+
""")
