"""Smoke test for research intelligence modules -- uses no network calls."""
import sys, json, types, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')

for mod_name in [
    'feedparser', 'httpx', 'bs4', 'numpy',
    'pdfplumber', 'fitz', 'pytesseract', 'PIL', 'PIL.Image', 'camelot',
]:
    sys.modules.setdefault(mod_name, types.ModuleType(mod_name))

cs_mod = types.ModuleType('config.settings')
class _Settings:
    request_timeout_seconds = 10
    news_api_key  = None
    mca_api_key   = None
    ocr_language  = 'eng'
    pdf_dpi       = 300
    gst_tolerance_pct = 5.0
cs_mod.settings = _Settings()
sys.modules['config.settings'] = cs_mod
sys.modules['config'] = types.ModuleType('config')
sys.modules['config'].settings = cs_mod

PASS = "[PASS]"
FAIL = "[FAIL]"
errors = []

# ============================================================
# 1. NewsAgent
# ============================================================
print("\n=== 1. NewsAgent ===")
from research.news_agent import NewsResult, Article, NewsAgent

fraud_article = Article(
    title="ABC Ltd director arrested for Rs 50 Crore fraud",
    url="http://test.com/1", source="Test",
    summary="CBI registered FIR against promoter for money laundering",
)
bank_article = Article(
    title="ABC Ltd account declared NPA by State Bank",
    url="http://test.com/2", source="Test",
    summary="Company under insolvency proceedings at NCLT Mumbai bench",
)
inv_article = Article(
    title="ED raids ABC Ltd offices over FEMA violations",
    url="http://test.com/3", source="Test",
    summary="Enforcement Directorate probe into foreign exchange manipulation",
)
pos_article = Article(
    title="ABC Ltd posts record revenue in Q3",
    url="http://test.com/4", source="Test",
    summary="Strong growth and dividend announced",
)

result = NewsResult(company_name="ABC Ltd")
result.articles = [fraud_article, bank_article, inv_article, pos_article]
agent = NewsAgent()
result = agent._classify_articles(result)
result.sentiment_score     = agent._compute_sentiment_score(result.articles)
result.negative_news_score = agent._compute_negative_news_score(result.articles)
result.risk_breakdown      = agent._compute_risk_breakdown(result.articles)
j = result.to_json()

news_checks = [
    ("negative_news_score in [0,1]",    0 <= result.negative_news_score <= 1),
    ("negative_news_score in to_json",  "negative_news_score" in j),
    ("sentiment_score in to_json",      "sentiment_score" in j),
    ("fraud_articles in to_json",       "fraud_articles" in j),
    ("bankruptcy_articles in to_json",  "bankruptcy_articles" in j),
    ("investigation_articles in to_json","investigation_articles" in j),
    ("fraud article classified",        fraud_article.risk_category == "fraud"),
    ("bankruptcy article classified",   bank_article.risk_category  == "bankruptcy"),
    ("investigation article classified",inv_article.risk_category   == "investigation"),
    ("positive article is positive",    pos_article.sentiment       == "positive"),
    ("risk_flags non-empty",            len(result.risk_flags) > 0),
]
for label, ok in news_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"NewsAgent: {label}")
print(f"  negative_news_score: {result.negative_news_score}")
print(f"  risk_breakdown: {result.risk_breakdown}")


# ============================================================
# 2. LitigationAgent
# ============================================================
print("\n=== 2. LitigationAgent ===")
from research.litigation_agent import LitigationAgent, LitigationResult, LegalCase

la = LitigationAgent()

ct_checks = [
    ("insolvency", la._classify_case_type("NCLT Mumbai: Corporate insolvency resolution process admitted") == "insolvency"),
    ("criminal",   la._classify_case_type("FIR filed under IPC 420 for cheating and embezzlement")       == "criminal"),
    ("recovery",   la._classify_case_type("DRT Mumbai: SARFAESI action for NPA debt recovery")           == "recovery"),
    ("civil",      la._classify_case_type("High Court: Civil suit for breach of contract")                == "civil"),
]
for label, ok in ct_checks:
    print(f"  {PASS if ok else FAIL} case type: {label}")
    if not ok:
        errors.append(f"LitigationAgent case_type: {label}")

stage_checks = [
    ("disposed",  la._detect_stage("judgment pronounced case disposed") == "disposed"),
    ("reserved",  la._detect_stage("judgment reserved for order")       == "reserved"),
    ("admitted",  la._detect_stage("petition admitted IB code")          == "admitted"),
    ("hearing",   la._detect_stage("case pending next date for hearing") == "hearing"),
]
for label, ok in stage_checks:
    print(f"  {PASS if ok else FAIL} stage: {label}")
    if not ok:
        errors.append(f"LitigationAgent stage: {label}")

ca_2_5cr  = la._extract_claim_amount("Claim of Rs 2.5 crore pending")
ca_50cr   = la._extract_claim_amount("Claimed Rs 50 Crore damages against company")
ca_none   = la._extract_claim_amount("No amount mentioned")
claim_checks = [
    ("Rs 2.5 crore = 25_000_000",   ca_2_5cr is not None and abs(ca_2_5cr - 2.5e7) < 1e4),
    ("Rs 50 Crore = 500_000_000",   ca_50cr  is not None and abs(ca_50cr  - 50e7)  < 1e4),
    ("no amount = None",             ca_none  is None),
]
for label, ok in claim_checks:
    print(f"  {PASS if ok else FAIL} claim amount: {label}")
    if not ok:
        errors.append(f"LitigationAgent claim: {label}")

lit_result = LitigationResult(
    company_name="ABC Ltd",
    cases=[
        LegalCase("1","NCLT Mumbai", status="pending",  case_type="insolvency", claim_amount=5e7),
        LegalCase("2","DRT Mumbai",  status="pending",  case_type="recovery",   claim_amount=2e7),
        LegalCase("3","HC Mumbai",   status="disposed", case_type="criminal"),
    ],
    risk_score=55.0, risk_level="MEDIUM",
    summary_text="Test summary",
)
lj = lit_result.to_json()
lit_checks = [
    ("litigation_cases == 3",    lj.get("litigation_cases") == 3),
    ("pending_cases == 2",       lj.get("pending_cases")    == 2),
    ("criminal_cases == 1",      lj.get("criminal_cases")   == 1),
    ("insolvency_cases == 1",    lj.get("insolvency_cases") == 1),
    ("total_claim matches",      abs(lj.get("total_claim_amount",0) - 7e7) < 1),
    ("litigation_risk_score",    "litigation_risk_score" in lj),
    ("litigation_risk_level",    lj.get("litigation_risk_level") == "MEDIUM"),
]
for label, ok in lit_checks:
    print(f"  {PASS if ok else FAIL} to_json: {label}")
    if not ok:
        errors.append(f"LitigationAgent to_json: {label}")


# ============================================================
# 3. RegulatoryAgent
# ============================================================
print("\n=== 3. RegulatoryAgent ===")
from research.regulatory_agent import RegulatoryAgent, RegulatoryResult, DirectorInfo

ra = RegulatoryAgent()

companies_3 = ra._simulate_din_companies("00000003")   # 3 % 13 = 3
companies_0 = ra._simulate_din_companies("00000000")   # 0 % 13 = 0

din_checks = [
    ("DIN 00000003 -> 3 cos",  len(companies_3) == 3),
    ("DIN 00000000 -> 0 cos",  len(companies_0) == 0),
    ("results are strings",    all(isinstance(c, str) for c in companies_3)),
]
for label, ok in din_checks:
    print(f"  {PASS if ok else FAIL} DIN sim: {label}")
    if not ok:
        errors.append(f"RegulatoryAgent DIN: {label}")

reg_ok  = RegulatoryResult("Test Co")
reg_ok  = ra._check_gst("27AAACT2727Q1ZW", reg_ok)
reg_bad = RegulatoryResult("Test Co")
reg_bad = ra._check_gst("INVALID123", reg_bad)
gst_checks = [
    ("valid GSTIN accepted",   reg_ok.gst_valid   == True),
    ("invalid GSTIN rejected", reg_bad.gst_valid  == False),
    ("invalid flag set",       len(reg_bad.debarment_flags) > 0),
]
for label, ok in gst_checks:
    print(f"  {PASS if ok else FAIL} GST: {label}")
    if not ok:
        errors.append(f"RegulatoryAgent GST: {label}")

reg_shell = RegulatoryResult("Test Co", cin="U12345MH2010PLC123456")
reg_shell.directors = [
    DirectorInfo(
        din="01000006", name="Shell Director",
        related_companies=[f"C{i}" for i in range(6)],  # 6 > threshold of 5
    )
]
reg_shell.gst_valid = True
reg_shell = ra._build_regulatory_flags(reg_shell)
reg_shell.compliance_score = ra._compute_compliance_score(reg_shell)

shell_checks = [
    ("shell flag set",          "director_in_multiple_shell_companies" in reg_shell.regulatory_flags),
    ("debarment message added", len(reg_shell.debarment_flags) > 0),
    ("compliance deducted",     reg_shell.compliance_score < 100),
]
for label, ok in shell_checks:
    print(f"  {PASS if ok else FAIL} shell: {label}")
    if not ok:
        errors.append(f"RegulatoryAgent flags: {label}")

rj = reg_shell.to_json()
reg_key_checks = [
    ("regulatory_flags in output",     "regulatory_flags" in rj),
    ("compliance_score in output",     "compliance_score" in rj),
    ("related_company_count",          "related_company_count" in rj),
    ("directors_in_many_companies",    rj.get("directors_in_many_companies",0) == 1),
]
for label, ok in reg_key_checks:
    print(f"  {PASS if ok else FAIL} to_json: {label}")
    if not ok:
        errors.append(f"RegulatoryAgent to_json: {label}")


# ============================================================
# 4. Orchestrator -- canonical to_json matches spec
# ============================================================
print("\n=== 4. Orchestrator (unit) ===")
from research.orchestrator import ResearchOrchestrator, ResearchPackage

orch = ResearchOrchestrator()
pkg  = ResearchPackage(company_name="ABC Ltd")
pkg.news       = result           # from NewsAgent section above
pkg.litigation = lit_result       # from LitigationAgent section above
pkg.regulatory = reg_shell        # from RegulatoryAgent section above
pkg.composite_score = orch._compute_composite(pkg.news, pkg.litigation, pkg.regulatory)
pkg.overall_risk    = orch._risk_band(pkg.composite_score)
pkg.red_flags       = orch._consolidate_flags(pkg.news, pkg.litigation, pkg.regulatory)

oj = pkg.to_json()

# Print the spec-level output
print("  -- Spec canonical output --")
print(json.dumps({
    "negative_news_score": oj["negative_news_score"],
    "litigation_cases":    oj["litigation_cases"],
    "regulatory_flags":    oj["regulatory_flags"],
}, indent=2, ensure_ascii=False))

orch_checks = [
    ("spec: negative_news_score",               "negative_news_score" in oj),
    ("spec: litigation_cases",                  "litigation_cases"    in oj),
    ("spec: regulatory_flags",                  "regulatory_flags"    in oj),
    ("negative_news_score in [0,1]",            0 <= oj["negative_news_score"] <= 1),
    ("litigation_cases == 3",                   oj["litigation_cases"] == 3),
    ("shell flag in regulatory_flags",
     "director_in_multiple_shell_companies" in oj["regulatory_flags"]),
    ("composite_score present",                 "composite_score" in oj),
    ("overall_risk present",                    "overall_risk"    in oj),
    ("red_flags non-empty",                     len(pkg.red_flags) > 0),
]
for label, ok in orch_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"Orchestrator: {label}")

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
if errors:
    print(f"FAILURES ({len(errors)}):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
