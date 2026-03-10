"""
research/litigation_agent.py
=============================
Litigation & Court Case Discovery Agent

Searches for outstanding court cases, FIRs, and regulatory orders against
a company or its promoters using:

  1. IndianKanoon API — public judgement database
  2. NCLT / DRT placeholder searches
  3. Keyword-based relevance filtering with case stage detection

Key additions over the baseline
---------------------------------
- ``LegalCase.claim_amount``  — extracted monetary claim from case text
- ``LegalCase.stage``         — "admitted" | "hearing" | "reserved" | "disposed"
- ``LegalCase.claim_amount``  — extracted or estimated claim value (float)
- ``LitigationResult.to_json()`` — canonical flat dict for pipeline output

Output structure
----------------
    {
        "litigation_cases":        3,
        "pending_cases":           2,
        "criminal_cases":          1,
        "insolvency_cases":        1,
        "total_claim_amount":  5000000.0,
        "litigation_risk_score":  55.0,
        "litigation_risk_level": "MEDIUM",
        "summary": "Found 3 legal references …"
    }

Public API
----------
    agent  = LitigationAgent()
    result = agent.search(
        company_name="ABC Manufacturing Ltd",
        cin="U12345MH2010PLC123456",
        promoter_names=["Rajesh Kumar"]
    )
    result.cases              # list[LegalCase]
    result.risk_level         # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    result.risk_score         # 0–100 float
    result.to_json()          # canonical flat dict
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import quote_plus

from config.settings import settings

logger = logging.getLogger(__name__)


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class LegalCase:
    """Represents a discovered court case or legal proceeding."""
    case_ref: str
    court: str
    status: str = "unknown"        # "pending" | "disposed" | "appeal" | "unknown"
    stage: str = "unknown"         # "admitted" | "hearing" | "reserved" | "disposed" | "unknown"
    case_type: str = ""            # "civil" | "criminal" | "insolvency" | "recovery"
    petitioner: str = ""
    respondent: str = ""
    filed_date: str = ""
    next_date: str = ""
    description: str = ""
    claim_amount: Optional[float] = None   # Claimed amount in ₹ (extracted from text)
    source_url: str = ""


@dataclass
class LitigationResult:
    """Aggregated litigation research output."""
    company_name: str
    cases: List[LegalCase] = field(default_factory=list)
    risk_level: str = "LOW"        # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    risk_score: float = 0.0        # 0–100
    summary_text: str = ""
    sources_checked: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def pending_count(self) -> int:
        return sum(1 for c in self.cases if c.status == "pending")

    @property
    def criminal_count(self) -> int:
        return sum(1 for c in self.cases if c.case_type == "criminal")

    @property
    def insolvency_count(self) -> int:
        return sum(1 for c in self.cases if c.case_type == "insolvency")

    @property
    def total_claim_amount(self) -> float:
        return sum(c.claim_amount for c in self.cases if c.claim_amount is not None)

    def to_json(self) -> Dict:
        """
        Return a canonical flat dict for pipeline integration.

        Example
        -------
        {
            "litigation_cases":        3,
            "pending_cases":           2,
            "criminal_cases":          1,
            "insolvency_cases":        1,
            "recovery_cases":          0,
            "total_claim_amount":  5000000.0,
            "litigation_risk_score":  55.0,
            "litigation_risk_level": "MEDIUM",
            "sources_checked": ["IndianKanoon:ABC Ltd"],
            "summary": "Found 3 legal references…"
        }
        """
        recovery_count = sum(1 for c in self.cases if c.case_type == "recovery")
        return {
            "litigation_cases":      len(self.cases),
            "pending_cases":         self.pending_count,
            "criminal_cases":        self.criminal_count,
            "insolvency_cases":      self.insolvency_count,
            "recovery_cases":        recovery_count,
            "total_claim_amount":    round(self.total_claim_amount, 2),
            "litigation_risk_score": round(self.risk_score, 1),
            "litigation_risk_level": self.risk_level,
            "sources_checked":       self.sources_checked,
            "summary":               self.summary_text,
        }

    def to_json_str(self, indent: int = 2) -> str:
        return json.dumps(self.to_json(), indent=indent)


# ── Agent ─────────────────────────────────────────────────────────────────────

class LitigationAgent:
    """
    Discovers legal cases and proceedings related to a company or its promoters.

    Strategy
    --------
    1. IndianKanoon JSON API — public case database (largest coverage)
    2. Stage and claim-amount extraction from case text
    3. Deduplication by case_ref
    4. Weighted risk scoring by case type × status × claim size
    """

    ECOURTS_BASE    = "https://egramswaraj.gov.in"
    NCLT_SEARCH     = "https://nclt.gov.in/case-status"
    IK_API_BASE     = "https://api.indiankanoon.org/search"

    #: Risk weight per case type (base points per case)
    RISK_WEIGHTS: Dict[str, int] = {
        "insolvency": 40,
        "criminal":   35,
        "recovery":   20,
        "civil":      10,
    }

    #: Regex to extract monetary amounts from case text (handles crore/lakh/₹)
    _AMOUNT_PATTERNS = [
        re.compile(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)\s*(?:crore|cr\.?)", re.IGNORECASE),
        re.compile(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)\s*(?:lakh|lac)", re.IGNORECASE),
        re.compile(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE),
        re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:crore|cr\.?)", re.IGNORECASE),
    ]

    def __init__(self, timeout: int | None = None) -> None:
        self.timeout = timeout or getattr(settings, "request_timeout_seconds", 15)
        self._headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
            )
        }

    # ── Public entry point ────────────────────────────────────────────────────

    def search(
        self,
        company_name: str,
        cin: Optional[str] = None,
        promoter_names: Optional[List[str]] = None,
    ) -> LitigationResult:
        """
        Search for legal cases associated with a company or its promoters.

        Parameters
        ----------
        company_name : str
            Registered company name.
        cin : str, optional
            Company Identification Number from MCA.
        promoter_names : list[str], optional
            Names of directors / promoters to search for.
        """
        result = LitigationResult(company_name=company_name)
        search_entities = [company_name] + (promoter_names or [])

        for entity in search_entities:
            # ── IndianKanoon search ────────────────────────────────────────────
            try:
                ik_cases = self._search_indiankanoon(entity)
                result.cases.extend(ik_cases)
                result.sources_checked.append(f"IndianKanoon:{entity}")
            except Exception as exc:  # noqa: BLE001
                logger.warning("IndianKanoon search failed for '%s': %s", entity, exc)
                result.errors.append(str(exc))

        # ── Deduplicate by case_ref ────────────────────────────────────────────
        seen: set = set()
        unique: List[LegalCase] = []
        for case in result.cases:
            key = case.case_ref or case.description[:50]
            if key not in seen:
                seen.add(key)
                unique.append(case)
        result.cases = unique

        # ── Risk scoring + summary ────────────────────────────────────────────
        result.risk_score  = self._compute_risk_score(result.cases)
        result.risk_level  = self._risk_band(result.risk_score)
        result.summary_text = self._generate_summary(result)

        logger.info(
            "LitigationAgent: %d cases for '%s' | risk=%s (%.1f)",
            len(result.cases), company_name, result.risk_level, result.risk_score,
        )
        return result

    # ── IndianKanoon API ──────────────────────────────────────────────────────

    def _search_indiankanoon(self, entity: str) -> List[LegalCase]:
        """
        Query IndianKanoon's unofficial JSON API.
        Returns up to 10 matching judgement records.
        """
        import httpx  # lazy import
        url = f"{self.IK_API_BASE}/?formInput={quote_plus(entity)}&pagenum=0"
        cases: List[LegalCase] = []
        try:
            with httpx.Client(
                timeout=self.timeout, headers=self._headers, follow_redirects=True
            ) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.debug("IK returned %d for '%s'", resp.status_code, entity)
                    return cases
                data = resp.json()

            for doc in data.get("docs", [])[:10]:
                title    = doc.get("title", "")
                headline = doc.get("headline", "")
                text_body = title + " " + headline

                case_type = self._classify_case_type(text_body)
                stage     = self._detect_stage(text_body)
                status    = self._detect_status(text_body)
                claim_amt = self._extract_claim_amount(text_body)

                cases.append(LegalCase(
                    case_ref =str(doc.get("tid", "")),
                    court    =doc.get("docsource", "Unknown Court"),
                    status   =status,
                    stage    =stage,
                    case_type=case_type,
                    description=(headline or title)[:250],
                    claim_amount=claim_amt,
                    source_url=f"https://indiankanoon.org/doc/{doc.get('tid', '')}",
                ))
        except Exception as exc:  # noqa: BLE001
            logger.debug("IndianKanoon API error: %s", exc)
        return cases

    # ── Classification helpers ────────────────────────────────────────────────

    @staticmethod
    def _classify_case_type(text: str) -> str:
        """Classify a case into broad categories based on keywords in text."""
        text = text.lower()
        if any(k in text for k in [
            "insolvency", "ib code", "nclt", "liquidation",
            "resolution professional", "corporate insolvency",
        ]):
            return "insolvency"
        if any(k in text for k in [
            "fir", "criminal", "arrest", "cheating", "ipc", "crpc",
            "money laundering", "fraud", "embezzlement",
        ]):
            return "criminal"
        if any(k in text for k in [
            "drt", "recovery", "sarfaesi", "npa", "debt recovery",
            "securitisation",
        ]):
            return "recovery"
        return "civil"

    @staticmethod
    def _detect_stage(text: str) -> str:
        """Detect hearing stage from case text."""
        text = text.lower()
        # "reserved" must be checked first — "judgment reserved for order" means
        # the case is NOT disposed yet; the judgment is PENDING delivery.
        if any(k in text for k in ["reserved"]):
            return "reserved"
        if any(k in text for k in ["judgment", "disposed", "dismissed", "allowed", "order passed"]):
            return "disposed"
        if any(k in text for k in ["admitted", "admission"]):
            return "admitted"
        if any(k in text for k in ["pending", "listed", "next date", "hearing"]):
            return "hearing"
        return "unknown"

    @staticmethod
    def _detect_status(text: str) -> str:
        """Determine whether the case is pending or disposed."""
        text = text.lower()
        if any(k in text for k in [
            "disposed", "dismissed", "allowed", "closed",
            "judgment", "final order",
        ]):
            return "disposed"
        if any(k in text for k in ["pending", "listed", "next date", "hearing"]):
            return "pending"
        return "unknown"

    def _extract_claim_amount(self, text: str) -> Optional[float]:
        """
        Extract the primary monetary claim amount from case text.
        Returns amount in ₹ (absolute, not lakhs/crores).
        """
        for pattern in self._AMOUNT_PATTERNS:
            m = pattern.search(text)
            if m:
                raw = m.group(1).replace(",", "")
                try:
                    amount = float(raw)
                    p_lower = pattern.pattern.lower()
                    if "crore" in p_lower or "cr" in p_lower:
                        amount *= 1e7  # crore → absolute
                    elif "lakh" in p_lower or "lac" in p_lower:
                        amount *= 1e5  # lakh → absolute
                    return amount
                except ValueError:
                    continue
        return None

    # ── Risk scoring ──────────────────────────────────────────────────────────

    def _compute_risk_score(self, cases: List[LegalCase]) -> float:
        """
        Weighted risk score [0, 100].

        Factors
        -------
        - Case type weight (insolvency=40, criminal=35, recovery=20, civil=10)
        - Pending cases get a 1.5× multiplier
        - Large claim amounts add bonus points (up to 20 per case)
        """
        total = 0.0
        for case in cases:
            base = float(self.RISK_WEIGHTS.get(case.case_type, 5))
            if case.status == "pending":
                base *= 1.5
            # Claim amount bonus: up to 20 extra points for very large claims
            if case.claim_amount and case.claim_amount > 0:
                claim_crore = case.claim_amount / 1e7
                bonus = min(claim_crore * 2, 20.0)
                base += bonus
            total += base
        return min(total, 100.0)

    @staticmethod
    def _risk_band(score: float) -> str:
        if score >= 70:
            return "CRITICAL"
        if score >= 40:
            return "HIGH"
        if score >= 20:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _generate_summary(result: LitigationResult) -> str:
        if not result.cases:
            return f"No legal cases found for {result.company_name}."
        lines = [
            f"Found {len(result.cases)} legal reference(s) for {result.company_name}.",
            f"Risk level: {result.risk_level} (score: {result.risk_score:.1f}/100)",
            f"Pending: {result.pending_count} | Criminal: {result.criminal_count} "
            f"| Insolvency: {result.insolvency_count}",
        ]
        if result.total_claim_amount > 0:
            crore = result.total_claim_amount / 1e7
            lines.append(f"Total identified claim: ₹{crore:.2f} Crore")
        if result.pending_count > 0:
            lines.append("⚠ Active pending cases detected – full due diligence required.")
        if result.criminal_count > 0:
            lines.append("🚨 Criminal proceedings detected – high reputational risk.")
        return "\n".join(lines)
