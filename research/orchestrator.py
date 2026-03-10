"""
research/orchestrator.py
=========================
Research Pipeline Orchestrator

Runs all three research agents (News, Litigation, Regulatory) in parallel
using ``ThreadPoolExecutor`` and merges their results into a unified
``ResearchPackage`` with a canonical ``to_json()`` output matching the
pipeline specification:

    {
        "negative_news_score":   0.42,
        "litigation_cases":      3,
        "regulatory_flags":      ["director_in_multiple_shell_companies"]
    }

The full package also includes:
    - Weighted composite risk score  (0–100)
    - Overall risk band              ("LOW" | "MEDIUM" | "HIGH" | "CRITICAL")
    - Consolidated red_flags list    (human-readable, for dashboards / CAM)
    - Individual agent sub-reports   (news, litigation, regulatory)

Public API
----------
    orch = ResearchOrchestrator()
    package = orch.run(
        company_name="ABC Manufacturing Ltd",
        cin="U12345MH2010PLC123456",
        gstin="27AAACT2727Q1ZW",
        promoter_names=["Rajesh Kumar"],
        promoter_dins=["01234567"]
    )

    package.to_json()        # canonical output dict (matches spec)
    package.overall_risk     # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    package.red_flags        # consolidated list of alert strings
    package.composite_score  # 0–100 float
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from research.news_agent import NewsAgent, NewsResult
from research.litigation_agent import LitigationAgent, LitigationResult
from research.regulatory_agent import RegulatoryAgent, RegulatoryResult

logger = logging.getLogger(__name__)


# ── Unified result container ──────────────────────────────────────────────────

@dataclass
class ResearchPackage:
    """
    Unified output from all research intelligence agents.

    Attributes
    ----------
    news         : Output of NewsAgent.fetch()
    litigation   : Output of LitigationAgent.search()
    regulatory   : Output of RegulatoryAgent.verify()
    overall_risk : Derived risk band
    composite_score : Weighted 0–100 risk score
    red_flags    : Consolidated list of all risk alerts (for dashboard/CAM)
    errors       : Any agent-level errors (non-fatal)
    """
    company_name: str
    news: Optional[NewsResult] = None
    litigation: Optional[LitigationResult] = None
    regulatory: Optional[RegulatoryResult] = None

    overall_risk: str = "LOW"          # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    composite_score: float = 0.0       # Weighted 0–100 risk score
    red_flags: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def has_critical_issues(self) -> bool:
        return self.overall_risk in ("HIGH", "CRITICAL")

    # ── Canonical pipeline output ─────────────────────────────────────────────

    def to_json(self) -> Dict:
        """
        Return the canonical flat dict matching the pipeline specification.

        Minimal output (always present)
        --------------------------------
        {
            "negative_news_score":   0.42,
            "litigation_cases":      3,
            "regulatory_flags":      ["director_in_multiple_shell_companies"]
        }

        Extended output (full signal set)
        ----------------------------------
        {
            "negative_news_score":      0.42,
            "sentiment_score":         -0.15,
            "fraud_articles":               4,
            "bankruptcy_articles":          3,
            "investigation_articles":       6,
            "news_risk_flag_count":         5,

            "litigation_cases":             3,
            "pending_cases":                2,
            "criminal_cases":               1,
            "insolvency_cases":             1,
            "total_claim_amount":     5000000.0,
            "litigation_risk_score":       55.0,
            "litigation_risk_level":  "MEDIUM",

            "regulatory_flags":  ["director_in_multiple_shell_companies"],
            "compliance_score":            80.0,
            "related_company_count":       12,
            "disqualified_directors":       0,
            "open_charges":                 1,

            "composite_score":             42.0,
            "overall_risk":           "MEDIUM",
            "red_flag_count":               6,
        }
        """
        # ── News signals ──────────────────────────────────────────────────────
        news_j: Dict = {}
        if self.news:
            news_j = self.news.to_json()

        # ── Litigation signals ────────────────────────────────────────────────
        lit_j: Dict = {}
        if self.litigation:
            lit_j = self.litigation.to_json()

        # ── Regulatory signals ────────────────────────────────────────────────
        reg_j: Dict = {}
        if self.regulatory:
            reg_j = self.regulatory.to_json()

        return {
            # ── spec-required keys ────────────────────────────────────────────
            "negative_news_score":      news_j.get("negative_news_score", 0.0),
            "litigation_cases":         lit_j.get("litigation_cases", 0),
            "regulatory_flags":         reg_j.get("regulatory_flags", []),

            # ── extended news ─────────────────────────────────────────────────
            "sentiment_score":          news_j.get("sentiment_score", 0.0),
            "fraud_articles":           news_j.get("fraud_articles", 0),
            "bankruptcy_articles":      news_j.get("bankruptcy_articles", 0),
            "investigation_articles":   news_j.get("investigation_articles", 0),
            "news_risk_flag_count":     news_j.get("risk_flag_count", 0),

            # ── extended litigation ───────────────────────────────────────────
            "pending_cases":            lit_j.get("pending_cases", 0),
            "criminal_cases":           lit_j.get("criminal_cases", 0),
            "insolvency_cases":         lit_j.get("insolvency_cases", 0),
            "total_claim_amount":       lit_j.get("total_claim_amount", 0.0),
            "litigation_risk_score":    lit_j.get("litigation_risk_score", 0.0),
            "litigation_risk_level":    lit_j.get("litigation_risk_level", "LOW"),

            # ── extended regulatory ───────────────────────────────────────────
            "compliance_score":         reg_j.get("compliance_score", 100.0),
            "related_company_count":    reg_j.get("related_company_count", 0),
            "disqualified_directors":   reg_j.get("disqualified_directors", 0),
            "open_charges":             reg_j.get("open_charges", 0),

            # ── composite ─────────────────────────────────────────────────────
            "composite_score":          round(self.composite_score, 1),
            "overall_risk":             self.overall_risk,
            "red_flag_count":           len(self.red_flags),
        }

    def to_json_str(self, indent: int = 2) -> str:
        return json.dumps(self.to_json(), indent=indent, default=str)


# ── Orchestrator ──────────────────────────────────────────────────────────────

class ResearchOrchestrator:
    """
    Coordinates parallel execution of all research agents and consolidates
    their outputs into a unified ``ResearchPackage``.

    Composite score weights
    -----------------------
    Litigation  : 45%  (highest weight — direct financial / criminal risk)
    Regulatory  : 30%  (compliance obligations, director disqualifications)
    News        : 25%  (reputation / early warning signal)

    Parameters
    ----------
    max_workers : int
        Thread pool size. Default = 3 (one thread per agent).
    """

    WEIGHTS = {
        "news":       0.25,
        "litigation": 0.45,
        "regulatory": 0.30,
    }

    def __init__(self, max_workers: int = 3) -> None:
        self.max_workers = max_workers
        self._news_agent       = NewsAgent()
        self._litigation_agent = LitigationAgent()
        self._regulatory_agent = RegulatoryAgent()

    # ── Public entry point ────────────────────────────────────────────────────

    def run(
        self,
        company_name: str,
        cin: Optional[str] = None,
        gstin: Optional[str] = None,
        promoter_names: Optional[List[str]] = None,
        promoter_dins: Optional[List[str]] = None,
    ) -> ResearchPackage:
        """
        Execute all research agents in parallel and combine results.

        Parameters
        ----------
        company_name : str
            Full legal name of the company.
        cin : str, optional
            MCA Company Identification Number.
        gstin : str, optional
            GST registration number (15-char GSTIN).
        promoter_names : list[str], optional
            Promoter / director names for litigation search.
        promoter_dins : list[str], optional
            Director Identification Numbers for DIN network analysis.

        Returns
        -------
        ResearchPackage
        """
        package = ResearchPackage(company_name=company_name)

        # ── Define tasks ──────────────────────────────────────────────────────
        tasks = {
            "news": lambda: self._news_agent.fetch(
                company_name=company_name,
            ),
            "litigation": lambda: self._litigation_agent.search(
                company_name=company_name,
                cin=cin,
                promoter_names=promoter_names,
            ),
            "regulatory": lambda: self._regulatory_agent.verify(
                company_name=company_name,
                cin=cin,
                gstin=gstin,
                promoter_dins=promoter_dins,
            ),
        }

        # ── Parallel execution ────────────────────────────────────────────────
        results: Dict = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {executor.submit(fn): name for name, fn in tasks.items()}
            for future in as_completed(future_map):
                name = future_map[future]
                try:
                    results[name] = future.result()
                    logger.info("Research agent '%s' completed.", name)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Research agent '%s' failed: %s", name, exc)
                    package.errors.append(f"{name} agent error: {exc}")

        # ── Unpack ────────────────────────────────────────────────────────────
        package.news       = results.get("news")
        package.litigation = results.get("litigation")
        package.regulatory = results.get("regulatory")

        # ── Composite score ───────────────────────────────────────────────────
        package.composite_score = self._compute_composite(
            news=package.news,
            litigation=package.litigation,
            regulatory=package.regulatory,
        )
        package.overall_risk = self._risk_band(package.composite_score)

        # ── Consolidate red flags ─────────────────────────────────────────────
        package.red_flags = self._consolidate_flags(
            package.news, package.litigation, package.regulatory
        )

        logger.info(
            "Research complete: '%s' | composite=%.1f | risk=%s | flags=%d",
            company_name, package.composite_score,
            package.overall_risk, len(package.red_flags),
        )
        return package

    # ── Scoring helpers ───────────────────────────────────────────────────────

    def _compute_composite(
        self,
        news: Optional[NewsResult],
        litigation: Optional[LitigationResult],
        regulatory: Optional[RegulatoryResult],
    ) -> float:
        """
        Compute a weighted composite risk score [0, 100].

        News score    : convert sentiment to risk (negative = high risk)
        Lit. score    : raw risk_score from LitigationAgent
        Reg. score    : inverse of compliance (100 − compliance_score)
        """
        news_score = self._news_risk_score(news)
        lit_score  = litigation.risk_score if litigation else 0.0
        reg_score  = (
            (100.0 - regulatory.compliance_score) if regulatory else 0.0
        )

        composite = (
            news_score * self.WEIGHTS["news"]
            + lit_score * self.WEIGHTS["litigation"]
            + reg_score * self.WEIGHTS["regulatory"]
        )
        return round(min(composite, 100.0), 2)

    @staticmethod
    def _news_risk_score(news: Optional[NewsResult]) -> float:
        """
        Convert news sentiment & negative_news_score to a risk score [0, 100].

        - Negative-news fraction contributes up to 60 points
        - One point per risk flag (capped at an additional 40 points)
        """
        if news is None:
            return 0.0
        base        = news.negative_news_score * 60.0
        flag_bonus  = min(len(news.risk_flags) * 4, 40.0)
        return round(min(base + flag_bonus, 100.0), 2)

    @staticmethod
    def _risk_band(score: float) -> str:
        if score >= 70:
            return "CRITICAL"
        if score >= 45:
            return "HIGH"
        if score >= 25:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _consolidate_flags(
        news: Optional[NewsResult],
        litigation: Optional[LitigationResult],
        regulatory: Optional[RegulatoryResult],
    ) -> List[str]:
        """
        Merge and de-duplicate all risk flags from each agent into a
        single consolidated list sorted by severity.
        """
        flags: List[str] = []

        # News flags (article-level signals)
        if news:
            flags.extend(news.risk_flags)

        # Litigation flags
        if litigation:
            if litigation.risk_level in ("HIGH", "CRITICAL"):
                flags.append(
                    f"⚖ Litigation [{litigation.risk_level}]: "
                    f"{len(litigation.cases)} case(s), "
                    f"₹{litigation.total_claim_amount / 1e7:.1f} Cr. exposure"
                    if litigation.total_claim_amount > 0
                    else f"⚖ Litigation [{litigation.risk_level}]: {len(litigation.cases)} case(s)"
                )
            elif litigation.pending_count > 0:
                flags.append(
                    f"⚖ {litigation.pending_count} pending legal case(s) detected."
                )
            if litigation.criminal_count > 0:
                flags.append(
                    f"🚨 {litigation.criminal_count} criminal proceeding(s) — high risk."
                )
            if litigation.insolvency_count > 0:
                flags.append(
                    f"💣 {litigation.insolvency_count} insolvency/NCLT proceeding(s) found."
                )

        # Regulatory flags
        if regulatory:
            flags.extend(regulatory.debarment_flags)
            if regulatory.disqualified_directors:
                names = ", ".join(d.name for d in regulatory.disqualified_directors)
                flags.append(f"🚨 Disqualified director(s): {names}")
            if "director_in_multiple_shell_companies" in regulatory.regulatory_flags:
                flags.append(
                    "🕸 Director(s) appear in multiple companies — "
                    f"{len(regulatory.related_companies)} related entities found."
                )
            for flag in regulatory.regulatory_flags:
                if flag not in ("director_in_multiple_shell_companies",
                                "disqualified_director"):
                    flags.append(f"⚠ Regulatory: {flag.replace('_', ' ').title()}")

        # Remove exact duplicates while preserving order
        seen: set = set()
        unique_flags: List[str] = []
        for f in flags:
            if f not in seen:
                seen.add(f)
                unique_flags.append(f)

        return unique_flags
