"""
scoring/five_cs_model.py
=========================
Five Cs Credit Scoring Model

Implements a structured rule-based scoring framework modelled on the
classical "Five Cs of Credit":

  1. Character   – Management quality, track record, litigation, news
  2. Capacity    – Cash-flow sufficiency (DSCR, revenue trend)
  3. Capital     – Net worth, equity, D/E ratio
  4. Collateral  – Security cover, nature of collateral
  5. Conditions  – Industry outlook, macro environment, loan purpose

Each C is scored 0–100. A weighted composite produces the final score.
Credit decision bands are derived from the composite.

Public API
----------
    model = FiveCsModel()
    result = model.score(inputs)
    # result.composite_score → float 0-100
    # result.grade           → "AAA" … "D"
    # result.decision        → "APPROVE" | "CONDITIONAL" | "REJECT"
    # result.breakdown       → dict of C-component scores
    # result.explanation     → list of human-readable reason strings
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config.settings import settings

logger = logging.getLogger(__name__)


# ── Component weights ─────────────────────────────────────────────────────────
WEIGHTS: Dict[str, float] = {
    "character":  0.25,   # spec: 0.25
    "capacity":   0.25,   # spec: 0.25
    "capital":    0.20,   # spec: 0.20
    "collateral": 0.15,   # spec: 0.15
    "conditions": 0.15,   # spec: 0.15
}

# ── Score → Grade mapping ─────────────────────────────────────────────────────
GRADE_BANDS = [
    (90, "AAA"),
    (80, "AA"),
    (70, "A"),
    (60, "BBB"),
    (50, "BB"),
    (40, "B"),
    (30, "CCC"),
    (20, "CC"),
    (0,  "D"),
]


# ── Input and output data classes ─────────────────────────────────────────────

@dataclass
class FiveCsInputs:
    """Inputs required by the Five Cs model."""
    # Character
    years_in_business: int = 0
    litigation_risk_level: str = "LOW"       # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    news_sentiment_score: float = 0.0        # -1 to +1
    promoter_experience_years: int = 0
    regulatory_compliance_score: float = 100.0

    # Capacity
    dscr: Optional[float] = None
    revenue_cagr_pct: float = 0.0            # 3-year revenue CAGR
    ebitda_margin_pct: float = 0.0
    net_profit_margin_pct: float = 0.0
    bank_risk_score: float = 0.0             # From BankAnalyzer

    # Capital
    debt_to_equity: Optional[float] = None
    net_worth: float = 0.0
    promoter_stake_pct: float = 0.0          # % equity held by promoters

    # Collateral
    collateral_cover_ratio: float = 0.0      # Collateral value / Loan amount
    collateral_type: str = "none"            # "land" | "plant" | "stocks" | "guarantee" | "none"
    collateral_liquid: bool = False

    # Conditions
    industry_outlook: str = "neutral"        # "positive" | "neutral" | "negative"
    loan_purpose_risk: str = "low"           # "low" | "medium" | "high"
    macro_risk: str = "low"                  # "low" | "medium" | "high"


# Risk category bands for to_json()
RISK_CATEGORIES = [
    (80, "Low"),
    (60, "Medium"),
    (40, "High"),
    (0,  "Very High"),
]


@dataclass
class FiveCsResult:
    """Output of the Five Cs model."""
    composite_score: float = 0.0
    grade: str = "D"
    decision: str = "REJECT"
    breakdown: Dict[str, float] = field(default_factory=dict)
    explanation: List[str] = field(default_factory=list)

    @property
    def is_approved(self) -> bool:
        return self.decision == "APPROVE"

    @property
    def credit_score(self) -> int:
        """Integer credit score 0-100 (rounds composite to nearest integer)."""
        return int(round(self.composite_score))

    @property
    def risk_category(self) -> str:
        """Convert composite score to a risk category label."""
        for threshold, label in RISK_CATEGORIES:
            if self.composite_score >= threshold:
                return label
        return "Very High"

    def to_json(self) -> Dict:
        """
        Return canonical flat dict for pipeline / orchestrator integration.

        Core output (matches spec)
        --------------------------
        {
            "credit_score":   67,
            "risk_category": "Medium",
            "grade":         "BBB",
            "decision":      "CONDITIONAL",
            "character":     72.0,
            "capacity":      61.0,
            "capital":       68.0,
            "collateral":    55.0,
            "conditions":    70.0
        }
        """
        import json as _j
        return {
            "credit_score":   self.credit_score,
            "risk_category":  self.risk_category,
            "grade":          self.grade,
            "decision":       self.decision,
            "composite_score": round(self.composite_score, 2),
            # Individual C scores
            "character":   round(self.breakdown.get("character",  0), 1),
            "capacity":    round(self.breakdown.get("capacity",   0), 1),
            "capital":     round(self.breakdown.get("capital",    0), 1),
            "collateral":  round(self.breakdown.get("collateral", 0), 1),
            "conditions":  round(self.breakdown.get("conditions", 0), 1),
        }

    def to_json_str(self, indent: int = 2) -> str:
        import json
        return json.dumps(self.to_json(), indent=indent)


# ── Model ─────────────────────────────────────────────────────────────────────

class FiveCsModel:
    """
    Scores a credit application across the Five Cs framework.

    Decision thresholds
    -------------------
    APPROVE      → composite ≥ 65
    CONDITIONAL  → 50 ≤ composite < 65
    REJECT       → composite < 50
    """

    def score(self, inputs: FiveCsInputs) -> FiveCsResult:
        """Compute the Five Cs credit score."""
        result = FiveCsResult()

        breakdown = {
            "character":  self._score_character(inputs),
            "capacity":   self._score_capacity(inputs),
            "capital":    self._score_capital(inputs),
            "collateral": self._score_collateral(inputs),
            "conditions": self._score_conditions(inputs),
        }
        result.breakdown = breakdown

        # Weighted composite
        composite = sum(WEIGHTS[c] * score for c, score in breakdown.items())
        result.composite_score = round(composite, 2)

        # Grade & decision
        result.grade    = self._to_grade(composite)
        result.decision = self._to_decision(composite)

        # Explanation
        result.explanation = self._explain(inputs, breakdown, result)

        logger.info(
            "Five Cs: composite=%.1f grade=%s decision=%s",
            composite, result.grade, result.decision,
        )
        return result

    # ── Individual C scorers ──────────────────────────────────────────────────

    def _score_character(self, inp: FiveCsInputs) -> float:
        s = 50.0

        # Years in business
        s += min(inp.years_in_business * 3, 20)

        # Litigation
        lit_map = {"LOW": 15, "MEDIUM": 0, "HIGH": -15, "CRITICAL": -30}
        s += lit_map.get(inp.litigation_risk_level, 0)

        # News sentiment (-1 to +1 → −15 to +15 pts)
        s += inp.news_sentiment_score * 15

        # Regulatory
        s += (inp.regulatory_compliance_score - 50) * 0.3

        return float(max(0, min(s, 100)))

    def _score_capacity(self, inp: FiveCsInputs) -> float:
        s = 50.0

        # DSCR
        dscr = inp.dscr or 0
        if dscr >= 1.5:
            s += 25
        elif dscr >= settings.dscr_min:
            s += 15
        elif dscr >= 1.0:
            s += 0
        else:
            s -= 25

        # Revenue CAGR
        s += min(inp.revenue_cagr_pct * 1.5, 15)

        # EBITDA margin
        if inp.ebitda_margin_pct >= 15:
            s += 10
        elif inp.ebitda_margin_pct >= 8:
            s += 5
        else:
            s -= 5

        # Bank risk (high bank risk = lower capacity score)
        s -= inp.bank_risk_score * 0.15

        return float(max(0, min(s, 100)))

    def _score_capital(self, inp: FiveCsInputs) -> float:
        s = 50.0

        # Debt-to-Equity
        de = inp.debt_to_equity or 0
        if de <= 1.0:
            s += 25
        elif de <= settings.de_ratio_max:
            s += 10
        elif de <= 5.0:
            s -= 10
        else:
            s -= 25

        # Net worth (positive is good)
        if inp.net_worth > 0:
            s += 10
        else:
            s -= 20

        # Promoter skin-in-the-game
        s += min(inp.promoter_stake_pct * 0.3, 15)

        return float(max(0, min(s, 100)))

    def _score_collateral(self, inp: FiveCsInputs) -> float:
        s = 30.0   # Starts lower; collateral is bonus not base

        # Cover ratio
        cover = inp.collateral_cover_ratio
        if cover >= 2.0:
            s += 40
        elif cover >= 1.5:
            s += 30
        elif cover >= 1.0:
            s += 15
        elif cover >= 0.5:
            s += 5

        # Type quality
        type_scores = {
            "land": 25, "plant": 20, "stocks": 10,
            "guarantee": 5, "none": 0,
        }
        s += type_scores.get(inp.collateral_type, 0)

        # Liquidity bonus
        if inp.collateral_liquid:
            s += 5

        return float(max(0, min(s, 100)))

    def _score_conditions(self, inp: FiveCsInputs) -> float:
        s = 60.0

        outlook_map = {"positive": 20, "neutral": 0, "negative": -20}
        s += outlook_map.get(inp.industry_outlook, 0)

        purpose_map = {"low": 10, "medium": 0, "high": -15}
        s += purpose_map.get(inp.loan_purpose_risk, 0)

        macro_map = {"low": 10, "medium": 0, "high": -10}
        s += macro_map.get(inp.macro_risk, 0)

        return float(max(0, min(s, 100)))

    # ── Grade and decision ────────────────────────────────────────────────────

    @staticmethod
    def _to_grade(score: float) -> str:
        for threshold, grade in GRADE_BANDS:
            if score >= threshold:
                return grade
        return "D"

    @staticmethod
    def _to_decision(score: float) -> str:
        if score >= settings.score_good:
            return "APPROVE"
        if score >= settings.score_fair:
            return "CONDITIONAL"
        return "REJECT"

    # ── Explanation builder ───────────────────────────────────────────────────

    @staticmethod
    def _explain(
        inp: FiveCsInputs,
        breakdown: Dict[str, float],
        result: FiveCsResult,
    ) -> List[str]:
        lines: List[str] = [
            f"Overall Score: {result.composite_score:.1f}/100 | Grade: {result.grade} | Decision: {result.decision}",
            "",
            "── Five Cs Breakdown ─────────────────────────",
        ]
        for c, score in breakdown.items():
            bar = "█" * int(score / 10) + "░" * (10 - int(score / 10))
            lines.append(f"  {c.capitalize():12s}: {bar} {score:.0f}/100")

        lines.append("")
        lines.append("── Key Drivers ───────────────────────────────")

        if inp.dscr is not None and inp.dscr < settings.dscr_min:
            lines.append(f"⚠ DSCR of {inp.dscr:.2f} is below minimum threshold of {settings.dscr_min}.")
        if inp.debt_to_equity is not None and inp.debt_to_equity > settings.de_ratio_max:
            lines.append(f"⚠ D/E Ratio of {inp.debt_to_equity:.2f} exceeds cap of {settings.de_ratio_max}.")
        if inp.litigation_risk_level in ("HIGH", "CRITICAL"):
            lines.append(f"⚠ Litigation risk is {inp.litigation_risk_level}.")
        if inp.collateral_cover_ratio < 1.0:
            lines.append(f"⚠ Collateral cover ratio {inp.collateral_cover_ratio:.2f}x is below 1x.")
        if inp.news_sentiment_score < -0.5:
            lines.append("⚠ Very negative news sentiment around the company.")

        return lines
