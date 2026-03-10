"""
scoring/loan_recommender.py
============================
Loan Recommendation Engine

Produces a specific, explainable loan recommendation:
  - Recommended Limit (₹)
  - Risk-Based Interest Rate (%)
  - Loan Tenor recommendation
  - Key conditions precedent
  - Rejection / Downgrade rationale (if applicable)

Decision Logic (transparent, rule-based + ML-blended)
------------------------------------------------------
1. DSCR-Adjusted Capacity
   max_limit = (EBITDA - existing_debt_service) / annual_installment_factor
   capped at requested amount

2. Collateral Cover Constraint
   secured_limit = collateral_value / security_margin  (typically 1.25x–1.5x)

3. Recommended Limit = min(capacity_limit, secured_limit, requested_amount)

4. Risk Premium Pricing (Base Rate + Spread)
   spread = f(default_probability, five_cs_score, fraud_score)
   rate   = base_rate + spread

5. Tenor: standard 5yr, reduced if risk_category is High/Very High

Public API
----------
    rec = LoanRecommender()
    result = rec.recommend(
        requested_amount  = 50_000_000,
        ratio_result      = ratio_result_obj,
        five_cs_result    = five_cs_result_obj,
        ml_result         = {"default_probability": 0.12, "risk_category": "Medium"},
        fraud_result      = fraud_report_obj,
        collateral_value  = 80_000_000,
    )
    result.recommended_limit   -> float
    result.interest_rate_pct   -> float
    result.tenor_months        -> int
    result.decision            -> "APPROVE" | "APPROVE_WITH_CONDITIONS" | "REJECT"
    result.rationale           -> str
    result.to_json()           -> dict
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

# Base lending rate (benchmark — e.g. RBI Repo-linked)
_BASE_RATE_PCT: float = 9.5

# Spread bands by risk tier (bps added to base rate)
_SPREAD_MATRIX: Dict[str, float] = {
    "Low":       0.50,   # 9.5 + 0.50 = 10.0%
    "Medium":    1.50,   # 9.5 + 1.50 = 11.0%
    "High":      3.00,   # 9.5 + 3.00 = 12.5%
    "Very High": 5.00,   # 9.5 + 5.00 = 14.5% or REJECT
}

# Tenure in months by risk tier
_TENOR_MATRIX: Dict[str, int] = {
    "Low":       84,  # 7 years
    "Medium":    60,  # 5 years
    "High":      36,  # 3 years
    "Very High": 24,  # 2 years (if not rejected)
}

# Security / collateral margin (lender retains buffer)
_SECURITY_MARGIN: float = 1.33  # 33% haircut → 75% advance rate

# DSCR threshold below which limit is scaled back
_DSCR_COMFORTABLE: float = 1.50
_DSCR_MINIMUM:     float = 1.10

# Five Cs threshold below which automatic conditions are added
_FIVE_CS_CONDITIONAL: float = 65.0
_FIVE_CS_REJECT:      float = 45.0

# Fraud score threshold
_FRAUD_REJECT_THRESHOLD: float = 0.65


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class LoanRecommendation:
    """Structured loan recommendation with full rationale."""

    # Core recommendation
    recommended_limit:    float = 0.0    # ₹ absolute
    interest_rate_pct:    float = 0.0    # e.g. 11.25
    tenor_months:         int   = 60
    decision:             str   = "APPROVE"   # APPROVE | APPROVE_WITH_CONDITIONS | REJECT

    # Inputs reflected
    requested_amount:     float = 0.0
    risk_category:        str   = "Medium"
    default_probability:  float = 0.0

    # Component limits (for transparency)
    capacity_limit:       float = 0.0
    collateral_limit:     float = 0.0

    # Rationale
    rationale:            str   = ""
    conditions:           List[str] = field(default_factory=list)
    rejection_reasons:    List[str] = field(default_factory=list)

    # Pricing breakdown
    base_rate_pct:        float = _BASE_RATE_PCT
    spread_pct:           float = 0.0

    def to_json(self) -> Dict[str, Any]:
        return {
            "decision":             self.decision,
            "recommended_limit":    self.recommended_limit,
            "recommended_limit_cr": round(self.recommended_limit / 1e7, 2),
            "interest_rate_pct":    self.interest_rate_pct,
            "tenor_months":         self.tenor_months,
            "tenor_years":          round(self.tenor_months / 12, 1),
            "requested_amount":     self.requested_amount,
            "risk_category":        self.risk_category,
            "default_probability":  self.default_probability,
            "capacity_limit":       self.capacity_limit,
            "collateral_limit":     self.collateral_limit,
            "rationale":            self.rationale,
            "conditions":           self.conditions,
            "rejection_reasons":    self.rejection_reasons,
            "pricing": {
                "base_rate_pct":    self.base_rate_pct,
                "spread_pct":       self.spread_pct,
                "all_in_rate_pct":  self.interest_rate_pct,
            },
        }

    def fmt_limit(self) -> str:
        """Human-readable limit string (e.g. '₹ 3.50 Cr')."""
        if self.recommended_limit >= 1e7:
            return f"₹ {self.recommended_limit/1e7:.2f} Cr"
        elif self.recommended_limit >= 1e5:
            return f"₹ {self.recommended_limit/1e5:.2f} L"
        return f"₹ {self.recommended_limit:,.0f}"


# ── Recommender class ─────────────────────────────────────────────────────────

class LoanRecommender:
    """
    Computes a transparent, rule-based loan recommendation.

    All inputs are optional — the engine degrades gracefully.
    """

    def recommend(
        self,
        requested_amount:   float        = 0.0,
        ratio_result:       Any          = None,   # analytics.financial_ratios.RatioResult
        five_cs_result:     Any          = None,   # scoring.five_cs_model.FiveCsResult
        ml_result:          Optional[Dict[str, Any]] = None,
        fraud_result:       Any          = None,   # analytics.fraud_graph.FraudGraphReport
        collateral_value:   float        = 0.0,
        annual_revenue:     float        = 0.0,
        qualitative_result: Any          = None,   # scoring.qualitative_adjuster.QualitativeResult
    ) -> LoanRecommendation:
        """
        Compute loan recommendation.

        Parameters
        ----------
        requested_amount  : Loan amount requested by borrower (₹)
        ratio_result      : RatioResult object or None
        five_cs_result    : FiveCsResult object or None
        ml_result         : dict with default_probability, risk_category
        fraud_result      : FraudGraphReport or None
        collateral_value  : Net realisable value of collateral (₹)
        annual_revenue    : Annual revenue for limit cross-check
        qualitative_result: QualitativeResult or None
        """
        rec = LoanRecommendation(requested_amount=requested_amount)

        # ── Extract key inputs ────────────────────────────────────────────────
        dscr              = self._get(ratio_result, "dscr",                 1.20)
        ebitda_margin     = self._get(ratio_result, "ebitda_margin",        10.0)
        debt_to_equity    = self._get(ratio_result, "debt_to_equity",       2.0)
        five_cs_score     = self._get(five_cs_result, "composite_score",    60.0)
        default_prob      = (ml_result or {}).get("default_probability",    0.20)
        risk_category     = (ml_result or {}).get("risk_category",          "Medium")
        fraud_score       = self._get(fraud_result, "fraud_score",          0.0)

        rec.risk_category       = risk_category
        rec.default_probability = default_prob

        # ── Hard REJECT checks ────────────────────────────────────────────────
        rejection_reasons: List[str] = []

        if fraud_score >= _FRAUD_REJECT_THRESHOLD:
            rejection_reasons.append(
                f"Fraud score of {fraud_score:.0%} exceeds threshold "
                f"({_FRAUD_REJECT_THRESHOLD:.0%}) — circular trading suspected"
            )
        if five_cs_score < _FIVE_CS_REJECT:
            rejection_reasons.append(
                f"Five Cs composite score ({five_cs_score:.0f}/100) is below "
                f"minimum threshold ({_FIVE_CS_REJECT:.0f})"
            )
        if dscr < _DSCR_MINIMUM:
            rejection_reasons.append(
                f"DSCR of {dscr:.2f}x is below minimum acceptable level "
                f"({_DSCR_MINIMUM:.2f}x) — insufficient debt service capacity"
            )
        if default_prob > 0.60:
            rejection_reasons.append(
                f"ML default probability ({default_prob:.0%}) exceeds 60% rejection threshold"
            )
        if risk_category == "Very High" and five_cs_score < 55:
            rejection_reasons.append(
                "Very High risk category combined with weak Five Cs profile"
            )

        if rejection_reasons:
            rec.decision = "REJECT"
            rec.recommended_limit = 0.0
            rec.interest_rate_pct = 0.0
            rec.rejection_reasons = rejection_reasons
            rec.rationale = self._build_rejection_rationale(rejection_reasons)
            return rec

        # ── Capacity-based limit ──────────────────────────────────────────────
        # Simplified: max loan = EBITDA × leverage_ceiling / cost_of_funds
        # Using: limit = annual_revenue × ebitda_margin/100 × 4 × dscr_scalar
        ebitda_absolute  = annual_revenue * (ebitda_margin / 100.0) if annual_revenue else 0.0
        dscr_scalar      = min(1.0, (dscr - 1.0) / (_DSCR_COMFORTABLE - 1.0)) if dscr > 1.0 else 0.0
        capacity_limit   = ebitda_absolute * 4.0 * dscr_scalar if ebitda_absolute > 0 else requested_amount * 0.8
        rec.capacity_limit = capacity_limit

        # ── Collateral-based limit ────────────────────────────────────────────
        collateral_limit = collateral_value / _SECURITY_MARGIN if collateral_value > 0 else requested_amount * 0.9
        rec.collateral_limit = collateral_limit

        # ── Final recommended limit ───────────────────────────────────────────
        limit = min(requested_amount, capacity_limit, collateral_limit)

        # Apply qualitative adjustments to limit
        if qualitative_result and hasattr(qualitative_result, "score_deltas"):
            qual_net = sum(qualitative_result.score_deltas.values())
            # ±1% of limit per qualitative point
            qual_adjustment = limit * (qual_net / 100.0) * 0.5
            limit = max(0.0, limit + qual_adjustment)
            if abs(qual_adjustment) > 0:
                logger.info("Qualitative limit adjustment: %+.0f", qual_adjustment)

        # Round to nearest lakh
        rec.recommended_limit = round(limit / 100_000) * 100_000

        # ── Interest rate pricing ─────────────────────────────────────────────
        spread = _SPREAD_MATRIX.get(risk_category, 2.0)
        # Additional spread for high fraud signal
        if fraud_score > 0.30:
            spread += 0.50
            logger.debug("Extra 50bps for elevated fraud score")
        # Premium for D/E above 3.0
        if debt_to_equity > 3.0:
            spread += 0.25
        rec.spread_pct      = spread
        rec.interest_rate_pct = round(_BASE_RATE_PCT + spread, 2)

        # ── Tenor ─────────────────────────────────────────────────────────────
        rec.tenor_months = _TENOR_MATRIX.get(risk_category, 60)

        # ── Decision ──────────────────────────────────────────────────────────
        if five_cs_score < _FIVE_CS_CONDITIONAL:
            rec.decision = "APPROVE_WITH_CONDITIONS"
            rec.conditions = self._build_conditions(
                five_cs_score, dscr, debt_to_equity, fraud_score, risk_category
            )
        else:
            rec.decision = "APPROVE"

        # ── Rationale ─────────────────────────────────────────────────────────
        rec.rationale = self._build_approval_rationale(rec, dscr, five_cs_score, default_prob)
        return rec

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _get(obj: Any, attr: str, default: float) -> float:
        """Safe attribute / dict-key access with numeric fallback."""
        if obj is None:
            return default
        try:
            if isinstance(obj, dict):
                v = obj.get(attr, default)
            else:
                v = getattr(obj, attr, default)
                if callable(v):
                    return default
            return float(v) if v is not None else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _build_conditions(
        five_cs: float, dscr: float, de: float, fraud: float, risk: str
    ) -> List[str]:
        conds: List[str] = []
        conds.append("1. Personal guarantee from all promoters / directors.")
        conds.append("2. First / exclusive charge on all primary assets financed.")
        if dscr < _DSCR_COMFORTABLE:
            conds.append(
                f"3. Quarterly DSCR monitoring; breach of {_DSCR_MINIMUM:.2f}x triggers review."
            )
        if de > 3.0:
            conds.append("4. No further external borrowings without lender's prior consent.")
        if fraud > 0.20:
            conds.append("5. Submission of audited GST reconciliation statements quarterly.")
        if risk == "High":
            conds.append("6. Quarterly stock/book debt audits by lender-appointed CA.")
        conds.append(f"{'7' if len(conds) == 6 else str(len(conds)+1)}. "
                     "Life insurance assignment of key promoters for loan amount.")
        return conds

    @staticmethod
    def _build_approval_rationale(
        rec: LoanRecommendation, dscr: float, five_cs: float, pd: float
    ) -> str:
        limit_str = rec.fmt_limit()
        parts = [
            f"Loan of {limit_str} recommended at {rec.interest_rate_pct}% p.a. "
            f"for {rec.tenor_months} months ({rec.tenor_months//12} years).",
        ]
        parts.append(
            f"Five Cs composite score of {five_cs:.0f}/100 places the borrower in "
            f"the '{rec.risk_category}' risk category."
        )
        parts.append(
            f"DSCR of {dscr:.2f}x {'comfortably' if dscr >= 1.50 else ''} covers "
            f"debt service obligations."
        )
        parts.append(
            f"ML-predicted default probability: {pd:.1%}. "
            f"Pricing spread of {rec.spread_pct:.2f}% added to base rate of {rec.base_rate_pct}%."
        )
        if rec.capacity_limit < rec.requested_amount * 0.99:
            parts.append(
                f"Limit capped below requested amount due to DSCR/capacity constraints "
                f"(capacity limit: {rec.capacity_limit/1e7:.1f} Cr)."
            )
        return " ".join(parts)

    @staticmethod
    def _build_rejection_rationale(reasons: List[str]) -> str:
        return (
            "Loan application REJECTED. "
            + " | ".join(reasons)
            + ". Credit officer may reconsider upon satisfactory resolution of the above."
        )
