"""
analytics/financial_ratios.py
==============================
Financial Ratio Engine

Computes the key credit-assessment ratios from extracted financial data.

Ratios computed
---------------
Liquidity      : Current Ratio, Quick Ratio, Cash Ratio
Leverage       : Debt-to-Equity, Debt-to-Assets, Interest Coverage (ICR)
Profitability  : Net Profit Margin, ROA, ROE, EBITDA Margin
Efficiency     : Asset Turnover, Receivable Turnover, Days Sales Outstanding
Debt Service   : DSCR (Debt Service Coverage Ratio)
Working Capital: Net Working Capital, Operating Cycle

Public API
----------
    engine = RatioEngine(financials, settings)
    ratios = engine.compute()
    # ratios.all_ratios → dict of all computed values
    # ratios.scorecard  → pd.DataFrame with value, benchmark, status
    # ratios.dscr       → float
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

import pandas as pd
import numpy as np

from config.settings import settings

logger = logging.getLogger(__name__)

# ── Benchmark references (industry averages for Indian manufacturing SME) ─────
BENCHMARKS: Dict[str, Dict] = {
    "current_ratio":      {"good": 1.5,  "min": 1.0,  "label": "Current Ratio"},
    "quick_ratio":        {"good": 1.0,  "min": 0.75, "label": "Quick Ratio"},
    "dscr":               {"good": 1.5,  "min": settings.dscr_min, "label": "DSCR"},
    "debt_to_equity":     {"good": 1.5,  "max": settings.de_ratio_max, "label": "D/E Ratio"},
    "interest_coverage":  {"good": 3.0,  "min": 1.5,  "label": "Interest Coverage"},
    "net_profit_margin":  {"good": 10.0, "min": 3.0,  "label": "Net Profit Margin (%)"},
    "roa":                {"good": 8.0,  "min": 2.0,  "label": "Return on Assets (%)"},
    "roe":                {"good": 15.0, "min": 5.0,  "label": "Return on Equity (%)"},
    "ebitda_margin":      {"good": 15.0, "min": 8.0,  "label": "EBITDA Margin (%)"},
    "asset_turnover":     {"good": 1.5,  "min": 0.5,  "label": "Asset Turnover"},
    "debt_to_assets":     {"good": 0.4,  "max": 0.7,  "label": "Debt to Assets"},
}

# Status strings
STATUS_GOOD    = "✅ Good"
STATUS_FAIR    = "⚠️ Fair"
STATUS_POOR    = "❌ Poor"
STATUS_UNKNOWN = "❓ N/A"


@dataclass
class RatioResult:
    """Output of ratio computation."""
    all_ratios: Dict[str, Optional[float]] = field(default_factory=dict)
    scorecard: pd.DataFrame = field(default_factory=pd.DataFrame)
    dscr: Optional[float] = None
    has_debt_service_risk: bool = False
    leverage_risk: bool = False

    def get(self, ratio_name: str) -> Optional[float]:
        return self.all_ratios.get(ratio_name)

    # ── Named properties for the four required ratios ─────────────────────────
    @property
    def debt_to_equity(self) -> Optional[float]:
        return self.all_ratios.get("debt_to_equity")

    @property
    def current_ratio(self) -> Optional[float]:
        return self.all_ratios.get("current_ratio")

    @property
    def interest_coverage(self) -> Optional[float]:
        return self.all_ratios.get("interest_coverage")

    # ── Canonical output ──────────────────────────────────────────────────────
    def to_json(self) -> Dict:
        """
        Return a flat canonical dict for downstream scoring modules.

        Example
        -------
        {
            "dscr":             1.42,
            "debt_to_equity":   2.10,
            "current_ratio":    1.35,
            "interest_coverage": 3.80,
            "net_profit_margin": 8.5,
            "roa":              6.2,
            "roe":             12.1,
            "ebitda_margin":   14.3,
            "has_debt_service_risk": false,
            "leverage_risk":   false
        }
        """
        r = self.all_ratios
        return {
            # ── Four required ratios ──────────────────────────────────────────
            "dscr":              r.get("dscr"),
            "debt_to_equity":    r.get("debt_to_equity"),
            "current_ratio":     r.get("current_ratio"),
            "interest_coverage": r.get("interest_coverage"),
            # ── Extended ratios ───────────────────────────────────────────────
            "quick_ratio":         r.get("quick_ratio"),
            "debt_to_assets":      r.get("debt_to_assets"),
            "net_profit_margin":   r.get("net_profit_margin"),
            "roa":                 r.get("roa"),
            "roe":                 r.get("roe"),
            "ebitda_margin":       r.get("ebitda_margin"),
            "asset_turnover":      r.get("asset_turnover"),
            # ── Risk flags ────────────────────────────────────────────────────
            "has_debt_service_risk": self.has_debt_service_risk,
            "leverage_risk":         self.leverage_risk,
        }

    import json as _json
    def to_json_str(self, indent: int = 2) -> str:
        import json
        return json.dumps(self.to_json(), indent=indent, default=str)


class RatioEngine:
    """
    Compute financial ratios from a key_figures dictionary.

    Parameters
    ----------
    key_figures : dict
        Must contain keys from FinancialData.key_figures:
        total_assets, total_liabilities, equity, current_assets,
        current_liabilities, total_debt, revenue, pat, ebitda,
        interest_expense, depreciation.
    annual_debt_service : float, optional
        Total principal + interest due in the current year (for DSCR).
    inventories : float, optional
        Inventory value for quick ratio computation.
    """

    def __init__(
        self,
        key_figures: Dict[str, float],
        annual_debt_service: Optional[float] = None,
        inventories: Optional[float] = None,
    ) -> None:
        self.kf = key_figures
        self.annual_debt_service = annual_debt_service
        self.inventories = inventories

    def _get(self, key: str, default: float = 0.0) -> float:
        """Safely retrieve a value from key_figures."""
        return self.kf.get(key) or default

    # ── Public method ─────────────────────────────────────────────────────────
    def compute(self) -> RatioResult:
        """Compute all ratios and return a RatioResult."""
        result = RatioResult()
        r: Dict[str, Optional[float]] = {}

        ca  = self._get("current_assets")
        cl  = self._get("current_liabilities")
        ta  = self._get("total_assets")
        eq  = self._get("equity")
        td  = self._get("total_debt")
        rev = self._get("revenue")
        pat = self._get("pat")
        ebitda = self._get("ebitda")
        interest = self._get("interest_expense")
        depr = self._get("depreciation")
        inv = self.inventories or 0.0

        # ── Liquidity ─────────────────────────────────────────────────────────
        r["current_ratio"]  = self._safe_div(ca, cl)
        r["quick_ratio"]    = self._safe_div(ca - inv, cl)
        r["cash_ratio"]     = self._safe_div(self._get("cash"), cl)

        # ── Leverage ──────────────────────────────────────────────────────────
        r["debt_to_equity"]    = self._safe_div(td, eq)
        r["debt_to_assets"]    = self._safe_div(td, ta)
        r["interest_coverage"] = self._safe_div(ebitda, interest)

        # ── Profitability ─────────────────────────────────────────────────────
        r["net_profit_margin"] = self._safe_div(pat, rev, scale=100)
        r["roa"]               = self._safe_div(pat, ta, scale=100)
        r["roe"]               = self._safe_div(pat, eq, scale=100)
        r["ebitda_margin"]     = self._safe_div(ebitda, rev, scale=100)

        # ── Efficiency ────────────────────────────────────────────────────────
        r["asset_turnover"]    = self._safe_div(rev, ta)
        recv = self._get("trade_receivables", 0)
        r["receivable_turnover"] = self._safe_div(rev, recv) if recv else None
        r["days_sales_outstanding"] = (
            self._safe_div(recv, rev) * 365 if recv and rev else None
        )

        # ── DSCR ──────────────────────────────────────────────────────────────
        nopat = pat + interest + depr     # Approximation of cash available for debt service
        if self.annual_debt_service and self.annual_debt_service > 0:
            r["dscr"] = self._safe_div(nopat, self.annual_debt_service)
        else:
            # Estimate: interest + 10% principal repayment of debt
            est_service = interest + td * 0.10
            r["dscr"] = self._safe_div(nopat, est_service) if est_service else None

        result.dscr = r.get("dscr")
        result.all_ratios = r

        # ── Risk flags ────────────────────────────────────────────────────────
        if result.dscr is not None and result.dscr < settings.dscr_min:
            result.has_debt_service_risk = True
        de = r.get("debt_to_equity")
        if de is not None and de > settings.de_ratio_max:
            result.leverage_risk = True

        # ── Scorecard ─────────────────────────────────────────────────────────
        result.scorecard = self._build_scorecard(r)

        logger.info(
            "Ratios computed: DSCR=%.2f D/E=%.2f ICR=%.2f NIM=%.1f%%",
            result.dscr or 0, r.get("debt_to_equity") or 0,
            r.get("interest_coverage") or 0, r.get("net_profit_margin") or 0,
        )
        return result

    # ── Scorecard builder ─────────────────────────────────────────────────────
    @staticmethod
    def _build_scorecard(ratios: Dict) -> pd.DataFrame:
        rows = []
        for key, bench in BENCHMARKS.items():
            val = ratios.get(key)
            label = bench["label"]
            if val is None:
                rows.append({"Metric": label, "Value": "N/A", "Benchmark": "—", "Status": STATUS_UNKNOWN})
                continue

            # Determine status
            if "max" in bench:
                # Lower is better (e.g. D/E)
                good_thresh = bench["good"]
                max_thresh  = bench["max"]
                if val <= good_thresh:
                    status = STATUS_GOOD
                elif val <= max_thresh:
                    status = STATUS_FAIR
                else:
                    status = STATUS_POOR
                benchmark_str = f"≤ {max_thresh}"
            else:
                # Higher is better
                good_thresh = bench["good"]
                min_thresh  = bench["min"]
                if val >= good_thresh:
                    status = STATUS_GOOD
                elif val >= min_thresh:
                    status = STATUS_FAIR
                else:
                    status = STATUS_POOR
                benchmark_str = f"≥ {min_thresh}"

            rows.append({
                "Metric": label,
                "Value": f"{val:.2f}",
                "Benchmark": benchmark_str,
                "Status": status,
            })
        return pd.DataFrame(rows)

    # ── Utility ───────────────────────────────────────────────────────────────
    @staticmethod
    def _safe_div(
        numerator: float,
        denominator: float,
        scale: float = 1.0,
    ) -> Optional[float]:
        if denominator == 0:
            return None
        return round(numerator / denominator * scale, 4)
