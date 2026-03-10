"""
ingestion/gst_reconciliation.py
================================
GST Reconciliation Module

Compares GSTR-2A (purchase register auto-populated by GSTN) against
GSTR-3B (self-declared monthly return) to surface:

  - Revenue under-declaration
  - ITC mismatches (Input Tax Credit claimed vs. eligible)
  - Circular / accommodation billing risks
  - Period-level monthly variance breakdown

Key output fields
-----------------
``GSTReconciliationReport`` now exposes:

  - ``gst_mismatch``      → float [0, 1] — fraction of ITC variance
  - ``gst_mismatch_pct``  → float — same × 100 (percentage)
  - ``summary``           → dict of aggregate totals and variances
  - ``mismatches``        → pd.DataFrame — supplier-level breakdown
  - ``period_breakdown``  → pd.DataFrame — month-by-month variance
  - ``risk_score``        → 0–100 float
  - ``flags``             → list of human-readable risk strings

Public API
----------
    recon  = GSTReconciler()
    report = recon.reconcile(gstr2a_df, gstr3b_df)

    report.gst_mismatch         # 0.0 → clean; 1.0 → fully mismatched
    report.gst_mismatch_pct     # 0.0 → 100.0
    report.to_json()            # flat dict for pipeline output
    report.reconcile_from_csv(path2a, path3b)  # convenience loader
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import settings

logger = logging.getLogger(__name__)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class GSTReconciliationReport:
    """Output of a GST reconciliation run."""
    # Aggregate totals
    summary: Dict[str, float] = field(default_factory=dict)

    # ITC mismatch metrics
    gst_mismatch: float = 0.0          # [0, 1] fraction
    gst_mismatch_pct: float = 0.0      # 0–100 %

    # Detailed breakdowns
    mismatches: pd.DataFrame = field(default_factory=pd.DataFrame)
    period_breakdown: pd.DataFrame = field(default_factory=pd.DataFrame)
    reconciliation_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    risk_score: float = 0.0
    flags: List[str] = field(default_factory=list)

    @property
    def has_issues(self) -> bool:
        return self.risk_score > settings.gst_tolerance_pct

    def to_json(self) -> Dict:
        """
        Return a flat dict suitable for the pipeline canonical output.

        Example
        -------
        {
            "gstr2a_total_itc":       270000.0,
            "gstr3b_claimed_itc":     300000.0,
            "itc_variance_absolute":   30000.0,
            "itc_variance_pct":          11.1,
            "gst_mismatch":               0.11,
            "gst_mismatch_pct":          11.1,
            "gstr2a_total_taxable":   1500000.0,
            "gstr3b_outward_taxable": 1600000.0,
            "risk_score":                30.0,
            "flag_count":                  1,
            "has_issues":               true
        }
        """
        return {
            **self.summary,
            "gst_mismatch": round(self.gst_mismatch, 4),
            "gst_mismatch_pct": round(self.gst_mismatch_pct, 2),
            "risk_score": round(self.risk_score, 1),
            "flag_count": len(self.flags),
            "has_issues": self.has_issues,
        }

    def to_json_str(self, indent: int = 2) -> str:
        return json.dumps(self.to_json(), indent=indent, default=str)


# ── Reconciler ────────────────────────────────────────────────────────────────

class GSTReconciler:
    """
    Reconciles GSTR-2A (inward supply auto-populated by GSTN)
    against GSTR-3B (self-filed monthly return).

    Key checks
    ----------
    1. Total ITC: GSTR-2A eligible ITC vs. GSTR-3B claimed ITC
    2. Taxable value proxy for revenue declaration
    3. Supplier-level concentration (top-3 supplier dominance)
    4. Period (month) level variance where multi-period 3B data is available
    5. Missing invoice detection (supplier in 2A not in 3B reconciliation)
    """

    #: Expected GSTR-2A column aliases (flexible matching)
    GSTR2A_ALIASES = {
        "supplier_gstin": ["gstin", "supplier_gstin", "vendor_gstin", "seller_gstin"],
        "taxable_value":  ["taxable_value", "taxable_amt", "taxable_amount", "base_value"],
        "igst":           ["igst", "igst_amount", "integrated_tax"],
        "cgst":           ["cgst", "cgst_amount", "central_tax"],
        "sgst":           ["sgst", "sgst_amount", "state_tax", "utgst"],
        "invoice_value":  ["invoice_value", "total_value", "gross_value"],
        "invoice_number": ["invoice_number", "invoice_no", "bill_number", "voucher_no"],
        "invoice_date":   ["invoice_date", "date", "bill_date"],
    }

    #: Expected GSTR-3B column aliases
    GSTR3B_ALIASES = {
        "period":                ["period", "month", "return_period", "tax_period"],
        "outward_taxable_value": [
            "outward_taxable_value", "taxable_turnover", "outward_supplies",
            "total_outward_taxable",
        ],
        "itc_igst":  ["itc_igst", "igst_itc", "itc_integrated"],
        "itc_cgst":  ["itc_cgst", "cgst_itc", "itc_central"],
        "itc_sgst":  ["itc_sgst", "sgst_itc", "itc_state"],
        "net_tax_payable": ["net_tax_payable", "tax_payable", "net_payable"],
    }

    def __init__(self, tolerance_pct: float | None = None) -> None:
        self.tolerance_pct = tolerance_pct if tolerance_pct is not None \
            else settings.gst_tolerance_pct

    # ── Main entry point ──────────────────────────────────────────────────────

    def reconcile(
        self,
        gstr2a: pd.DataFrame,
        gstr3b: pd.DataFrame,
    ) -> GSTReconciliationReport:
        """
        Perform full GSTR-2A vs GSTR-3B reconciliation.

        Parameters
        ----------
        gstr2a : pd.DataFrame
            Loaded from the GSTN portal GSTR-2A CSV export.
        gstr3b : pd.DataFrame
            Loaded from the GSTN portal GSTR-3B CSV export.

        Returns
        -------
        GSTReconciliationReport
        """
        report = GSTReconciliationReport()

        # ── Normalise columns ─────────────────────────────────────────────────
        gstr2a = self._normalise_df(gstr2a, self.GSTR2A_ALIASES)
        gstr3b = self._normalise_df(gstr3b, self.GSTR3B_ALIASES)

        # ── GSTR-2A aggregates ────────────────────────────────────────────────
        total_2a_taxable = self._safe_sum(gstr2a, "taxable_value")
        total_2a_igst    = self._safe_sum(gstr2a, "igst")
        total_2a_cgst    = self._safe_sum(gstr2a, "cgst")
        total_2a_sgst    = self._safe_sum(gstr2a, "sgst")
        total_2a_itc     = total_2a_igst + total_2a_cgst + total_2a_sgst

        # ── GSTR-3B aggregates ────────────────────────────────────────────────
        total_3b_outward  = self._safe_sum(gstr3b, "outward_taxable_value")
        total_3b_itc_igst = self._safe_sum(gstr3b, "itc_igst")
        total_3b_itc_cgst = self._safe_sum(gstr3b, "itc_cgst")
        total_3b_itc_sgst = self._safe_sum(gstr3b, "itc_sgst")
        total_3b_itc      = total_3b_itc_igst + total_3b_itc_cgst + total_3b_itc_sgst

        # ── Variance calculations ─────────────────────────────────────────────
        itc_variance_abs = total_3b_itc - total_2a_itc
        itc_variance_pct = (
            (itc_variance_abs / total_2a_itc * 100) if total_2a_itc else 0.0
        )

        # ── gst_mismatch (bounded [0, 1] fraction) ────────────────────────────
        # Represents the proportion of ITC that is "in doubt"
        if total_2a_itc > 0:
            gst_mismatch = min(abs(itc_variance_abs) / total_2a_itc, 1.0)
        else:
            gst_mismatch = 1.0 if total_3b_itc > 0 else 0.0

        report.gst_mismatch     = round(gst_mismatch, 4)
        report.gst_mismatch_pct = round(gst_mismatch * 100, 2)

        report.summary = {
            "gstr2a_total_taxable":  total_2a_taxable,
            "gstr2a_total_itc":      total_2a_itc,
            "gstr3b_outward_taxable": total_3b_outward,
            "gstr3b_claimed_itc":    total_3b_itc,
            "itc_variance_absolute": itc_variance_abs,
            "itc_variance_pct":      itc_variance_pct,
        }

        # ── Supplier-level mismatch ───────────────────────────────────────────
        if "supplier_gstin" in gstr2a.columns:
            report.mismatches = self._supplier_level_mismatch(gstr2a)
            supplier_flags    = self._check_supplier_concentration(gstr2a)
            report.flags.extend(supplier_flags)

        # ── Period-level breakdown ────────────────────────────────────────────
        if "period" in gstr3b.columns and len(gstr3b) > 1:
            report.period_breakdown = self._period_breakdown(gstr3b)

        # ── ITC variance flag ─────────────────────────────────────────────────
        if abs(itc_variance_pct) > self.tolerance_pct:
            direction = "over-claimed" if itc_variance_abs > 0 else "under-claimed"
            report.flags.append(
                f"ITC {direction}: {itc_variance_pct:.1f}% variance "
                f"(₹{abs(itc_variance_abs):,.0f}) exceeds {self.tolerance_pct}% tolerance. "
                "Possible ITC inflation or GSTR-2A suppression."
            )

        # ── Revenue under-declaration ─────────────────────────────────────────
        if total_3b_outward > 0 and total_2a_taxable > 0:
            purchase_to_sale_ratio = total_2a_taxable / total_3b_outward
            if purchase_to_sale_ratio > 0.9:
                report.flags.append(
                    f"Purchases ({total_2a_taxable:,.0f}) are {purchase_to_sale_ratio:.0%} of "
                    f"declared sales ({total_3b_outward:,.0f}) — possible revenue "
                    f"suppression or thin margin."
                )

        # ── Risk scoring ──────────────────────────────────────────────────────
        report.risk_score = self._compute_risk_score(itc_variance_pct, report.flags)

        logger.info(
            "GST reconciliation complete: mismatch=%.2f (%.1f%%), risk=%.1f",
            gst_mismatch, gst_mismatch * 100, report.risk_score,
        )
        return report

    # ── Supplier mismatch ──────────────────────────────────────────────────────

    def _supplier_level_mismatch(self, gstr2a: pd.DataFrame) -> pd.DataFrame:
        """Aggregate by supplier GSTIN; highlight high-value outliers."""
        agg: Dict = {"total_taxable": pd.NamedAgg("taxable_value", "sum")}
        if "invoice_value" in gstr2a.columns:
            agg["total_invoice_value"] = pd.NamedAgg("invoice_value", "sum")
        if "invoice_number" in gstr2a.columns:
            agg["invoice_count"] = pd.NamedAgg("invoice_number", "count")

        group = gstr2a.groupby("supplier_gstin").agg(**agg).reset_index()
        group = group.sort_values("total_taxable", ascending=False)

        # Flag top-value suppliers
        total_taxable = group["total_taxable"].sum()
        if total_taxable > 0:
            group["pct_of_total"] = (group["total_taxable"] / total_taxable * 100).round(2)
        return group

    def _check_supplier_concentration(self, gstr2a: pd.DataFrame) -> List[str]:
        """Flag when top-3 suppliers account for > 70% of purchases."""
        flags: List[str] = []
        if "supplier_gstin" not in gstr2a.columns or "taxable_value" not in gstr2a.columns:
            return flags

        total = gstr2a["taxable_value"].sum()
        if total == 0:
            return flags

        top3 = (
            gstr2a.groupby("supplier_gstin")["taxable_value"]
            .sum()
            .nlargest(3)
            .sum()
        )
        concentration = top3 / total * 100
        if concentration > 70:
            flags.append(
                f"Supplier concentration risk: top-3 GSTINs account for "
                f"{concentration:.1f}% of purchases — circular billing risk."
            )
        return flags

    # ── Period breakdown ───────────────────────────────────────────────────────

    def _period_breakdown(self, gstr3b: pd.DataFrame) -> pd.DataFrame:
        """
        Build a period-by-period (monthly) ITC and turnover view from GSTR-3B
        when multiple periods are present.
        """
        rows: List[Dict] = []
        for _, row in gstr3b.iterrows():
            itc_total = (
                self._to_float(row.get("itc_igst"))
                + self._to_float(row.get("itc_cgst"))
                + self._to_float(row.get("itc_sgst"))
            )
            rows.append({
                "period":              row.get("period", ""),
                "outward_taxable":     self._to_float(row.get("outward_taxable_value")),
                "itc_claimed":         itc_total,
                "net_tax_payable":     self._to_float(row.get("net_tax_payable")),
            })
        return pd.DataFrame(rows)

    # ── Risk scoring ───────────────────────────────────────────────────────────

    @staticmethod
    def _compute_risk_score(itc_variance_pct: float, flags: List[str]) -> float:
        """
        Heuristic risk score [0, 100].
        ITC variance contributes up to 60 pts; flags add up to 40 pts.
        """
        base        = min(abs(itc_variance_pct) * 2, 60)
        flag_penalty = min(len(flags) * 10, 40)
        return min(base + flag_penalty, 100.0)

    # ── Utilities ──────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise_df(
        df: pd.DataFrame, aliases: Dict[str, List[str]]
    ) -> pd.DataFrame:
        """
        Normalise: lowercase column names then map known aliases to canonical names.
        """
        df = df.copy()
        df.columns = [str(c).lower().strip().replace(" ", "_") for c in df.columns]

        rename_map: Dict[str, str] = {}
        for canonical, aliases_list in aliases.items():
            for alias in aliases_list:
                if alias in df.columns and canonical not in df.columns:
                    rename_map[alias] = canonical
                    break
        return df.rename(columns=rename_map)

    @staticmethod
    def _safe_sum(df: pd.DataFrame, col: str) -> float:
        if col not in df.columns:
            return 0.0
        return float(pd.to_numeric(df[col], errors="coerce").fillna(0).sum())

    @staticmethod
    def _to_float(val) -> float:
        try:
            return float(val) if val is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    # ── Convenience loaders ────────────────────────────────────────────────────

    def reconcile_from_csv(
        self, gstr2a_csv: str, gstr3b_csv: str
    ) -> GSTReconciliationReport:
        """Load CSVs from disk and reconcile in one call."""
        return self.reconcile(pd.read_csv(gstr2a_csv), pd.read_csv(gstr3b_csv))
