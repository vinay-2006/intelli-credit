"""
ingestion/bank_analyzer.py
===========================
Bank Statement Analyzer

Processes parsed bank statement data (CSV or DataFrame from pdf_parser) and
performs:

  1. Average Bank Balance (ABB) calculation (mean closing balance)
  2. Credit turnover analysis (total credits, monthly breakdown)
  3. Bank ↔ GST turnover cross-validation
  4. EMI / loan repayment detection
  5. Bounce / return cheque frequency analysis
  6. Cash-heavy transaction flagging (circular cash concern)
  7. Revenue inflation risk detection (bank > GST by large margin)

Key output flags
----------------
``BankAnalysisReport`` now exposes:

  - ``bank_gst_discrepancy``   → bool — True when |bank vs GST variance| > threshold
  - ``revenue_inflation_risk`` → bool — True when bank credits significantly
                                  EXCEED GST-declared outward supply
                                  (unexplained income / round-tripping)
  - ``to_json()``              → flat canonical dict matching pipeline spec

Public API
----------
    analyzer = BankAnalyzer()
    report   = analyzer.analyze(bank_df, gst_annual_turnover=120_000_000)

    report.abb                    # Average Bank Balance
    report.credit_turnover        # Sum of all credits
    report.bank_gst_discrepancy   # bool
    report.revenue_inflation_risk # bool
    report.to_json()              # canonical flat dict
    report.flags                  # list of risk strings
    report.risk_score             # 0–100 float
"""

from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class BankAnalysisReport:
    """Structured output from bank statement analysis."""
    # Core metrics
    abb: float = 0.0                           # Average Bank Balance
    peak_balance: float = 0.0
    trough_balance: float = 0.0
    credit_turnover: float = 0.0               # Sum of all credit transactions
    debit_turnover: float = 0.0

    # Risk indicators
    bounce_count: int = 0
    cash_withdrawal_pct: float = 0.0           # % of debits that are cash withdrawals
    emi_detected: bool = False

    # GST cross-validation
    gst_annual_turnover: Optional[float] = None
    gst_vs_bank_pct: Optional[float] = None    # signed % variance (+ = bank > GST)

    # New pipeline flags
    bank_gst_discrepancy: bool = False         # True if |variance| > threshold
    revenue_inflation_risk: bool = False       # True if bank >> GST (unexplained credits)

    # Summaries
    monthly_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    flags: List[str] = field(default_factory=list)
    risk_score: float = 0.0

    @property
    def is_clean(self) -> bool:
        return self.risk_score < 30 and not self.flags

    # ── Canonical JSON output ─────────────────────────────────────────────────

    def to_json(self) -> Dict:
        """
        Return the canonical flat dict for pipeline integration.

        Example
        -------
        {
            "bank_credits":             150000000,
            "bank_debits":              130000000,
            "abb":                        5000000,
            "gst_turnover":             120000000,
            "gst_vs_bank_pct":               25.0,
            "bank_gst_discrepancy":          true,
            "revenue_inflation_risk":       false,
            "bounce_count":                     2,
            "emi_detected":                  true,
            "cash_withdrawal_pct":            3.5,
            "risk_score":                    22.0
        }
        """
        return {
            "bank_credits":             round(self.credit_turnover, 2),
            "bank_debits":              round(self.debit_turnover, 2),
            "abb":                      round(self.abb, 2),
            "peak_balance":             round(self.peak_balance, 2),
            "trough_balance":           round(self.trough_balance, 2),
            "gst_turnover":             self.gst_annual_turnover,
            "gst_vs_bank_pct":          round(self.gst_vs_bank_pct, 2)
                                        if self.gst_vs_bank_pct is not None else None,
            "bank_gst_discrepancy":     self.bank_gst_discrepancy,
            "revenue_inflation_risk":   self.revenue_inflation_risk,
            "bounce_count":             self.bounce_count,
            "emi_detected":             self.emi_detected,
            "cash_withdrawal_pct":      round(self.cash_withdrawal_pct, 2),
            "risk_score":               round(self.risk_score, 1),
            "flag_count":               len(self.flags),
        }

    def to_json_str(self, indent: int = 2) -> str:
        return json.dumps(self.to_json(), indent=indent, default=str)


# ── Analyzer ──────────────────────────────────────────────────────────────────

class BankAnalyzer:
    """
    Analyzes a bank statement DataFrame for financial health and fraud indicators.

    Expected DataFrame Schema
    -------------------------
    Column names are flexible — detected by partial-match keywords:

    | date | description | debit | credit | balance |

    Parameters
    ----------
    cash_threshold_pct : float
        If cash withdrawals exceed this % of total debits, flag it (default 20%).
    gst_variance_threshold_pct : float
        Absolute % difference between bank credits and GST turnover that
        triggers ``bank_gst_discrepancy`` (default 20%).
    inflation_excess_pct : float
        If bank credits exceed GST by more than this %, set
        ``revenue_inflation_risk = True`` (default 40%).
    bounce_keywords : list[str]
        Description keywords that identify bounced/returned instruments.
    emi_keywords : list[str]
        Description keywords that identify loan EMI repayments.
    """

    def __init__(
        self,
        cash_threshold_pct: float = 20.0,
        gst_variance_threshold_pct: float = 20.0,
        inflation_excess_pct: float = 40.0,
        bounce_keywords: Optional[List[str]] = None,
        emi_keywords: Optional[List[str]] = None,
    ) -> None:
        self.cash_threshold_pct      = cash_threshold_pct
        self.gst_variance_threshold  = gst_variance_threshold_pct
        self.inflation_excess_pct    = inflation_excess_pct
        self.bounce_keywords = bounce_keywords or [
            "bounced", "returned", "dishonoured", "dishonourd",
            "chq rtn", "chq return", "ecs rtn", "nach rtn",
            "si return", "inward return",
        ]
        self.emi_keywords = emi_keywords or [
            "emi", "loan repayment", "loan emi", "instalment",
            "installment", "ecs debit", "nach debit", "auto debit",
        ]

    # ── Main entry point ──────────────────────────────────────────────────────

    def analyze(
        self,
        bank_df: pd.DataFrame,
        gst_annual_turnover: Optional[float] = None,
    ) -> BankAnalysisReport:
        """
        Analyze a bank statement DataFrame.

        Parameters
        ----------
        bank_df : pd.DataFrame
            Raw bank statement data (columns are auto-detected).
        gst_annual_turnover : float, optional
            Annual GST-declared outward supply for cross-validation.

        Returns
        -------
        BankAnalysisReport
        """
        report = BankAnalysisReport(gst_annual_turnover=gst_annual_turnover)

        df = self._standardise_columns(bank_df)
        if df.empty:
            logger.warning("BankAnalyzer received an empty DataFrame.")
            return report

        df = self._coerce_types(df)

        # ── Core balance/turnover metrics ────────────────────────────────────
        if "balance" in df.columns:
            balance_series = df["balance"].dropna()
            report.abb           = float(balance_series.mean()) if not balance_series.empty else 0.0
            report.peak_balance  = float(balance_series.max())  if not balance_series.empty else 0.0
            report.trough_balance = float(balance_series.min()) if not balance_series.empty else 0.0

        report.credit_turnover = float(df["credit"].sum())
        report.debit_turnover  = float(df["debit"].sum())

        # ── Behavioural checks ────────────────────────────────────────────────
        report.bounce_count        = self._count_bounces(df)
        report.emi_detected        = self._detect_emis(df)
        report.cash_withdrawal_pct = self._cash_withdrawal_pct(df)

        # ── Monthly summary ───────────────────────────────────────────────────
        if "date" in df.columns:
            report.monthly_summary = self._monthly_summary(df)

        # ── GST cross-validation ──────────────────────────────────────────────
        if gst_annual_turnover is not None and gst_annual_turnover > 0:
            variance_pct = (
                (report.credit_turnover - gst_annual_turnover)
                / gst_annual_turnover * 100
            )
            report.gst_vs_bank_pct = variance_pct

            # Discrepancy: either direction exceeds threshold
            report.bank_gst_discrepancy = abs(variance_pct) > self.gst_variance_threshold

            # Revenue inflation risk: bank credits EXCEED GST by a LOT
            # (could mean undisclosed income, circular deposits, or fictitious revenue via banks)
            report.revenue_inflation_risk = variance_pct > self.inflation_excess_pct

            # Flags
            if report.bank_gst_discrepancy:
                if variance_pct > 0:
                    report.flags.append(
                        f"Bank credits (₹{report.credit_turnover:,.0f}) exceed GST-declared "
                        f"outward supply (₹{gst_annual_turnover:,.0f}) by {variance_pct:.1f}%. "
                        f"{'Revenue inflation risk – possible undisclosed income.' if report.revenue_inflation_risk else 'Investigate discrepancy.'}"
                    )
                else:
                    report.flags.append(
                        f"Bank credits (₹{report.credit_turnover:,.0f}) fall short of "
                        f"GST-declared supply (₹{gst_annual_turnover:,.0f}) by "
                        f"{abs(variance_pct):.1f}%. Possible revenue suppression in bank records."
                    )

        # ── Quality flags ─────────────────────────────────────────────────────
        if report.bounce_count > 3:
            severity = "HIGH" if report.bounce_count > 10 else "MEDIUM"
            report.flags.append(
                f"[{severity}] {report.bounce_count} bounced/returned instruments detected – "
                "significant liquidity concern."
            )
        elif report.bounce_count > 0:
            report.flags.append(
                f"{report.bounce_count} bounced/returned instrument(s) detected."
            )

        if report.cash_withdrawal_pct > self.cash_threshold_pct:
            report.flags.append(
                f"Cash withdrawals = {report.cash_withdrawal_pct:.1f}% of total debits "
                f"(threshold: {self.cash_threshold_pct}%). "
                "Possible undisclosed transactions or cash-based business."
            )

        if report.trough_balance < 0:
            report.flags.append(
                "Negative closing balance detected on at least one day – "
                "overdraft usage or bookkeeping error."
            )

        # ── Streak analysis: unusually regular round-number credits ──────────
        if "credit" in df.columns:
            round_number_flags = self._detect_round_number_deposits(df)
            report.flags.extend(round_number_flags)

        # ── Final risk score ──────────────────────────────────────────────────
        report.risk_score = self._risk_score(report)

        logger.info(
            "Bank analysis: ABB=%.0f credits=%.0f bounces=%d "
            "discrepancy=%s inflation_risk=%s risk=%.1f",
            report.abb, report.credit_turnover, report.bounce_count,
            report.bank_gst_discrepancy, report.revenue_inflation_risk,
            report.risk_score,
        )
        return report

    # ── Column standardisation ────────────────────────────────────────────────

    @staticmethod
    def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Map arbitrary column names to canonical names via keyword matching."""
        df = df.copy()
        col_map: Dict[str, str] = {}
        for col in df.columns:
            lower = col.lower().strip()
            if any(k in lower for k in ["txn date", "value date", "transaction date", "date"]):
                col_map.setdefault(col, "date")
            elif any(k in lower for k in ["desc", "narration", "particulars", "remarks", "chq", "ref"]):
                col_map.setdefault(col, "description")
            elif any(k in lower for k in ["withdrawal", "debit", "dr.", " dr", "dr "]):
                col_map.setdefault(col, "debit")
            elif any(k in lower for k in ["deposit", "credit", "cr.", " cr", "cr "]):
                col_map.setdefault(col, "credit")
            elif any(k in lower for k in ["balance", "closing bal", "bal.", "bal "]):
                col_map.setdefault(col, "balance")
        df = df.rename(columns=col_map)
        for needed in ["debit", "credit"]:
            if needed not in df.columns:
                df[needed] = 0.0
        return df

    @staticmethod
    def load_excel(file_bytes: bytes) -> pd.DataFrame:
        """
        Load a bank statement from Excel bytes (xlsx/xls).
        Auto-detects the sheet with the most rows.
        """
        try:
            xl = pd.ExcelFile(io.BytesIO(file_bytes))
            # Pick the sheet with the most rows
            best_df = pd.DataFrame()
            for sheet in xl.sheet_names:
                df = xl.parse(sheet, dtype=str)
                if len(df) > len(best_df):
                    best_df = df
            return best_df
        except Exception as exc:
            logger.warning("Excel load failed: %s", exc)
            return pd.DataFrame()

    @staticmethod
    def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
        """Cast numeric columns; parse dates from common Indian formats."""
        for col in ["debit", "credit", "balance"]:
            if col in df.columns:
                df[col] = (
                    pd.to_numeric(
                        df[col].astype(str)
                            .str.replace(",", "", regex=False)
                            .str.replace(" ", "", regex=False)
                            .str.strip(),
                        errors="coerce",
                    )
                    .fillna(0.0)
                )
        if "date" in df.columns:
            df["date"] = pd.to_datetime(
                df["date"], errors="coerce", dayfirst=True
            )
        return df

    # ── Analysis helpers ──────────────────────────────────────────────────────

    def _count_bounces(self, df: pd.DataFrame) -> int:
        if "description" not in df.columns:
            return 0
        pattern = "|".join(re.escape(kw) for kw in self.bounce_keywords)
        mask = df["description"].astype(str).str.lower().str.contains(
            pattern, na=False, regex=True
        )
        return int(mask.sum())

    def _detect_emis(self, df: pd.DataFrame) -> bool:
        if "description" not in df.columns:
            return False
        pattern = "|".join(re.escape(kw) for kw in self.emi_keywords)
        return bool(
            df["description"].astype(str).str.lower()
                .str.contains(pattern, na=False, regex=True)
                .any()
        )

    def _cash_withdrawal_pct(self, df: pd.DataFrame) -> float:
        total_debit = df["debit"].sum()
        if total_debit == 0 or "description" not in df.columns:
            return 0.0
        cash_mask = df["description"].astype(str).str.lower().str.contains(
            r"cash\s*(?:withdrawal|debit|atm|cdm|wd)",
            na=False, regex=True,
        )
        return float(df.loc[cash_mask, "debit"].sum() / total_debit * 100)

    @staticmethod
    def _monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate transactions by calendar month."""
        work = df.copy()
        work = work[work["date"].notna()]
        if work.empty:
            return pd.DataFrame()
        work["month"] = work["date"].dt.to_period("M")
        summary = (
            work.groupby("month")
            .agg(
                total_credits=("credit", "sum"),
                total_debits=("debit", "sum"),
                closing_balance=("balance", "last"),
                txn_count=("credit", "count"),
            )
            .reset_index()
        )
        summary["month"] = summary["month"].astype(str)
        return summary

    @staticmethod
    def _detect_round_number_deposits(df: pd.DataFrame) -> List[str]:
        """
        Flag if a high proportion of credit transactions are suspiciously
        round numbers (multiples of 1 lakh). This is a common characteristic
        of fictitious revenue inflation or layering.
        """
        flags: List[str] = []
        non_zero_credits = df.loc[df["credit"] > 0, "credit"]
        if len(non_zero_credits) < 5:
            return flags

        round_mask = (non_zero_credits % 100_000 == 0)
        round_pct  = round_mask.sum() / len(non_zero_credits) * 100

        if round_pct > 60:
            flags.append(
                f"{round_pct:.0f}% of credit transactions are exact multiples of ₹1,00,000 "
                "— possible fictitious credits or structured deposits."
            )
        return flags

    # ── Risk scoring ──────────────────────────────────────────────────────────

    def _risk_score(self, report: BankAnalysisReport) -> float:
        """
        Composite risk score [0, 100].

        Component weights
        -----------------
        Bounces                : up to 30 pts
        Cash withdrawals high  : up to 20 pts
        GST/bank discrepancy   : up to 25 pts
        Revenue inflation risk : 15 pts
        Negative balance       : 10 pts
        """
        score = 0.0
        score += min(report.bounce_count * 6, 30)
        score += min(report.cash_withdrawal_pct * 0.5, 20)
        if report.gst_vs_bank_pct is not None:
            score += min(abs(report.gst_vs_bank_pct) * 0.5, 25)
        if report.revenue_inflation_risk:
            score += 15
        if report.trough_balance < 0:
            score += 10
        return min(round(score, 1), 100.0)

