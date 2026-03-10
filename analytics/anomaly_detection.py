"""
analytics/anomaly_detection.py
================================
Financial Trend Anomaly Detection

Detects statistically unusual patterns in multi-year financial data using:
  1. Z-score method for cross-sectional outliers
  2. Isolation Forest (unsupervised ML) for multivariate anomalies
  3. Interquartile Range (IQR) for time-series trend breaks
  4. Benford's Law first-digit test for fabricated numbers

Each method generates a list of AnomalyAlert objects which are aggregated
into a final per-company risk score.

Public API
----------
    detector = AnomalyDetector()
    result = detector.run(financials_df)
    # result.alerts         → list[AnomalyAlert]
    # result.anomaly_score  → float 0-100
    # result.benford_pvalue → float (p-value; low = suspicious)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class AnomalyAlert:
    """A single detected anomaly."""
    metric: str
    method: str              # "zscore" | "iqr" | "isolation_forest" | "benford"
    severity: str            # "low" | "medium" | "high"
    description: str
    value: Optional[float] = None
    expected_range: Optional[str] = None


@dataclass
class AnomalyResult:
    """Aggregated output of anomaly detection."""
    alerts: List[AnomalyAlert] = field(default_factory=list)
    anomaly_score: float = 0.0   # 0 (clean) to 100 (severely anomalous)
    benford_pvalue: Optional[float] = None
    high_count: int = 0
    medium_count: int = 0

    def by_severity(self, severity: str) -> List[AnomalyAlert]:
        return [a for a in self.alerts if a.severity == severity]


# ── Detector ──────────────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Runs multiple anomaly detection methods on financial data.

    Parameters
    ----------
    zscore_threshold : float
        Z-score above which a value is considered an outlier (default 3).
    iqr_multiplier : float
        IQR fence multiplier (default 1.5 = standard Tukey).
    use_isolation_forest : bool
        Enable Isolation Forest (requires scikit-learn). Default True.
    """

    def __init__(
        self,
        zscore_threshold: float = 3.0,
        iqr_multiplier: float = 1.5,
        use_isolation_forest: bool = True,
    ) -> None:
        self.zscore_threshold = zscore_threshold
        self.iqr_multiplier = iqr_multiplier
        self.use_isolation_forest = use_isolation_forest

    # ── Public entry point ────────────────────────────────────────────────────
    def run(self, financials: pd.DataFrame) -> AnomalyResult:
        """
        Run all anomaly detectors on a financial time-series DataFrame.

        Parameters
        ----------
        financials : pd.DataFrame
            Each row = one period (year/quarter).
            Columns should include numeric financial metrics.
        """
        result = AnomalyResult()
        df = financials.select_dtypes(include=[np.number]).copy().dropna(axis=1, how="all")

        if df.empty:
            logger.warning("AnomalyDetector: empty numeric DataFrame received.")
            return result

        # ── Method 1: Z-score ─────────────────────────────────────────────────
        z_alerts = self._zscore_check(df)
        result.alerts.extend(z_alerts)

        # ── Method 2: IQR fence ───────────────────────────────────────────────
        iqr_alerts = self._iqr_check(df)
        result.alerts.extend(iqr_alerts)

        # ── Method 3: Isolation Forest ────────────────────────────────────────
        if self.use_isolation_forest and len(df) >= 4:
            iso_alerts = self._isolation_forest_check(df)
            result.alerts.extend(iso_alerts)

        # ── Method 4: Benford's Law ───────────────────────────────────────────
        all_values = df.values.flatten()
        all_values = all_values[~np.isnan(all_values)]
        if len(all_values) > 20:
            p_value = self._benfords_test(all_values)
            result.benford_pvalue = p_value
            if p_value < 0.05:
                result.alerts.append(AnomalyAlert(
                    metric="all_financial_figures",
                    method="benford",
                    severity="high" if p_value < 0.01 else "medium",
                    description=(
                        f"Benford's Law test p-value = {p_value:.4f}. "
                        "Distribution of leading digits is statistically unusual – "
                        "possible data fabrication."
                    ),
                    value=p_value,
                ))

        # ── Score & summarise ─────────────────────────────────────────────────
        result.high_count   = sum(1 for a in result.alerts if a.severity == "high")
        result.medium_count = sum(1 for a in result.alerts if a.severity == "medium")
        result.anomaly_score = min(
            result.high_count * 20 + result.medium_count * 8, 100.0
        )

        logger.info(
            "AnomalyDetector: %d alerts (H=%d, M=%d), score=%.1f, benford_p=%.4f",
            len(result.alerts), result.high_count, result.medium_count,
            result.anomaly_score, result.benford_pvalue or 1.0,
        )
        return result

    # ── Method 1: Z-score ─────────────────────────────────────────────────────
    def _zscore_check(self, df: pd.DataFrame) -> List[AnomalyAlert]:
        """Flag values more than ``zscore_threshold`` standard deviations from the column mean."""
        alerts: List[AnomalyAlert] = []
        if len(df) < 3:
            return alerts

        z_scores = df.apply(lambda col: np.abs(stats.zscore(col.dropna())))
        for col in df.columns:
            col_z = z_scores[col].dropna()
            outlier_idx = col_z[col_z > self.zscore_threshold].index
            for idx in outlier_idx:
                val = df.at[idx, col]
                col_mean = df[col].mean()
                col_std  = df[col].std()
                alerts.append(AnomalyAlert(
                    metric=col,
                    method="zscore",
                    severity="high" if col_z[idx] > 4.5 else "medium",
                    description=(
                        f"'{col}' at period {idx}: {val:,.2f} is "
                        f"{col_z[idx]:.1f}σ from mean ({col_mean:,.2f} ± {col_std:,.2f})."
                    ),
                    value=val,
                    expected_range=f"{col_mean - 2*col_std:,.2f} – {col_mean + 2*col_std:,.2f}",
                ))
        return alerts

    # ── Method 2: IQR fence ───────────────────────────────────────────────────
    def _iqr_check(self, df: pd.DataFrame) -> List[AnomalyAlert]:
        """Flag values outside the Tukey IQR fence."""
        alerts: List[AnomalyAlert] = []
        if len(df) < 4:
            return alerts

        for col in df.columns:
            series = df[col].dropna()
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.iqr_multiplier * iqr
            upper = q3 + self.iqr_multiplier * iqr
            outliers = series[(series < lower) | (series > upper)]
            for idx, val in outliers.items():
                alerts.append(AnomalyAlert(
                    metric=col,
                    method="iqr",
                    severity="medium",
                    description=(
                        f"'{col}' at period {idx}: {val:,.2f} is outside "
                        f"IQR fence [{lower:,.2f}, {upper:,.2f}]."
                    ),
                    value=val,
                    expected_range=f"{lower:,.2f} – {upper:,.2f}",
                ))
        return alerts

    # ── Method 3: Isolation Forest ────────────────────────────────────────────
    def _isolation_forest_check(self, df: pd.DataFrame) -> List[AnomalyAlert]:
        """Unsupervised multivariate anomaly detection using Isolation Forest."""
        alerts: List[AnomalyAlert] = []
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError:
            logger.warning("scikit-learn not installed. Isolation Forest skipped.")
            return alerts

        clf = IsolationForest(contamination=0.1, random_state=42)
        df_filled = df.fillna(df.median())
        predictions = clf.fit_predict(df_filled)
        anomaly_rows = df.index[predictions == -1].tolist()

        for row_idx in anomaly_rows:
            alerts.append(AnomalyAlert(
                metric="multivariate",
                method="isolation_forest",
                severity="high",
                description=(
                    f"Period '{row_idx}': multivariate Isolation Forest anomaly detected. "
                    "The combination of financial ratios in this period is statistically unusual."
                ),
            ))
        return alerts

    # ── Method 4: Benford's Law ───────────────────────────────────────────────
    @staticmethod
    def _benfords_test(values: np.ndarray) -> float:
        """
        Chi-square test of Benford's Law leading digit distribution.

        Returns p-value: low p → distribution is suspicious.
        """
        abs_vals = np.abs(values[values != 0])
        leading_digits = np.array([
            int(str(abs(v)).lstrip("0.").lstrip("0")[0])
            for v in abs_vals
            if str(abs(v)).lstrip("0.").lstrip("0")
        ])
        if len(leading_digits) == 0:
            return 1.0

        # Benford's expected probabilities for digits 1-9
        benford_probs = np.array([math.log10(1 + 1/d) for d in range(1, 10)])
        observed_counts = np.array([
            np.sum(leading_digits == d) for d in range(1, 10)
        ])
        expected_counts = benford_probs * len(leading_digits)

        # Chi-square goodness-of-fit (only non-zero expected cells)
        mask = expected_counts > 0
        chi2, p_value = stats.chisquare(observed_counts[mask], f_exp=expected_counts[mask])
        return float(p_value)
