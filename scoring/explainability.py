"""
scoring/explainability.py
==========================
SHAP Explainability Module for Intelli-Credit

Generates SHapley Additive exPlanations (SHAP) for XGBoost credit-model
predictions and produces three output formats required by the spec:

  1. Waterfall plot   — matplotlib Figure showing per-feature contribution
                         (pushes up or down from the base rate)
  2. Feature contribution table  — DataFrame + JSON, sorted by |SHAP|
  3. Natural language explanation — sentence(s) describing the key drivers
                                    in plain English

Example NL output
-----------------
  "Loan risk increased due to high debt-to-equity ratio (2.85×) and
   3 active litigation cases. Risk was partly offset by strong revenue
   growth (CAGR 12.3%) and healthy DSCR (1.6×)."

Architecture
------------
  SHAPExplainer            : orchestrates the full pipeline
  ExplanationResult        : output dataclass with plot / text / JSON methods
  NLExplainationBuilder    : converts SHAP values to natural language
  _HeuristicShapEngine     : SHAP-like approximation when no model is trained

Public API
----------
    explainer = SHAPExplainer(ml_model=model)

    # Full explanation from a trained XGBoost model
    result = explainer.explain(feature_dict)

    # Outputs:
    result.plot_waterfall()         → matplotlib Figure
    result.plot_bar()               → matplotlib Figure
    result.to_dataframe()           → pd.DataFrame
    result.to_json()                → dict (contribution table + summary)
    result.natural_language_summary → str (plain-English explanation)
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _MPL = True
except ImportError:
    plt = None   # type: ignore[assignment]
    _MPL = False

try:
    import shap as _shap
    _SHAP = True
except ImportError:
    _shap = None  # type: ignore[assignment]
    _SHAP = False

try:
    from scoring.ml_credit_model import CreditMLModel, FEATURE_SCHEMA
except Exception:
    CreditMLModel = None          # type: ignore[assignment,misc]
    FEATURE_SCHEMA = []           # type: ignore[assignment]

try:
    from config.settings import settings
    _BG_SAMPLES = getattr(settings, "shap_background_samples", 100)
except Exception:
    _BG_SAMPLES = 100

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Human-readable feature labels (for NL generation and axis labels)
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_LABELS: Dict[str, str] = {
    "dscr":                       "DSCR",
    "debt_to_equity":             "Debt-to-Equity ratio",
    "current_ratio":              "current ratio",
    "interest_coverage":          "interest coverage",
    "net_profit_margin":          "net profit margin",
    "roa":                        "return on assets",
    "roe":                        "return on equity",
    "ebitda_margin":              "EBITDA margin",
    "quick_ratio":                "quick ratio",
    "asset_turnover":             "asset turnover",
    "debt_to_assets":             "debt-to-assets ratio",
    "revenue_cagr_3yr":           "3-year revenue CAGR",
    "revenue_yoy_growth":         "year-on-year revenue growth",
    "gst_itc_variance_pct":       "GST ITC mismatch",
    "gst_risk_score":             "GST risk score",
    "bank_abb":                   "average bank balance",
    "bank_bounce_count":          "cheque bounce count",
    "bank_cash_withdrawal_pct":   "cash withdrawal ratio",
    "bank_gst_variance_pct":      "bank-GST variance",
    "news_sentiment_score":       "news sentiment",
    "litigation_risk_score":      "litigation risk score",
    "regulatory_compliance_score":"regulatory compliance score",
    "years_in_business":          "years in business",
    "promoter_stake_pct":         "promoter stake",
    "five_cs_character":          "Character score",
    "five_cs_capacity":           "Capacity score",
    "five_cs_capital":            "Capital score",
    "five_cs_collateral":         "Collateral score",
    "five_cs_conditions":         "Conditions score",
}

# Features where a HIGH value = HIGH RISK (positive SHAP = risk increase)
RISK_INCREASING_FEATURES = {
    "debt_to_equity", "debt_to_assets", "gst_itc_variance_pct",
    "gst_risk_score", "bank_bounce_count", "bank_cash_withdrawal_pct",
    "bank_gst_variance_pct", "litigation_risk_score",
}
# Features where a LOW value = HIGH RISK (negative SHAP = risk increase)
RISK_DECREASING_FEATURES = {
    "dscr", "current_ratio", "quick_ratio", "interest_coverage",
    "net_profit_margin", "roa", "roe", "ebitda_margin", "asset_turnover",
    "revenue_cagr_3yr", "revenue_yoy_growth", "bank_abb",
    "news_sentiment_score", "regulatory_compliance_score",
    "years_in_business", "promoter_stake_pct",
    "five_cs_character", "five_cs_capacity", "five_cs_capital",
    "five_cs_collateral", "five_cs_conditions",
}

# Feature display units / format helpers
FEATURE_UNITS: Dict[str, str] = {
    "debt_to_equity":           "×",
    "current_ratio":            "×",
    "quick_ratio":              "×",
    "interest_coverage":        "×",
    "dscr":                     "×",
    "asset_turnover":           "×",
    "revenue_cagr_3yr":         "%",
    "revenue_yoy_growth":       "%",
    "net_profit_margin":        "%",
    "roa":                      "%",
    "roe":                      "%",
    "ebitda_margin":            "%",
    "gst_itc_variance_pct":     "%",
    "bank_cash_withdrawal_pct": "%",
    "bank_gst_variance_pct":    "%",
    "promoter_stake_pct":       "%",
    "litigation_risk_score":    "/100",
    "gst_risk_score":           "/100",
    "regulatory_compliance_score": "/100",
    "news_sentiment_score":     " (−1→+1)",
}


def _fmt_value(feature: str, value: float) -> str:
    """Format a numeric feature value with appropriate units for NL text."""
    unit = FEATURE_UNITS.get(feature, "")
    if unit in ("%", "/100"):
        return f"{value:.1f}{unit}"
    elif unit == "×":
        return f"{value:.2f}{unit}"
    elif "bank_abb" in feature:
        return f"₹{value:,.0f}"
    elif unit:
        return f"{value:.2f}{unit}"
    else:
        return f"{value:.2f}"


# ══════════════════════════════════════════════════════════════════════════════
# Natural Language Explanation Builder
# ══════════════════════════════════════════════════════════════════════════════

class NLExplanationBuilder:
    """
    Converts SHAP contribution vectors into natural-language summaries.

    The generated text follows this structure:
      "Loan risk [increased / was elevated] due to [negative drivers].
       [Risk was partly offset by / Additionally, ] [positive drivers]."

    Parameters
    ----------
    top_n_negative : int
        Number of risk-increasing factors to mention.
    top_n_positive : int
        Number of risk-mitigating factors to mention.
    shap_threshold : float
        Minimum absolute SHAP value to include a feature in the narrative
        (filters out near-zero contributors).
    """

    def __init__(
        self,
        top_n_negative: int = 3,
        top_n_positive: int = 2,
        shap_threshold: float = 0.005,
    ) -> None:
        self.top_n_neg   = top_n_negative
        self.top_n_pos   = top_n_positive
        self.threshold   = shap_threshold

    def build(
        self,
        feature_names:  List[str],
        feature_values: np.ndarray,
        shap_values:    np.ndarray,
        predicted_proba: float,
    ) -> str:
        """
        Generate a natural language explanation string.

        Returns
        -------
        str : plain-English explanation, 1–3 sentences.
        """
        # Pair each feature with its SHAP contribution
        contributions = list(zip(feature_names, feature_values, shap_values))

        # Separate risk-increasing (positive SHAP) and risk-mitigating (negative SHAP)
        # In a binary logistic model: positive SHAP = pushes toward class 1 (default)
        risk_increasing = [
            (name, val, shap)
            for name, val, shap in contributions
            if shap > self.threshold
        ]
        risk_mitigating = [
            (name, val, shap)
            for name, val, shap in contributions
            if shap < -self.threshold
        ]

        # Sort by magnitude
        risk_increasing.sort(key=lambda x: -abs(x[2]))
        risk_mitigating.sort(key=lambda x: -abs(x[2]))

        # Build driver phrases
        neg_phrases = self._to_phrases(risk_increasing[:self.top_n_neg], increasing=True)
        pos_phrases = self._to_phrases(risk_mitigating[:self.top_n_pos], increasing=False)

        # Opening based on risk level
        if predicted_proba >= 0.50:
            opening = "Loan risk is <b>HIGH</b>"
        elif predicted_proba >= 0.25:
            opening = "Loan risk is <b>ELEVATED</b>"
        elif predicted_proba >= 0.10:
            opening = "Loan risk is <b>MODERATE</b>"
        else:
            opening = "Loan risk is <b>LOW</b>"

        sentences: List[str] = []

        if neg_phrases:
            sentences.append(
                f"{opening} due to {self._join(neg_phrases)}."
            )
        else:
            sentences.append(f"{opening}.")

        if pos_phrases:
            if neg_phrases:
                sentences.append(
                    f"Risk is partly offset by {self._join(pos_phrases)}."
                )
            else:
                sentences.append(
                    f"Positive factors include {self._join(pos_phrases)}."
                )

        # Add PD explicitly
        sentences.append(
            f"Predicted default probability: <b>{predicted_proba:.1%}</b>."
        )

        return " ".join(sentences)

    def build_plain(
        self,
        feature_names:  List[str],
        feature_values: np.ndarray,
        shap_values:    np.ndarray,
        predicted_proba: float,
    ) -> str:
        """Return the NL explanation without HTML bold tags."""
        html = self.build(feature_names, feature_values, shap_values, predicted_proba)
        return html.replace("<b>", "").replace("</b>", "")

    def _to_phrases(
        self, items: List[Tuple], increasing: bool
    ) -> List[str]:
        phrases = []
        for name, val, shap in items:
            label = FEATURE_LABELS.get(name, name.replace("_", " "))
            val_str = _fmt_value(name, val)

            if increasing:
                # This feature is pushing risk UP
                qualifier = self._risk_qualifier_high(name, val)
                phrases.append(f"{qualifier} {label} ({val_str})" if val_str else f"{qualifier} {label}")
            else:
                # This feature is pulling risk DOWN
                qualifier = self._risk_qualifier_low(name, val)
                phrases.append(f"{qualifier} {label} ({val_str})" if val_str else f"{qualifier} {label}")
        return phrases

    @staticmethod
    def _risk_qualifier_high(feature: str, value: float) -> str:
        """Choose an adjective for features pushing risk up."""
        if feature in RISK_INCREASING_FEATURES:
            if value > 70:
                return "very high"
            return "high"
        else:
            # Low value of a normally-good feature is risky
            if value < 0.5:
                return "very low"
            return "low"

    @staticmethod
    def _risk_qualifier_low(feature: str, value: float) -> str:
        """Choose an adjective for features pulling risk down."""
        if feature in RISK_DECREASING_FEATURES:
            if value > 80:
                return "strong"
            return "healthy"
        else:
            if value < 10:
                return "low"
            return "controlled"

    @staticmethod
    def _join(phrases: List[str]) -> str:
        if not phrases:
            return ""
        if len(phrases) == 1:
            return phrases[0]
        return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


# ══════════════════════════════════════════════════════════════════════════════
# Heuristic SHAP approximation (no model needed)
# ══════════════════════════════════════════════════════════════════════════════

class _HeuristicShapEngine:
    """
    Approximates SHAP contributions using analytical rules when no trained
    model is available.  Signs are calibrated to match XGBoost convention:
      positive SHAP  → pushes toward default (class 1)
      negative SHAP  → pushes toward performing (class 0)

    The magnitude is proportional to how far the value deviates from a
    "neutral" reference (similar to the SHAP baseline with background mean).
    """

    # (feature_name, neutral_ref, scale, direction)
    # direction=+1: high value → high risk  (positive SHAP)
    # direction=-1: high value → low risk   (negative SHAP → risk goes down)
    _RULES = [
        ("dscr",                       1.25,  0.10, -1),
        ("debt_to_equity",             2.00,  0.05, +1),
        ("current_ratio",              1.25,  0.06, -1),
        ("interest_coverage",          2.50,  0.025,-1),
        ("ebitda_margin",              8.00,  0.004,-1),
        ("net_profit_margin",          4.00,  0.004,-1),
        ("roa",                        4.00,  0.005,-1),
        ("revenue_cagr_3yr",           5.00,  0.003,-1),
        ("litigation_risk_score",     15.00,  0.002, +1),
        ("gst_risk_score",            20.00,  0.002, +1),
        ("news_sentiment_score",       0.00,  0.05, -1),
        ("regulatory_compliance_score",80.00,  0.002,-1),
        ("bank_bounce_count",          1.00,  0.015, +1),
        ("bank_cash_withdrawal_pct",  15.00,  0.002, +1),
        ("five_cs_character",         65.00,  0.002,-1),
        ("five_cs_capacity",          65.00,  0.002,-1),
        ("five_cs_capital",           60.00,  0.002,-1),
        ("five_cs_collateral",        55.00,  0.002,-1),
        ("five_cs_conditions",        60.00,  0.002,-1),
        ("promoter_stake_pct",        50.00,  0.001,-1),
        ("years_in_business",          8.00,  0.003,-1),
    ]

    def compute(self, features: Dict[str, float]) -> Tuple[np.ndarray, float]:
        """
        Returns (shap_values, base_value) arrays aligned with FEATURE_SCHEMA.
        """
        shap_map: Dict[str, float] = {}
        for feat, ref, scale, direction in self._RULES:
            val = features.get(feat, ref)
            deviation = (val - ref) * scale
            shap_map[feat] = direction * deviation

        shap_arr = np.array([shap_map.get(f, 0.0) for f in FEATURE_SCHEMA])
        base_value = 0.10   # typical population default rate
        return shap_arr, base_value


# ══════════════════════════════════════════════════════════════════════════════
# ExplanationResult
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ExplanationResult:
    """
    Full output of a SHAP explanation for one credit applicant.

    Attributes
    ----------
    shap_values         : ndarray  — per-feature SHAP values (aligned to FEATURE_SCHEMA)
    expected_value      : float    — model base / expected value
    feature_names       : list     — feature name strings
    feature_values      : ndarray  — raw numeric feature values
    predicted_proba     : float    — model predicted default probability [0,1]
    natural_language_summary : str — plain-English explanation
    source              : str      — "shap_tree" | "heuristic"
    """
    shap_values:              np.ndarray
    expected_value:           float
    feature_names:            List[str]
    feature_values:           np.ndarray
    predicted_proba:          float
    natural_language_summary: str = ""
    source:                   str = "shap_tree"

    # ── Contribution table ────────────────────────────────────────────────────

    def to_dataframe(self) -> pd.DataFrame:
        """
        Return a DataFrame of feature contributions sorted by |SHAP|.

        Columns: Feature | Display Name | Value | SHAP Contribution | Direction
        """
        df = pd.DataFrame({
            "Feature":           self.feature_names,
            "Display Name":      [FEATURE_LABELS.get(f, f.replace("_"," ")) for f in self.feature_names],
            "Value":             self.feature_values,
            "SHAP Contribution": self.shap_values,
        })
        df["Direction"] = df["SHAP Contribution"].apply(
            lambda v: "Risk +" if v > 0 else ("Risk −" if v < 0 else "Neutral")
        )
        df = df.reindex(
            df["SHAP Contribution"].abs().sort_values(ascending=False).index
        )
        return df.reset_index(drop=True)

    def to_json(self) -> Dict:
        """
        Canonical JSON output for pipeline / CAM integration.

        {
            "predicted_proba":       0.24,
            "expected_value":        0.10,
            "source":                "shap_tree",
            "natural_language_summary": "...",
            "top_risk_drivers":      [...],
            "top_mitigating_factors":[...],
            "contributions":         [{feature, display_name, value, shap_contribution, direction}, ...]
        }
        """
        df = self.to_dataframe()
        contribs = df.to_dict(orient="records")

        # Top risk-increasing and risk-mitigating features
        risk_drivers = [
            {"feature": r["Feature"], "display": r["Display Name"],
             "value": round(r["Value"], 4), "shap": round(r["SHAP Contribution"], 6)}
            for r in contribs if r["SHAP Contribution"] > 0
        ][:5]

        mitigating = [
            {"feature": r["Feature"], "display": r["Display Name"],
             "value": round(r["Value"], 4), "shap": round(r["SHAP Contribution"], 6)}
            for r in contribs if r["SHAP Contribution"] < 0
        ][:5]

        return {
            "predicted_proba":           round(self.predicted_proba, 4),
            "expected_value":            round(self.expected_value,  4),
            "source":                    self.source,
            "natural_language_summary":  self.natural_language_summary,
            "top_risk_drivers":          risk_drivers,
            "top_mitigating_factors":    mitigating,
            "contributions": [
                {
                    "feature":           r["Feature"],
                    "display_name":      r["Display Name"],
                    "value":             round(float(r["Value"]), 4),
                    "shap_contribution": round(float(r["SHAP Contribution"]), 6),
                    "direction":         r["Direction"],
                }
                for r in contribs
            ],
        }

    # ── Waterfall plot ────────────────────────────────────────────────────────

    def plot_waterfall(
        self,
        max_display: int = 12,
        figsize: Tuple[int, int] = (11, 7),
        title: Optional[str] = None,
    ):
        """
        Matplotlib waterfall chart — shows how each feature pushes the
        prediction up (red) or down (green) from the base value.

        Falls back to the SHAP built-in if native matplotlib rendering fails.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if not _MPL:
            raise ImportError("matplotlib is required for waterfall plot.")

        # Sort contributions by |SHAP|, take top-N
        df = self.to_dataframe().head(max_display)
        features  = df["Display Name"].tolist()
        shap_vals = df["SHAP Contribution"].tolist()
        fv        = df["Value"].tolist()

        # Compute running total from expected_value
        base  = self.expected_value
        bars  = []
        start = base
        for sv in shap_vals:
            bars.append((start, sv))
            start += sv
        final = start

        # ── Draw ──────────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=figsize)
        y_pos = list(range(len(features)))

        for i, (feat, (left, width)) in enumerate(zip(features, bars)):
            color  = "#ef4444" if width > 0 else "#22c55e"
            actual_left = left if width >= 0 else left + width
            ax.barh(i, abs(width), left=actual_left, color=color,
                    alpha=0.85, edgecolor="white", linewidth=0.5)

            # SHAP value annotation
            xtext = actual_left + abs(width) + 0.002
            ax.text(xtext, i, f"{width:+.4f}", va="center", fontsize=8.5,
                    color="#374151", fontweight="bold")

            # Feature value annotation (right side)
            ax.text(-0.005, i, f"{feat}  = {fv[i]:.3g}",
                    va="center", ha="right", fontsize=8, color="#374151")

        # Base and final lines
        ax.axvline(base,  linestyle="--", color="#6b7280", linewidth=1.0, alpha=0.7,
                   label=f"E[f(X)] = {base:.4f}")
        ax.axvline(final, linestyle=":",  color="#1d4ed8", linewidth=1.3, alpha=0.9,
                   label=f"f(x) = {final:.4f}")

        ax.set_yticks(y_pos)
        ax.set_yticklabels([""] * len(y_pos))   # labels already drawn as text
        ax.set_xlabel("SHAP Value  (contribution to default probability)", fontsize=9)

        title = title or (
            f"SHAP Waterfall  —  Predicted PD: {self.predicted_proba:.1%}  "
            f"  [{self.source.replace('_',' ').title()}]"
        )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

        # Legend patches
        r_patch = mpatches.Patch(color="#ef4444", alpha=0.85, label="Increases risk")
        g_patch = mpatches.Patch(color="#22c55e", alpha=0.85, label="Reduces risk")
        ax.legend(handles=[r_patch, g_patch], fontsize=8,
                  loc="lower right", framealpha=0.8)

        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(left=max(0, min(base, final) - 0.05))
        fig.tight_layout(pad=2.0)
        return fig

    # ── Bar chart ──────────────────────────────────────────────────────────────

    def plot_bar(
        self,
        top_n: int = 12,
        figsize: Tuple[int, int] = (10, 6),
    ):
        """Horizontal bar chart of |SHAP| feature contributions."""
        if not _MPL:
            raise ImportError("matplotlib is required.")
        df = self.to_dataframe().head(top_n)

        colors = ["#ef4444" if v > 0 else "#22c55e" for v in df["SHAP Contribution"]]
        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(
            df["Display Name"][::-1],
            df["SHAP Contribution"][::-1],
            color=colors[::-1],
            alpha=0.85, edgecolor="white",
        )
        ax.axvline(0, color="#374151", linewidth=0.8)
        ax.set_xlabel("SHAP Contribution (+ = increases default risk)", fontsize=9)
        ax.set_title(
            f"Feature Contributions — Credit Decision Explanation\n"
            f"Predicted PD: {self.predicted_proba:.1%}",
            fontsize=10, fontweight="bold",
        )
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(pad=2.0)
        return fig

    # ── Pretty print ──────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"ExplanationResult(\n"
            f"  predicted_proba={self.predicted_proba:.4f},\n"
            f"  source={self.source!r},\n"
            f"  natural_language_summary={self.natural_language_summary!r}\n"
            f")"
        )


# ══════════════════════════════════════════════════════════════════════════════
# SHAPExplainer
# ══════════════════════════════════════════════════════════════════════════════

class SHAPExplainer:
    """
    Orchestrates SHAP explanation for the Intelli-Credit XGBoost model.

    Mode selection
    --------------
    If a trained CreditMLModel is provided (or loadable), a real
    shap.TreeExplainer is used.  Otherwise, the module gracefully falls
    back to ``_HeuristicShapEngine`` so the pipeline never crashes.

    Parameters
    ----------
    ml_model : CreditMLModel, optional
        A trained or loaded instance.  If None, a new instance is created
        and ``load()`` is attempted.
    background_samples : int
        Number of background data-points for TreeExplainer calibration.
    nl_top_neg : int
        Number of risk-increasing drivers in the NL explanation.
    nl_top_pos : int
        Number of risk-mitigating factors in the NL explanation.
    """

    def __init__(
        self,
        ml_model=None,
        background_samples: Optional[int] = None,
        nl_top_neg: int = 3,
        nl_top_pos: int = 2,
    ) -> None:
        if CreditMLModel is not None:
            self.ml_model = ml_model or CreditMLModel()
        else:
            self.ml_model = ml_model
        self.background_samples = background_samples or _BG_SAMPLES
        self._explainer         = None      # shap.TreeExplainer, lazy
        self._nl_builder        = NLExplanationBuilder(
            top_n_negative=nl_top_neg,
            top_n_positive=nl_top_pos,
        )
        self._heuristic         = _HeuristicShapEngine()

    # ── Lazy TreeExplainer initialisation ────────────────────────────────────

    def _get_tree_explainer(self, background_data: Optional[pd.DataFrame] = None):
        """Return a shap.TreeExplainer, init-ing if necessary."""
        if self._explainer is not None:
            return self._explainer

        if not _SHAP:
            raise ImportError("shap is not installed. Run: pip install shap")

        if self.ml_model is None or self.ml_model._model is None:
            try:
                if self.ml_model is not None:
                    self.ml_model.load()
                else:
                    raise FileNotFoundError("No model")
            except (FileNotFoundError, RuntimeError) as exc:
                raise RuntimeError(
                    f"No trained model available for SHAP: {exc}"
                ) from exc

        # Build background dataset
        if background_data is not None:
            bg = background_data.sample(
                min(self.background_samples, len(background_data)), random_state=42
            )
        else:
            # Use synthetic dataset as background
            if CreditMLModel is not None and hasattr(CreditMLModel, "build_synthetic_dataset"):
                bg_X, _ = CreditMLModel.build_synthetic_dataset(
                    n_samples=max(50, self.background_samples), default_rate=0.10
                )
            else:
                bg_X = pd.DataFrame(
                    np.zeros((10, len(FEATURE_SCHEMA))), columns=FEATURE_SCHEMA
                )
            bg = bg_X.sample(min(self.background_samples, len(bg_X)), random_state=42)

            # Scale background if scaler is fitted
            if self.ml_model._scaler is not None:
                bg_arr = self.ml_model._scaler.transform(bg)
                bg = pd.DataFrame(bg_arr, columns=FEATURE_SCHEMA)

        self._explainer = _shap.TreeExplainer(
            self.ml_model._model,
            data=bg,
            model_output="probability",
        )
        logger.info("SHAP TreeExplainer initialised with %d background samples.", len(bg))
        return self._explainer

    # ── Main explain method ───────────────────────────────────────────────────

    def explain(
        self,
        features: Dict[str, float],
        background_data: Optional[pd.DataFrame] = None,
        force_heuristic: bool = False,
    ) -> ExplanationResult:
        """
        Generate a full SHAP explanation for one credit applicant.

        Parameters
        ----------
        features : dict
            Feature values (keys from FEATURE_SCHEMA). Missing keys → 0.
        background_data : pd.DataFrame, optional
            Historical samples for SHAP background calibration.
        force_heuristic : bool
            If True, bypass the ML model and use the heuristic engine.

        Returns
        -------
        ExplanationResult
        """
        source = "shap_tree"

        if not force_heuristic:
            try:
                result = self._explain_with_shap(features, background_data)
                result.source = "shap_tree"
            except Exception as exc:
                logger.warning(
                    "SHAP TreeExplainer unavailable (%s) — falling back to heuristic.", exc
                )
                result = self._explain_heuristic(features)
                result.source = "heuristic"
        else:
            result = self._explain_heuristic(features)
            result.source = "heuristic"

        # Attach NL explanation
        result.natural_language_summary = self._nl_builder.build_plain(
            feature_names=result.feature_names,
            feature_values=result.feature_values,
            shap_values=result.shap_values,
            predicted_proba=result.predicted_proba,
        )

        logger.info(
            "Explanation generated (source=%s, PD=%.3f): %s",
            result.source, result.predicted_proba,
            result.natural_language_summary[:80] + "...",
        )
        return result

    def _explain_with_shap(
        self,
        features: Dict[str, float],
        background_data: Optional[pd.DataFrame],
    ) -> ExplanationResult:
        """Use shap.TreeExplainer on the live XGBoost model."""
        explainer = self._get_tree_explainer(background_data)

        # Prepare & optionally scale the feature vector
        df = pd.DataFrame([{f: features.get(f, 0.0) for f in FEATURE_SCHEMA}])
        df_raw = df.copy()
        if self.ml_model._scaler is not None:
            arr = self.ml_model._scaler.transform(df)
            df_sc = pd.DataFrame(arr, columns=FEATURE_SCHEMA)
        else:
            df_sc = df

        sv = explainer.shap_values(df_sc)
        if isinstance(sv, list):
            sv = sv[1]   # class-1 (default) SHAP values
        sv = np.array(sv).flatten()

        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev = float(ev[1]) if len(ev) > 1 else float(ev[0])
        else:
            ev = float(ev)

        pd_prob = (
            self.ml_model.predict_proba(features)
            if self.ml_model is not None
            else float(np.clip(ev + sv.sum(), 0, 1))
        )

        return ExplanationResult(
            shap_values=sv,
            expected_value=ev,
            feature_names=FEATURE_SCHEMA,
            feature_values=df_raw.values.flatten(),
            predicted_proba=pd_prob,
        )

    def _explain_heuristic(self, features: Dict[str, float]) -> ExplanationResult:
        """Use heuristic SHAP approximation (no model required)."""
        shap_vals, base_value = self._heuristic.compute(features)

        # Predicted PD: either from ml_model heuristic or sum
        if self.ml_model is not None:
            try:
                pd_prob = self.ml_model.predict_proba(features)
            except Exception:
                pd_prob = float(np.clip(base_value + shap_vals.sum(), 0, 1))
        else:
            pd_prob = float(np.clip(base_value + shap_vals.sum(), 0, 1))

        feat_vals = np.array([features.get(f, 0.0) for f in FEATURE_SCHEMA])

        return ExplanationResult(
            shap_values=shap_vals,
            expected_value=base_value,
            feature_names=FEATURE_SCHEMA,
            feature_values=feat_vals,
            predicted_proba=pd_prob,
        )

    # ── Population-level summary ──────────────────────────────────────────────

    def plot_summary(
        self,
        X: pd.DataFrame,
        max_display: int = 15,
        figsize: Tuple[int, int] = (10, 8),
    ):
        """
        Beeswarm SHAP summary plot across a cohort of applicants.
        Requires shap and matplotlib.
        """
        if not _SHAP:
            raise ImportError("pip install shap")
        if not _MPL:
            raise ImportError("pip install matplotlib")

        explainer = self._get_tree_explainer(X)
        for col in FEATURE_SCHEMA:
            if col not in X.columns:
                X[col] = 0.0
        X = X[FEATURE_SCHEMA].fillna(0.0)

        if self.ml_model is not None and self.ml_model._scaler is not None:
            arr  = self.ml_model._scaler.transform(X)
            X_sc = pd.DataFrame(arr, columns=FEATURE_SCHEMA)
        else:
            X_sc = X

        sv = explainer.shap_values(X_sc)
        if isinstance(sv, list):
            sv = sv[1]

        fig, _ = plt.subplots(figsize=figsize)
        _shap.summary_plot(sv, X_sc, max_display=max_display, show=False)
        plt.title("SHAP Summary — Feature Impact on Default Probability", fontsize=11)
        return fig
