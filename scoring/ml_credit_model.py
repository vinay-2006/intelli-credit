"""
scoring/ml_credit_model.py
===========================
XGBoost Machine Learning Credit Risk Model

Trains and serves a binary classification model that predicts the
probability of default (PD) for a corporate borrower.

Feature set
-----------
The model uses a mix of financial ratios, GST signals, bank signals, and
research flags (see FEATURE_SCHEMA). In production, train on historical loan
performance data. For demonstration / unit testing, use ``build_synthetic_dataset``
to generate a labelled dataset derived from real-world patterns.

Training
--------
    model = CreditMLModel()
    X, y  = model.build_synthetic_dataset(n_samples=2000)
    metrics = model.train(X, y)

Inference (canonical output)
-----------------------------
    features = { "dscr": 1.2, "debt_to_equity": 3.1, ... }
    result   = model.score(features, credit_score=67)
    # result → {
    #     "credit_score":        67,
    #     "default_probability": 0.24,
    #     "risk_category":       "Medium"
    # }

Load a pre-trained model
------------------------
    model.load()
    result = model.score(features, credit_score)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
    _XGB = True
except ImportError:
    _XGB = False
    xgb = None  # type: ignore[assignment]

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        classification_report, roc_auc_score, average_precision_score
    )
    from sklearn.preprocessing import StandardScaler
    _SKLEARN = True
except ImportError:
    _SKLEARN = False
    train_test_split = StandardScaler = None  # type: ignore[assignment,misc]

try:
    from config.settings import settings
    _MODEL_PATH = settings.xgboost_model_path
except Exception:
    _MODEL_PATH = Path("models/credit_model.json")

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Feature schema
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_SCHEMA: List[str] = [
    # Financial ratios
    "current_ratio",
    "quick_ratio",
    "dscr",
    "debt_to_equity",
    "interest_coverage",
    "net_profit_margin",
    "roa",
    "roe",
    "ebitda_margin",
    "asset_turnover",
    "debt_to_assets",
    # Revenue signals
    "revenue_cagr_3yr",
    "revenue_yoy_growth",
    # GST signals
    "gst_itc_variance_pct",
    "gst_risk_score",
    # Bank signals
    "bank_abb",
    "bank_bounce_count",
    "bank_cash_withdrawal_pct",
    "bank_gst_variance_pct",
    # Research signals
    "news_sentiment_score",
    "litigation_risk_score",
    "regulatory_compliance_score",
    # Company signals
    "years_in_business",
    "promoter_stake_pct",
    # Five-Cs component scores
    "five_cs_character",
    "five_cs_capacity",
    "five_cs_capital",
    "five_cs_collateral",
    "five_cs_conditions",
]

# ── Risk category bands ───────────────────────────────────────────────────────
# These translate a default_probability [0, 1] to a named risk tier.
PD_RISK_BANDS: List[Tuple[float, str]] = [
    (0.0,  "Low"),       # PD < 0.15
    (0.15, "Medium"),    # 0.15 ≤ PD < 0.35
    (0.35, "High"),      # 0.35 ≤ PD < 0.65
    (0.65, "Very High"), # PD ≥ 0.65
]

def _pd_to_risk_category(pd_prob: float) -> str:
    """Map a default probability [0, 1] to a risk category label."""
    category = "Low"
    for threshold, label in PD_RISK_BANDS:
        if pd_prob >= threshold:
            category = label
    return category


# ══════════════════════════════════════════════════════════════════════════════
# Default XGBoost hyperparameters
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_PARAMS: Dict = {
    "n_estimators":     300,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma":            0.1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "scale_pos_weight": 5,          # accounts for class imbalance (~5-10% NPA rate)
    "objective":        "binary:logistic",
    "eval_metric":      "auc",
    "random_state":     42,
    # NOTE: use_label_encoder removed — deprecated in XGBoost >= 1.6
}


# ══════════════════════════════════════════════════════════════════════════════
# Model class
# ══════════════════════════════════════════════════════════════════════════════

class CreditMLModel:
    """
    XGBoost-based credit default probability model.

    Parameters
    ----------
    model_path : Path, optional
        Path to save / load the XGBoost JSON model.
    params : dict, optional
        XGBoost hyperparameters (overrides defaults).
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        params: Optional[Dict] = None,
    ) -> None:
        self.model_path      = model_path or _MODEL_PATH
        self.params          = {**DEFAULT_PARAMS, **(params or {})}
        self._model: Optional["xgb.XGBClassifier"] = None   # type: ignore[name-defined]
        self._scaler: Optional["StandardScaler"]    = None   # type: ignore[name-defined]
        self._feature_names: List[str]              = FEATURE_SCHEMA.copy()

    # ── Synthetic dataset ─────────────────────────────────────────────────────

    @staticmethod
    def build_synthetic_dataset(
        n_samples: int = 2000,
        default_rate: float = 0.10,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Generate a realistic synthetic labelled dataset for training / testing.

        The data-generating process encodes domain knowledge:
          - Lower DSCR → higher default probability
          - Higher D/E  → higher default probability
          - Higher EBITDA margin → lower default probability
          - Low news sentiment + high litigation → higher default probability

        This allows ``train`` to be called immediately without real data.

        Parameters
        ----------
        n_samples : int
            Number of rows to generate.
        default_rate : float
            Target fraction of defaults in the dataset.

        Returns
        -------
        X : pd.DataFrame
            Feature matrix with FEATURE_SCHEMA columns.
        y : pd.Series
            Binary labels (1 = default, 0 = performing).
        """
        rng = np.random.default_rng(random_state)

        # Performing borrowers (base profile: healthy ratios)
        n_perf = int(n_samples * (1 - default_rate))
        # Defaulting borrowers (stressed profile)
        n_def  = n_samples - n_perf

        def _clip(arr, lo, hi):
            return np.clip(arr, lo, hi)

        def _gen(n: int, defaulting: bool) -> Dict[str, np.ndarray]:
            sign = 1 if defaulting else 0
            return {
                # Liquidity
                "current_ratio":    _clip(rng.normal(1.6 - sign * 0.8, 0.4, n), 0.2, 5.0),
                "quick_ratio":      _clip(rng.normal(1.0 - sign * 0.5, 0.3, n), 0.1, 4.0),
                # DSCR — key credit signal
                "dscr":             _clip(rng.normal(1.5 - sign * 0.9, 0.35, n), 0.1, 4.0),
                # Leverage
                "debt_to_equity":   _clip(rng.normal(1.5 + sign * 2.5, 0.8, n), 0.1, 10.0),
                "interest_coverage":_clip(rng.normal(4.0 - sign * 3.0, 1.0, n), 0.1, 12.0),
                "debt_to_assets":   _clip(rng.normal(0.35 + sign * 0.25, 0.1, n), 0.0, 1.0),
                # Profitability
                "net_profit_margin":_clip(rng.normal(8.0 - sign * 7.0, 3.0, n), -20.0, 40.0),
                "roa":              _clip(rng.normal(7.0 - sign * 6.0, 2.5, n), -10.0, 30.0),
                "roe":              _clip(rng.normal(14.0 - sign * 12.0, 4.0, n), -30.0, 60.0),
                "ebitda_margin":    _clip(rng.normal(14.0 - sign * 10.0, 4.0, n), -5.0, 40.0),
                "asset_turnover":   _clip(rng.normal(1.2 - sign * 0.4, 0.3, n), 0.1, 4.0),
                # Revenue signals
                "revenue_cagr_3yr": _clip(rng.normal(10.0 - sign * 8.0, 5.0, n), -20.0, 40.0),
                "revenue_yoy_growth":_clip(rng.normal(8.0 - sign * 6.0, 5.0, n), -30.0, 50.0),
                # GST
                "gst_itc_variance_pct":_clip(rng.exponential(3.0 + sign * 10.0, n), 0.0, 60.0),
                "gst_risk_score":   _clip(rng.normal(20.0 + sign * 40.0, 15.0, n), 0.0, 100.0),
                # Bank
                "bank_abb":         _clip(rng.normal(5e6 - sign * 3e6, 2e6, n), 0.0, 30e6),
                "bank_bounce_count":_clip(rng.normal(sign * 4.0, 2.0, n), 0.0, 30.0),
                "bank_cash_withdrawal_pct":_clip(rng.normal(10.0 + sign * 20.0, 8.0, n), 0.0, 80.0),
                "bank_gst_variance_pct":_clip(rng.normal(5.0 + sign * 15.0, 6.0, n), 0.0, 50.0),
                # Research
                "news_sentiment_score":_clip(rng.normal(0.2 - sign * 0.5, 0.4, n), -1.0, 1.0),
                "litigation_risk_score":_clip(rng.normal(15.0 + sign * 40.0, 15.0, n), 0.0, 100.0),
                "regulatory_compliance_score":_clip(rng.normal(85.0 - sign * 30.0, 12.0, n), 0.0, 100.0),
                # Company
                "years_in_business":_clip(rng.normal(12.0 - sign * 6.0, 4.0, n), 1.0, 50.0),
                "promoter_stake_pct":_clip(rng.normal(55.0 - sign * 20.0, 15.0, n), 5.0, 100.0),
                # Five-Cs
                "five_cs_character": _clip(rng.normal(70.0 - sign * 25.0, 12.0, n), 0.0, 100.0),
                "five_cs_capacity":  _clip(rng.normal(68.0 - sign * 28.0, 12.0, n), 0.0, 100.0),
                "five_cs_capital":   _clip(rng.normal(65.0 - sign * 22.0, 12.0, n), 0.0, 100.0),
                "five_cs_collateral":_clip(rng.normal(60.0 - sign * 15.0, 15.0, n), 0.0, 100.0),
                "five_cs_conditions":_clip(rng.normal(62.0 - sign * 12.0, 10.0, n), 0.0, 100.0),
            }

        perf_data = _gen(n_perf, defaulting=False)
        def_data  = _gen(n_def,  defaulting=True)

        combined = {
            col: np.concatenate([perf_data[col], def_data[col]])
            for col in FEATURE_SCHEMA
        }
        X = pd.DataFrame(combined)[FEATURE_SCHEMA]
        y = pd.Series(
            np.concatenate([np.zeros(n_perf), np.ones(n_def)]),
            dtype=int, name="default",
        )
        # Shuffle
        idx = rng.permutation(len(X))
        return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_fraction: float = 0.15,
        verbose: bool = False,
    ) -> Dict[str, float]:
        """
        Train the XGBoost classifier on labelled loan data.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix. May contain any subset of FEATURE_SCHEMA columns.
        y : pd.Series
            Binary labels: 1 = default, 0 = performing.
        eval_fraction : float
            Fraction held out for evaluation reporting.
        verbose : bool
            Whether to show XGBoost training progress.

        Returns
        -------
        dict with roc_auc, average_precision, precision, recall, f1_score
        """
        if not _XGB or not _SKLEARN:
            raise ImportError("XGBoost and scikit-learn are required. Run: pip install xgboost scikit-learn")

        X = self._prepare_features(X)
        X_train, X_eval, y_train, y_eval = train_test_split(
            X, y, test_size=eval_fraction, stratify=y, random_state=42
        )

        # StandardScaler (improves convergence even for tree models)
        self._scaler = StandardScaler()
        X_tr_sc = self._scaler.fit_transform(X_train)
        X_ev_sc = self._scaler.transform(X_eval)

        self._model = xgb.XGBClassifier(**self.params)
        self._model.fit(
            X_tr_sc, y_train,
            eval_set=[(X_ev_sc, y_eval)],
            verbose=verbose,
        )

        # Evaluation
        y_prob = self._model.predict_proba(X_ev_sc)[:, 1]
        y_pred = self._model.predict(X_ev_sc)
        auc    = roc_auc_score(y_eval, y_prob)
        ap     = average_precision_score(y_eval, y_prob)
        report = classification_report(y_eval, y_pred, output_dict=True)

        metrics = {
            "roc_auc":           round(auc, 4),
            "average_precision": round(ap, 4),
            "precision":         round(report.get("1", report.get(1, {})).get("precision", 0), 4),
            "recall":            round(report.get("1", report.get(1, {})).get("recall", 0), 4),
            "f1_score":          round(report.get("1", report.get(1, {})).get("f1-score", 0), 4),
            "n_train":           len(X_train),
            "n_eval":            len(X_eval),
        }
        logger.info("Model training complete: %s", metrics)
        return metrics

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, features: Dict[str, float]) -> float:
        """
        Predict default probability for a single applicant.

        Parameters
        ----------
        features : dict
            Dictionary with keys from FEATURE_SCHEMA. Missing keys default to 0.

        Returns
        -------
        float : default probability in [0.0, 1.0]
        """
        if self._model is None:
            try:
                self.load()
            except (FileNotFoundError, Exception):
                logger.warning("No trained model found — using heuristic fallback.")
                return self._heuristic_score(features)

        df = pd.DataFrame([features])
        df = self._prepare_features(df)

        if self._scaler is not None:
            arr = self._scaler.transform(df)
        else:
            arr = df.values

        prob = float(self._model.predict_proba(arr)[0, 1])
        logger.debug("PD prediction: %.4f", prob)
        return prob

    def score(
        self,
        features: Dict[str, float],
        credit_score: Optional[int] = None,
    ) -> Dict:
        """
        Predict default probability and produce the canonical output dict.

        Parameters
        ----------
        features : dict
            Dictionary with keys from FEATURE_SCHEMA.
        credit_score : int, optional
            The Five-Cs integer credit score (0–100). If omitted, a heuristic
            estimate is derived from features.

        Returns
        -------
        dict matching the spec output:
            {
                "credit_score":        67,
                "default_probability": 0.24,
                "risk_category":       "Medium"
            }
        """
        pd_prob = self.predict_proba(features)

        # Estimate credit score from PD if not supplied
        if credit_score is None:
            credit_score = int(round(max(0.0, min(100.0, (1 - pd_prob) * 100))))

        risk_cat = _pd_to_risk_category(pd_prob)

        return {
            # ── Spec-required keys ────────────────────────────────────────────
            "credit_score":        credit_score,
            "default_probability": round(pd_prob, 4),
            "risk_category":       risk_cat,

            # ── Extended output ───────────────────────────────────────────────
            "pd_pct":              round(pd_prob * 100, 2),
            "model_type":          "xgboost" if self._model else "heuristic",
        }

    def predict_default_probability(self, features: Dict[str, float]) -> float:
        """Alias for predict_proba — explicit name for the spec."""
        return self.predict_proba(features)

    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        """Predict default probabilities for a batch DataFrame."""
        if self._model is None:
            self.load()
        X = self._prepare_features(features_df)
        if self._scaler is not None:
            X = self._scaler.transform(X)
        return self._model.predict_proba(X)[:, 1]

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        """Serialize model to the configured model_path."""
        if self._model is None:
            raise RuntimeError("No model trained — call train() first.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(self.model_path))
        if self._scaler is not None:
            try:
                import joblib
                scaler_path = self.model_path.with_suffix(".scaler.pkl")
                joblib.dump(self._scaler, scaler_path)
            except ImportError:
                logger.warning("joblib not installed — scaler not saved.")
        logger.info("Model saved to %s", self.model_path)

    def load(self) -> None:
        """Load a pre-trained model from the configured model_path."""
        if not _XGB:
            raise ImportError("xgboost is required.")
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        self._model = xgb.XGBClassifier()
        self._model.load_model(str(self.model_path))
        scaler_path = Path(str(self.model_path)).with_suffix(".scaler.pkl")
        if scaler_path.exists():
            try:
                import joblib
                self._scaler = joblib.load(scaler_path)
            except ImportError:
                logger.warning("joblib not installed — scaler not loaded.")
        logger.info("Model loaded from %s", self.model_path)

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importances sorted descending."""
        if self._model is None:
            raise RuntimeError("No model loaded — call train() or load() first.")
        scores = self._model.feature_importances_
        names  = self._feature_names[:len(scores)]
        return (
            pd.DataFrame({"feature": names, "importance": scores})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing features with 0, reorder to FEATURE_SCHEMA."""
        df = df.copy()
        for col in self._feature_names:
            if col not in df.columns:
                df[col] = 0.0
        df = df[self._feature_names]
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        return df

    @staticmethod
    def _heuristic_score(features: Dict[str, float]) -> float:
        """
        Rule-based fallback when no trained ML model is available.

        Approximates default probability using DSCR, D/E, EBITDA margin,
        and litigation risk — the four most predictive credit signals.
        """
        dscr     = max(0.01, features.get("dscr", 1.0) or 1.0)
        de       = features.get("debt_to_equity", 2.0) or 2.0
        ebitda   = features.get("ebitda_margin", 8.0) or 8.0
        lit_risk = features.get("litigation_risk_score", 0.0) or 0.0
        news_neg = max(0.0, -(features.get("news_sentiment_score", 0.0) or 0.0))

        # Each component adds to PD
        dscr_risk   = max(0.0, (1.25 - dscr)  * 0.30)         # max ~0.38
        de_risk     = max(0.0, (de - 3.0)      * 0.04)         # max ~0.28 at DE=10
        ebitda_risk = max(0.0, (5.0 - ebitda)  * 0.01)         # small penalty
        lit_risk_pd = lit_risk / 300.0                          # max ~0.33
        news_risk   = news_neg * 0.10                           # max 0.10

        pd_approx = dscr_risk + de_risk + ebitda_risk + lit_risk_pd + news_risk
        return min(round(pd_approx, 4), 1.0)
