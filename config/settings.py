"""
config/settings.py
==================
Centralised configuration for Intelli-Credit.

Uses Pydantic-Settings to load every value from environment variables
(or a .env file placed at the project root).  All secret keys **must**
be stored in .env — never hard-code credentials in source.

Usage
-----
    from config.settings import settings
    api_key = settings.openai_api_key
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Project root (parent of config/) ────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """
    All tuneable knobs for the application.
    Values are read from environment variables or from a .env file.
    """

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",           # silently ignore unknown env vars
    )

    # ── Application ───────────────────────────────────────────────────────────
    app_name: str = Field(default="Intelli-Credit", description="Application display name")
    app_version: str = Field(default="1.0.0")
    debug: bool = Field(default=False, description="Enable verbose debug logging")
    log_level: str = Field(default="INFO")

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir: Path = Field(default=BASE_DIR / "data")
    model_dir: Path = Field(default=BASE_DIR / "models")
    report_output_dir: Path = Field(default=BASE_DIR / "reports_output")
    cam_template_path: Path = Field(
        default=BASE_DIR / "reporting" / "templates" / "cam_template.html"
    )

    # ── LLM / AI ─────────────────────────────────────────────────────────────
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI model name")
    gemini_api_key: Optional[str] = Field(default=None, description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-1.5-flash")

    # ── External Research APIs ────────────────────────────────────────────────
    news_api_key: Optional[str] = Field(default=None, description="NewsAPI.org key")
    mca_api_key: Optional[str] = Field(default=None, description="MCA21 API key (if available)")
    ecourt_api_key: Optional[str] = Field(default=None, description="eCourts API key")
    google_search_api_key: Optional[str] = Field(default=None)
    google_cse_id: Optional[str] = Field(default=None, description="Custom Search Engine ID")

    # ── Scoring Thresholds ────────────────────────────────────────────────────
    # Credit score bands (0–100 internal scale)
    score_excellent: float = Field(default=80.0)
    score_good: float = Field(default=65.0)
    score_fair: float = Field(default=50.0)
    # Below fair → Reject

    # DSCR minimum acceptable threshold
    dscr_min: float = Field(default=1.25)
    # Debt-to-Equity maximum
    de_ratio_max: float = Field(default=3.0)

    # ── ML Model ─────────────────────────────────────────────────────────────
    xgboost_model_path: Path = Field(
        default=BASE_DIR / "models" / "xgb_credit_model.json"
    )
    shap_background_samples: int = Field(default=100)

    # ── GST Reconciliation ────────────────────────────────────────────────────
    gst_tolerance_pct: float = Field(
        default=5.0,
        description="Acceptable % variance between GSTR-2A and GSTR-3B",
    )

    # ── PDF Ingestion ─────────────────────────────────────────────────────────
    ocr_language: str = Field(default="eng", description="Tesseract language code")
    pdf_dpi: int = Field(default=300, description="DPI for PDF → image conversion")

    # ── HTTP / Timeouts ───────────────────────────────────────────────────────
    request_timeout_seconds: int = Field(default=30)
    max_retries: int = Field(default=3)

    # ── Databricks Integration ────────────────────────────────────────────────
    databricks_workspace_url: Optional[str] = Field(
        default=None,
        description="Databricks workspace URL e.g. https://adb-xxx.azuredatabricks.net",
    )
    databricks_access_token: Optional[str] = Field(
        default=None,
        description="Personal access token for Databricks REST API",
    )
    databricks_catalog: str = Field(default="intelli_credit")
    databricks_schema: str = Field(default="gold")

    # ── Loan Pricing ─────────────────────────────────────────────────────────
    base_lending_rate_pct: float = Field(
        default=9.5,
        description="Benchmark lending rate (Repo-linked) for pricing",
    )
    max_loan_tenor_months: int = Field(default=84, description="Maximum loan tenor in months")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    def ensure_directories(self) -> None:
        """Create output directories if they don't exist yet."""
        for path in (self.data_dir, self.model_dir, self.report_output_dir):
            path.mkdir(parents=True, exist_ok=True)


# Singleton – import this object everywhere in the codebase
settings = Settings()
settings.ensure_directories()
