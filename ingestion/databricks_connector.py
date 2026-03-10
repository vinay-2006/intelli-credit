"""
ingestion/databricks_connector.py
==================================
Databricks / Multi-Source Data Lake Integration for Intelli-Credit

In a production Databricks deployment, this module connects to Unity Catalog
tables (Bronze → Silver → Gold medallion architecture) to load:
  - GST data from GSTN API lakehouse tables
  - Bank statement transactions from Fintech partner feeds
  - MCA filings from Sparks-processed company master tables
  - ITR data from Income Tax portal feeds
  - Credit bureau data (CIBIL Commercial / Experian)

For the hackathon prototype, this module provides:
  1. A Databricks connection class with real SDK bindings (if databricks-sdk installed)
  2. A realistic simulation mode that returns plausible DataFrame data
  3. A toggle between real and simulated mode via settings

Usage
-----
    connector = DatabricksConnector()

    # Load data (real or simulated)
    gst_data    = connector.load_gst(gstin="27AAACT2727Q1ZW", fy="2023-24")
    bank_data   = connector.load_bank_statements(account_no="001234567890")
    mca_data    = connector.load_mca_filings(cin="U12345MH2010PTC210000")
    itr_data    = connector.load_itr(pan="AABCA1234M", ay="2023-24")
    cibil_data  = connector.load_cibil(company_name="Acme Industries")

Architecture
------------
    Databricks Workspace
    │
    ├── Bronze Layer: raw ingested data (PDFs, JSON, CSV from APIs)
    ├── Silver Layer: cleaned, standardised, deduplicated
    └── Gold Layer:  feature-level tables for ML and scoring

    DatabricksConnector → DeltaTable / Spark SQL → pandas DataFrame
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Connection Config ─────────────────────────────────────────────────────────

@dataclass
class DatabricksConfig:
    workspace_url: str = ""
    access_token:  str = ""
    catalog:       str = "intelli_credit"
    schema:        str = "gold"
    simulate:      bool = True   # Set False in production with real credentials


# ── Connector ─────────────────────────────────────────────────────────────────

class DatabricksConnector:
    """
    Multi-source data lake connector.

    In simulation mode (default), returns realistic synthetic DataFrames
    that match the expected schema from real data sources.
    In production mode, connects to Databricks via REST API or SDK.
    """

    def __init__(self, config: Optional[DatabricksConfig] = None) -> None:
        self.config = config or self._load_from_settings()
        self._client = None

        if not self.config.simulate:
            self._init_real_client()

        logger.info(
            "DatabricksConnector initialised | simulate=%s | workspace=%s",
            self.config.simulate,
            self.config.workspace_url or "(local mode)",
        )

    @staticmethod
    def _load_from_settings() -> DatabricksConfig:
        try:
            from config.settings import settings
            return DatabricksConfig(
                workspace_url=getattr(settings, "databricks_workspace_url", ""),
                access_token=getattr(settings, "databricks_access_token", ""),
                simulate=not bool(getattr(settings, "databricks_workspace_url", "")),
            )
        except Exception:
            return DatabricksConfig(simulate=True)

    def _init_real_client(self) -> None:
        try:
            from databricks.sdk import WorkspaceClient   # type: ignore[import]
            self._client = WorkspaceClient(
                host=self.config.workspace_url,
                token=self.config.access_token,
            )
            logger.info("Databricks SDK client connected to %s", self.config.workspace_url)
        except ImportError:
            logger.warning(
                "databricks-sdk not installed; falling back to simulation. "
                "Install with: pip install databricks-sdk"
            )
            self.config.simulate = True

    # ── Public loaders ────────────────────────────────────────────────────────

    def load_gst(self, gstin: str, fy: str = "2023-24") -> Dict[str, pd.DataFrame]:
        """Load GSTR-2A and GSTR-3B data for a GSTIN."""
        if self.config.simulate:
            return self._simulate_gst(gstin, fy)
        return self._query_table("gst_returns", {"gstin": gstin, "fy": fy})

    def load_bank_statements(
        self,
        account_no: str = "",
        months: int = 12,
    ) -> pd.DataFrame:
        """Load bank transaction feed."""
        if self.config.simulate:
            return self._simulate_bank(months)
        return self._query_table("bank_statements", {"account_no": account_no})

    def load_mca_filings(self, cin: str) -> Dict[str, Any]:
        """Load MCA ROC filings and director data."""
        if self.config.simulate:
            return self._simulate_mca(cin)
        return self._query_table("mca_filings", {"cin": cin})

    def load_itr(self, pan: str, ay: str = "2023-24") -> Dict[str, Any]:
        """Load ITR data from tax portal feed."""
        if self.config.simulate:
            return self._simulate_itr(pan, ay)
        return self._query_table("itr_data", {"pan": pan, "ay": ay})

    def load_cibil(self, company_name: str) -> Dict[str, Any]:
        """Load CIBIL Commercial score and credit history."""
        if self.config.simulate:
            return self._simulate_cibil(company_name)
        return self._query_table("cibil_reports", {"company_name": company_name})

    def get_connection_status(self) -> Dict[str, Any]:
        """Check if Databricks workspace is reachable."""
        if self.config.simulate:
            return {
                "connected": False,
                "mode": "simulation",
                "message": "Running in simulation mode. Set DATABRICKS_WORKSPACE_URL to connect.",
                "workspace_url": "",
            }
        try:
            assert self._client is not None
            clusters = self._client.clusters.list()
            return {
                "connected": True,
                "mode": "production",
                "message": "Connected to Databricks workspace.",
                "workspace_url": self.config.workspace_url,
                "cluster_count": len(list(clusters)),
            }
        except Exception as e:
            return {"connected": False, "mode": "error", "message": str(e)}

    # ── Simulation helpers ────────────────────────────────────────────────────

    @staticmethod
    def _simulate_gst(gstin: str, fy: str) -> Dict[str, pd.DataFrame]:
        """Generate realistic synthetic GSTR-2A and GSTR-3B data."""
        rng = np.random.RandomState(abs(hash(gstin)) % 2**31)
        n_invoices = rng.randint(50, 200)
        base_txn = rng.uniform(50_000, 5_00_000)

        gstr2a = pd.DataFrame({
            "supplier_gstin":  [f"27{''.join([str(rng.randint(0,9)) for _ in range(9)])}Z{chr(rng.randint(65,91))}" for _ in range(n_invoices)],
            "invoice_number":  [f"INV{rng.randint(1000,9999)}" for _ in range(n_invoices)],
            "invoice_date":    pd.date_range("2023-04-01", periods=n_invoices, freq="2D"),
            "taxable_value":   (rng.uniform(0.5, 2.0, n_invoices) * base_txn).round(-3),
            "igst":            (rng.uniform(0.5, 2.0, n_invoices) * base_txn * 0.18).round(-2),
            "cgst":            np.zeros(n_invoices),
            "sgst":            np.zeros(n_invoices),
            "invoice_value":   (rng.uniform(0.5, 2.0, n_invoices) * base_txn * 1.18).round(-3),
        })

        gstr3b = pd.DataFrame({
            "period":               [f"2023-{m:02d}" for m in range(4, 4 + 12)],
            "outward_taxable_value": (rng.uniform(0.8, 1.2, 12) * base_txn * 4).round(-3),
            "itc_igst":              (rng.uniform(0.8, 1.2, 12) * base_txn * 0.18 * 2).round(-2),
            "itc_cgst":              np.zeros(12),
            "itc_sgst":              np.zeros(12),
            "net_tax_payable":       (rng.uniform(0.5, 1.5, 12) * 50_000).round(-3),
        })

        logger.info("Simulated GST for GSTIN=%s: %d GSTR-2A invoices", gstin, n_invoices)
        return {"gstr2a": gstr2a, "gstr3b": gstr3b}

    @staticmethod
    def _simulate_bank(months: int) -> pd.DataFrame:
        """Generate realistic bank transaction DataFrame."""
        rng = np.random.RandomState(42)
        rows = []
        current_date = date(2023, 4, 1)

        for _ in range(months * 30):
            txn_type = rng.choice(
                ["CR", "DR", "CR", "CR", "DR", "NACH", "RTN"],
                p=[0.35, 0.30, 0.10, 0.05, 0.10, 0.05, 0.05],
            )
            amount = abs(float(rng.normal(0, 1)) * 50_000 + 2_00_000)
            rows.append({
                "date":          current_date,
                "description":   f"{'CREDIT' if txn_type == 'CR' else txn_type} TXN",
                "amount":        round(amount, 2),
                "type":          txn_type,
                "balance":       round(abs(float(rng.normal(0, 1) * 5_00_000 + 20_00_000)), 2),
            })
            current_date += timedelta(days=rng.randint(1, 3))

        return pd.DataFrame(rows)

    @staticmethod
    def _simulate_mca(cin: str) -> Dict[str, Any]:
        rng = np.random.RandomState(abs(hash(cin)) % 2**31)
        return {
            "cin":               cin,
            "company_name":      "Acme Industries Pvt Ltd",
            "incorporation_date":"2010-06-15",
            "registered_office": "Mumbai, Maharashtra",
            "authorized_capital": rng.randint(10, 100) * 1_00_000,
            "paid_up_capital":    rng.randint(5, 50) * 1_00_000,
            "filing_status":      rng.choice(["compliant", "defaulter", "compliant", "compliant"]),
            "last_agm_date":     "2023-09-30",
            "directors": [
                {"din": "00001234", "name": "Rajesh Kumar", "since": "2010-06-15", "designation": "MD"},
                {"din": "00005678", "name": "Priya Sharma", "since": "2015-01-01", "designation": "CFO"},
            ],
            "charges": [
                {"charge_id": "CHG001", "holder": "Bank of India", "amount": rng.randint(1,5)*1e7, "status": "open"},
            ],
        }

    @staticmethod
    def _simulate_itr(pan: str, ay: str) -> Dict[str, Any]:
        rng = np.random.RandomState(abs(hash(pan + ay)) % 2**31)
        gti = rng.randint(50, 200) * 1e6
        return {
            "pan":                 pan,
            "assessment_year":     ay,
            "gross_total_income":  gti,
            "net_taxable_income":  gti * rng.uniform(0.85, 0.95),
            "total_tax_payable":   gti * rng.uniform(0.22, 0.28),
            "tds_credit":          gti * rng.uniform(0.10, 0.15),
            "advance_tax_paid":    gti * rng.uniform(0.08, 0.12),
            "turnover_reported":   gti * rng.uniform(1.1, 1.3),
            "effective_tax_rate":  rng.uniform(22, 28),
        }

    @staticmethod
    def _simulate_cibil(company_name: str) -> Dict[str, Any]:
        rng = np.random.RandomState(abs(hash(company_name)) % 2**31)
        score = rng.randint(600, 850)
        return {
            "company_name":        company_name,
            "cibil_score":         score,
            "rank":                rng.choice(["1", "2", "3", "4", "5"]),
            "credit_rating":       f"A{'A' if score > 750 else '+' if score > 700 else ''}",
            "total_exposure":      rng.randint(1, 10) * 1e7,
            "overdue_amount":      rng.randint(0, 2) * 1e6,
            "dpd_history":         rng.choice(["clean", "clean", "30dpd x2", "clean"]),
            "active_loans":        rng.randint(1, 5),
            "report_date":         "2024-01-15",
        }

    def _query_table(self, table: str, filters: Dict[str, str]) -> Any:
        """Execute a Spark SQL query against the Gold layer table."""
        if self._client is None:
            raise RuntimeError("Databricks client not initialised")
        filter_clause = " AND ".join(f"{k} = '{v}'" for k, v in filters.items())
        sql = f"SELECT * FROM {self.config.catalog}.{self.config.schema}.{table} WHERE {filter_clause} LIMIT 1000"
        logger.info("Databricks SQL: %s", sql)
        result = self._client.statement_execution.execute_statement(
            warehouse_id="auto",
            statement=sql,
            catalog=self.config.catalog,
            schema=self.config.schema,
        )
        # Convert result to DataFrame
        cols = [col.name for col in result.manifest.schema.columns]
        rows = [list(r.values) for r in result.result.data_array] if result.result else []
        return pd.DataFrame(rows, columns=cols)
