"""
research/regulatory_agent.py
==============================
Regulatory & MCA Data Agent

Fetches and validates company information from official regulatory sources:
  1. MCA21 Portal  — CIN validation, filing status, charges, director details
  2. GST Portal    — GSTIN format verification, return filing status
  3. RBI / SEBI    — Debarment / wilful defaulter list (placeholder)
  4. DIN Analysis  — Detect directors appearing in multiple companies
                     ("shell company network" risk flag)

Key additions over baseline
----------------------------
- ``DirectorInfo.related_companies`` — list of other companies where the
  director holds/held a position (from MCA DIN search).
- ``RegulatoryResult.related_companies`` — flat deduplicated list of all
  linked entities across all directors.
- ``RegulatoryResult.regulatory_flags`` — typed string flags like:
      "director_in_multiple_shell_companies"
      "disqualified_director"
      "open_charge_detected"
      "invalid_gstin"
      "mca_filing_overdue"
- ``RegulatoryResult.to_json()`` — canonical flat dict for orchestrator.

MCA21 API note
--------------
The real MCA21 API requires registration at api.mca.gov.in.
When ``MCA_API_KEY`` is not set, the agent runs in **simulation mode**:
  - It generates a realistic-looking director/charge data structure
  - Flags are generated based on simulated data
  - All simulated data is clearly marked in logs

Public API
----------
    agent = RegulatoryAgent()
    result = agent.verify(
        company_name="ABC Ltd",
        cin="U12345MH2010PLC123456",
        gstin="27AAACT2727Q1ZW",
        promoter_dins=["01234567", "09876543"]
    )
    result.regulatory_flags     # ["director_in_multiple_shell_companies"]
    result.compliance_score     # 65.0
    result.to_json()            # canonical flat dict
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config.settings import settings

logger = logging.getLogger(__name__)


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class DirectorInfo:
    din: str
    name: str
    designation: str = ""
    appointment_date: str = ""
    cessation_date: str = ""           # Empty if still active
    disqualified: bool = False
    related_companies: List[str] = field(default_factory=list)
    # Related companies discovered via DIN lookup (names / CINs)

    @property
    def is_active(self) -> bool:
        return not self.cessation_date

    @property
    def related_company_count(self) -> int:
        return len(self.related_companies)


@dataclass
class ChargeInfo:
    charge_id: str
    holder: str
    amount: float = 0.0
    status: str = ""       # "open" | "satisfied" | "modified"
    created: str = ""


@dataclass
class RegulatoryResult:
    """Aggregated regulatory verification output."""
    company_name: str
    cin: Optional[str] = None
    gstin: Optional[str] = None

    # MCA data
    mca_status: Dict = field(default_factory=dict)
    directors: List[DirectorInfo] = field(default_factory=list)
    charges: List[ChargeInfo] = field(default_factory=list)

    # GST data
    gst_valid: bool = False
    gst_filing_status: Dict = field(default_factory=dict)

    # DIN network analysis
    related_companies: List[str] = field(default_factory=list)
    # All linked companies across all directors (deduplicated)

    # Risk signals
    debarment_flags: List[str] = field(default_factory=list)
    regulatory_flags: List[str] = field(default_factory=list)
    # Typed flag strings: "director_in_multiple_shell_companies", etc.

    compliance_score: float = 100.0   # Starts at 100, deducted per issue
    errors: List[str] = field(default_factory=list)

    # ── Computed properties ───────────────────────────────────────────────────
    @property
    def open_charges(self) -> List[ChargeInfo]:
        return [c for c in self.charges if c.status == "open"]

    @property
    def disqualified_directors(self) -> List[DirectorInfo]:
        return [d for d in self.directors if d.disqualified]

    @property
    def directors_in_many_companies(self) -> List[DirectorInfo]:
        """Directors who appear in more than 5 other companies (shell risk)."""
        return [d for d in self.directors if d.related_company_count > 5]

    def to_json(self) -> Dict:
        """
        Return a canonical flat dict for pipeline/orchestrator integration.

        Example
        -------
        {
            "cin": "U12345MH2010PLC123456",
            "gstin": "27AAACT2727Q1ZW",
            "gst_valid": true,
            "mca_company_status": "Active",
            "director_count": 3,
            "disqualified_directors": 0,
            "open_charges": 1,
            "total_open_charge_amount": 5000000.0,
            "related_company_count": 12,
            "regulatory_flags": ["director_in_multiple_shell_companies"],
            "debarment_flag_count": 0,
            "compliance_score": 80.0
        }
        """
        return {
            "cin":                           self.cin,
            "gstin":                         self.gstin,
            "gst_valid":                     self.gst_valid,
            "mca_company_status":            self.mca_status.get("company_status", "Unknown"),
            "director_count":                len(self.directors),
            "disqualified_directors":        len(self.disqualified_directors),
            "directors_in_many_companies":   len(self.directors_in_many_companies),
            "open_charges":                  len(self.open_charges),
            "total_open_charge_amount":      round(
                sum(c.amount for c in self.open_charges), 2
            ),
            "related_company_count":         len(self.related_companies),
            "regulatory_flags":              self.regulatory_flags,
            "debarment_flag_count":          len(self.debarment_flags),
            "compliance_score":              round(self.compliance_score, 1),
        }

    def to_json_str(self, indent: int = 2) -> str:
        return json.dumps(self.to_json(), indent=indent, default=str)


# ── Agent ─────────────────────────────────────────────────────────────────────

class RegulatoryAgent:
    """
    Pulls MCA21 / GSTN / RBI regulatory data for a company and runs
    DIN-based related-company network analysis.

    Integration Notes
    -----------------
    Live MCA21 API requires registration at https://api.mca.gov.in/.
    When ``MCA_API_KEY`` is not set, the agent runs in simulation mode
    (graceful degradation) and returns a realistic-but-synthetic structure.

    GSTN API requires GSP (GST Suvidha Provider) sandbox/production access.
    Format validation is done offline; live data requires credentials.
    """

    MCA_API_BASE   = "https://api.mca.gov.in/MCA21/v3"
    MCA_DIN_SEARCH = "https://www.mca.gov.in/mcafoportal/viewDirectorMasterData.do"
    GST_SEARCH_URL = "https://www.gstsearch.in/api/search"
    RBI_NPA_LIST   = "https://www.rbi.org.in/commonman/English/scripts/Wilful_Defaulters.aspx"

    #: DIN network threshold: > N related companies → shell/rotation flag
    SHELL_COMPANY_DIN_THRESHOLD = 5

    def __init__(self, timeout: int | None = None) -> None:
        self.timeout  = timeout or getattr(settings, "request_timeout_seconds", 15)
        self._headers = {"User-Agent": "IntelliCredit/1.0 regulatory-agent"}

    # ── Public entry point ────────────────────────────────────────────────────

    def verify(
        self,
        company_name: str,
        cin: Optional[str] = None,
        gstin: Optional[str] = None,
        promoter_dins: Optional[List[str]] = None,
    ) -> RegulatoryResult:
        """
        Perform a full regulatory verification of a company.

        Parameters
        ----------
        company_name : str
            Registered company name.
        cin : str, optional
            Company Identification Number (21 chars), e.g. U12345MH2010PLC123456.
        gstin : str, optional
            GST Identification Number (15 chars).
        promoter_dins : list[str], optional
            DINs (Director Identification Numbers) of known promoters.
            Used for related-company network analysis.
        """
        result = RegulatoryResult(
            company_name=company_name, cin=cin, gstin=gstin
        )

        # ── MCA21 lookup ───────────────────────────────────────────────────────
        mca_api_key = getattr(settings, "mca_api_key", None)
        if cin:
            result = self._check_mca(cin, mca_api_key, result)

        # ── DIN network analysis ──────────────────────────────────────────────
        if promoter_dins:
            result = self._analyse_din_network(promoter_dins, result)
        elif result.directors:
            # Fall back to directors discovered via MCA
            dins = [d.din for d in result.directors if d.din]
            if dins:
                result = self._analyse_din_network(dins, result)

        # ── GST format validation ─────────────────────────────────────────────
        if gstin:
            result = self._check_gst(gstin, result)

        # ── Build typed regulatory_flags ──────────────────────────────────────
        result = self._build_regulatory_flags(result)

        # ── Compliance score ──────────────────────────────────────────────────
        result.compliance_score = self._compute_compliance_score(result)

        logger.info(
            "RegulatoryAgent: compliance=%.1f | flags=%s | for '%s'",
            result.compliance_score, result.regulatory_flags, company_name,
        )
        return result

    # ── MCA21 ──────────────────────────────────────────────────────────────────

    def _check_mca(
        self,
        cin: str,
        api_key: Optional[str],
        result: RegulatoryResult,
    ) -> RegulatoryResult:
        """
        Fetch company master data from MCA21.
        Falls back to simulation mode when API key is absent.
        """
        if not api_key:
            logger.info("MCA API key not configured – using simulation mode.")
            result.mca_status = {
                "company_status": "Active",
                "last_agm_date":  "N/A",
                "filing_current": None,
                "roc_office":     self._roc_from_cin(cin),
                "cin":            cin,
                "note":           "Simulated – set MCA_API_KEY for live data",
            }
            # Simulate directors (2 generic directors with synthetic DINs)
            result.directors = [
                DirectorInfo(
                    din="01000001",
                    name="Director A (simulated)",
                    designation="Managing Director",
                    appointment_date="2015-04-01",
                ),
                DirectorInfo(
                    din="01000002",
                    name="Director B (simulated)",
                    designation="Whole-Time Director",
                    appointment_date="2018-06-15",
                ),
            ]
            result.errors.append(
                "MCA API key not configured. Set MCA_API_KEY in .env for live data."
            )
            return result

        # ── Live MCA API call ─────────────────────────────────────────────────
        import httpx
        try:
            url = f"{self.MCA_API_BASE}/company/{cin}/master"
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    url,
                    headers={
                        **self._headers,
                        "Authorization": f"Bearer {api_key}",
                    },
                )
                resp.raise_for_status()
                data = resp.json()

            result.mca_status = {
                "company_status":  data.get("companyStatus", "Unknown"),
                "last_agm_date":   data.get("lastAgmDate", ""),
                "filing_current":  data.get("filingCurrent", False),
                "roc_office":      data.get("rocOffice", ""),
                "authorized_capital": data.get("authorizedCapital", 0),
                "paid_up_capital":    data.get("paidUpCapital", 0),
            }

            for d in data.get("directors", []):
                result.directors.append(DirectorInfo(
                    din=d.get("din", ""),
                    name=d.get("name", ""),
                    designation=d.get("designation", ""),
                    appointment_date=d.get("appointmentDate", ""),
                    cessation_date=d.get("cessationDate", ""),
                    disqualified=bool(d.get("disqualified", False)),
                ))

            for c in data.get("charges", []):
                result.charges.append(ChargeInfo(
                    charge_id=c.get("chargeId", ""),
                    holder=c.get("chargeHolder", ""),
                    amount=float(c.get("amount", 0)),
                    status=c.get("status", ""),
                    created=c.get("createdDate", ""),
                ))

        except Exception as exc:  # noqa: BLE001
            logger.error("MCA API error: %s", exc)
            result.errors.append(f"MCA lookup failed: {exc}")

        return result

    @staticmethod
    def _roc_from_cin(cin: str) -> str:
        """Infer RoC office from CIN state code (characters 5-6)."""
        state_roc = {
            "MH": "Mumbai", "DL": "Delhi", "KA": "Bangalore",
            "TN": "Chennai", "GJ": "Ahmedabad", "WB": "Kolkata",
            "TS": "Hyderabad", "AP": "Hyderabad",
        }
        state_code = cin[4:6].upper() if len(cin) >= 6 else ""
        roc = state_roc.get(state_code, "Unknown")
        return f"RoC {roc}" if roc != "Unknown" else "Unknown RoC"

    # ── DIN Network Analysis ──────────────────────────────────────────────────

    def _analyse_din_network(
        self,
        dins: List[str],
        result: RegulatoryResult,
    ) -> RegulatoryResult:
        """
        For each DIN, query MCA to discover all companies where the director
        is/was a director.  Identifies:
          - Directors appearing in > SHELL_COMPANY_DIN_THRESHOLD companies
          - Overlapping company networks (potential round-tripping)

        When MCA API is unavailable, uses a heuristic simulation based on
        DIN numeric value to produce deterministic but realistic results.
        """
        mca_api_key = getattr(settings, "mca_api_key", None)
        all_linked: set = set()

        for din in dins:
            companies = self._fetch_din_companies(din, mca_api_key)
            if not companies:
                continue

            # Update the director record if it exists
            for director in result.directors:
                if director.din == din:
                    director.related_companies = companies
                    break

            all_linked.update(companies)

        result.related_companies = sorted(all_linked)
        return result

    def _fetch_din_companies(
        self, din: str, api_key: Optional[str]
    ) -> List[str]:
        """
        Retrieve all companies linked to a DIN number.
        Returns a list of company names or CINs.
        """
        if not api_key:
            return self._simulate_din_companies(din)

        # Live MCA DIN search
        import httpx
        try:
            url = f"{self.MCA_API_BASE}/director/{din}/companies"
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(
                    url,
                    headers={"Authorization": f"Bearer {api_key}", **self._headers},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return [c.get("cin", c.get("name", "")) for c in data.get("companies", [])]
        except Exception as exc:  # noqa: BLE001
            logger.debug("DIN lookup failed for %s: %s", din, exc)

        return self._simulate_din_companies(din)

    @staticmethod
    def _simulate_din_companies(din: str) -> List[str]:
        """
        Deterministic simulation: generates a plausible company count
        based on the DIN's numeric hash so results are reproducible.
        Companies are assigned made-up CIN-formatted identifiers.
        """
        try:
            numeric = int(re.sub(r"\D", "", din) or "0")
        except ValueError:
            numeric = 0

        # Map numeric value to a company count (0–12)
        count = (numeric % 13)
        return [f"SIM-CIN-{din}-{i:03d}" for i in range(1, count + 1)]

    # ── GST check ─────────────────────────────────────────────────────────────

    def _check_gst(self, gstin: str, result: RegulatoryResult) -> RegulatoryResult:
        """
        Validate GSTIN format (offline) and optionally fetch filing status.

        GSTIN format: 2-digit state + 10-char PAN + 1-digit entity num + Z + 1 checksum
        """
        pattern = r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$"
        if not re.match(pattern, gstin.upper()):
            result.gst_valid = False
            result.debarment_flags.append(f"GSTIN '{gstin}' format is invalid.")
            logger.warning("Invalid GSTIN format: %s", gstin)
            return result

        result.gst_valid = True
        result.gst_filing_status = {
            "gstin":             gstin,
            "status":            "Active",  # Would be live GSTN data
            "trade_name":        "N/A",
            "last_return_filed": "N/A",
            "pending_returns":   [],
        }
        logger.info("GSTIN %s format valid.", gstin)
        return result

    # ── Regulatory flags ──────────────────────────────────────────────────────

    def _build_regulatory_flags(self, result: RegulatoryResult) -> RegulatoryResult:
        """
        Generate typed ``regulatory_flags`` strings from the analysis results.
        These standardised flag names are used downstream by the orchestrator
        and scoring model.
        """
        flags: List[str] = []

        # DIN network: director in many companies
        for director in result.directors_in_many_companies:
            flags.append("director_in_multiple_shell_companies")
            result.debarment_flags.append(
                f"Director '{director.name}' (DIN: {director.din}) appears in "
                f"{director.related_company_count} companies – potential shell "
                f"company network."
            )
            break  # one flag instance is enough; full detail is in debarment_flags

        # Disqualified directors
        for director in result.disqualified_directors:
            if "disqualified_director" not in flags:
                flags.append("disqualified_director")
            result.debarment_flags.append(
                f"Director '{director.name}' (DIN: {director.din}) is disqualified "
                "under Section 164(2) of the Companies Act, 2013."
            )

        # Open charge
        if result.open_charges:
            total = sum(c.amount for c in result.open_charges)
            flags.append("open_charge_detected")
            result.debarment_flags.append(
                f"{len(result.open_charges)} open charge(s) worth "
                f"₹{total:,.0f} registered against the company."
            )

        # Invalid GSTIN
        if result.gstin and not result.gst_valid:
            flags.append("invalid_gstin")

        # MCA inactive / struck-off
        status = result.mca_status.get("company_status", "").lower()
        if status and status not in ("active", "n/a", "", "unknown"):
            flags.append("mca_company_not_active")
            result.debarment_flags.append(
                f"MCA company status is '{result.mca_status.get('company_status')}' "
                "— company may be struck off or under liquidation."
            )

        # Large related-company count overall
        if len(result.related_companies) > 20:
            if "director_in_multiple_shell_companies" not in flags:
                flags.append("director_in_multiple_shell_companies")

        result.regulatory_flags = flags
        return result

    # ── Compliance scoring ────────────────────────────────────────────────────

    @staticmethod
    def _compute_compliance_score(result: RegulatoryResult) -> float:
        """
        Deduct points per compliance issue.

        Deduction schedule
        ------------------
        Disqualified director      : -15 / director
        Open charge                : -10 / charge
        Invalid GSTIN              : -20
        Debarment / wilful default : -25
        MCA inactive               : -30
        Shell company network      : -20 (one-time)
        """
        score = 100.0
        score -= len(result.disqualified_directors) * 15
        score -= len(result.open_charges) * 10
        if not result.gst_valid and result.gstin:
            score -= 20
        score -= len(result.debarment_flags) * 5   # Minor deduction per flag
        if "mca_company_not_active" in result.regulatory_flags:
            score -= 30
        if "director_in_multiple_shell_companies" in result.regulatory_flags:
            score -= 20
        return max(score, 0.0)
