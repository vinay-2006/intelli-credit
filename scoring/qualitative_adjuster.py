"""
scoring/qualitative_adjuster.py
================================
Primary Insight Integration Module

Gives the Credit Officer a portal to enter qualitative field notes such as:
  - Factory visit observations
  - Management interview impressions
  - Collateral inspection notes
  - Channel checks

The AI (LLM or rule-based fallback) parses these notes and returns score
adjustments (deltas) for each of the Five Cs, plus a structured risk digest.

Architecture
------------
1. Rule-based extractor (always available, no API key needed)
   - Keyword pattern matching on ~50 signal phrases
   - Maps each detected signal to a (C-component, delta, severity)

2. LLM enhancer (optional, requires OPENAI_API_KEY or GEMINI_API_KEY)
   - Sends the raw notes to GPT-4o-mini or Gemini Flash
   - Receives structured JSON: { "adjustments": [...], "summary": "..." }
   - Merges with rule-based output

Public API
----------
    adjuster = QualitativeAdjuster()
    result   = adjuster.process(notes_text, company_name="Acme Industries")

    result.score_deltas          -> dict[str, float]  e.g. {"character": +5, "capacity": -8}
    result.risk_signals          -> list[RiskSignal]
    result.llm_summary           -> str
    result.adjusted_five_cs(base_scores) -> dict[str, float]
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ── Signal library ────────────────────────────────────────────────────────────
# Format: (regex_pattern, five_c_component, delta, severity, description_template)
# Components: character | capacity | capital | collateral | conditions

_SIGNALS: List[Tuple[str, str, float, str, str]] = [
    # ---- POSITIVE CHARACTER ------------------------------------------------
    (r"promoter[s]?\s+(is|are|appears?)\s+(transparent|honest|forthcoming)",
     "character", +5.0, "low", "Promoter transparency noted"),
    (r"management\s+(is|appears?|seems?)\s+(cooperative|experience[d]?|professional)",
     "character", +4.0, "low", "Strong management quality"),
    (r"track\s+record\s+(is\s+)?(good|strong|excellent|clean)",
     "character", +5.0, "low", "Good promoter track record"),
    (r"no\s+previous\s+default[s]?",
     "character", +3.0, "low", "No prior defaults"),

    # ---- NEGATIVE CHARACTER ------------------------------------------------
    (r"promoter[s]?\s+(seems?|appear[s]?)\s+(evasive|uncooperative|dishonest|deflect)",
     "character", -8.0, "high", "Evasive/uncooperative promoter"),
    (r"reluctan[ct]\s+to\s+(share|disclose|provide)",
     "character", -6.0, "high", "Reluctance to disclose information"),
    (r"(previous|prior|past)\s+(default|npa|fraud)",
     "character", -10.0, "critical", "History of default or fraud"),
    (r"multiple\s+(properties?|assets?)\s+(pledged|mortgaged)\s+(elsewhere|with other)",
     "character", -5.0, "medium", "Assets already pledged elsewhere"),
    (r"ownership\s+(opaque|unclear|complex\s+structure)",
     "character", -6.0, "high", "Opaque ownership structure"),

    # ---- POSITIVE CAPACITY -------------------------------------------------
    (r"factor[y|ies]\s+(is|are|was|were)\s+(operating|running)\s+(at\s+)?(full|high|near.?full)\s+capacity",
     "capacity", +8.0, "low", "Factory running at full/high capacity"),
    (r"order.?book\s+(is\s+)?(healthy|strong|full|robust)",
     "capacity", +6.0, "low", "Strong order book"),
    (r"(revenue|sales|turnover)\s+(growing|increased|up)\s+(\d+)",
     "capacity", +5.0, "low", "Revenue growth trend positive"),
    (r"expansion\s+(plan[s]?|project[s]?)\s+(on.?track|progressing|completed)",
     "capacity", +4.0, "low", "Expansion plans on track"),

    # ---- NEGATIVE CAPACITY -------------------------------------------------
    (r"factor[y|ies]?\s+(is|are|was|were|found)?\s+(operating|running|working)?\s+at\s+(\d+)\s*%\s+capacity",
     "capacity", -7.0, "high", "Factory operating below capacity"),
    (r"(demand|order[s]?)\s+(drop|decline|fell|slump)",
     "capacity", -6.0, "high", "Demand/order decline noted"),
    (r"key\s+(customer|client|buyer)\s+(lost|left|terminated)",
     "capacity", -8.0, "high", "Key customer lost"),
    (r"(labour|labor|worker)\s+(strike|unrest|shortage)",
     "capacity", -5.0, "medium", "Labour issues noted"),
    (r"(inventory|stock)\s+(pile.?up|accumulation|excess)",
     "capacity", -4.0, "medium", "Inventory buildup detected"),

    # ---- POSITIVE CAPITAL --------------------------------------------------
    (r"promoter[s]?\s+(injected|infused|invested)\s+additional\s+capital",
     "capital", +6.0, "low", "Promoter capital injection"),
    (r"own\s+(contribution|equity|funds)\s+(is\s+)?(25|30|40|50)\s*%",
     "capital", +4.0, "low", "Adequate promoter contribution"),

    # ---- NEGATIVE CAPITAL --------------------------------------------------
    (r"(highly|over)\s+(leverage[d]?|indebted|borrowed)",
     "capital", -7.0, "high", "Overleveraged balance sheet"),
    (r"promoter\s+(unable|struggling)\s+to\s+(bring|arrange|provide)\s+(margin|equity|funds)",
     "capital", -8.0, "high", "Promoter unable to provide margin"),

    # ---- POSITIVE COLLATERAL -----------------------------------------------
    (r"(property|land|asset[s]?)\s+(is\s+)?(in\s+)?(good|excellent|prime)\s+(condition|location)",
     "collateral", +5.0, "low", "Good collateral condition/location"),
    (r"(valuation|value)\s+(is\s+)?(higher|above|exceeds)\s+(book|expected)",
     "collateral", +4.0, "low", "Collateral value above book value"),
    (r"(title|ownership)\s+(clear|undisputed|free\s+and\s+clear)",
     "collateral", +4.0, "low", "Clear title on collateral"),

    # ---- NEGATIVE COLLATERAL -----------------------------------------------
    (r"(property|collateral|asset[s]?)\s+(already|previously)\s+(pledge[d]?|mortgage[d]?|charge[d]?)",
     "collateral", -8.0, "high", "Collateral already encumbered"),
    (r"(valuation|value)\s+(dispute[d]?|question[ed]?|inflated)",
     "collateral", -7.0, "high", "Collateral valuation disputed"),
    (r"(title|ownership)\s+(dispute|unclear|litigation|encumbere)",
     "collateral", -9.0, "critical", "Title dispute on collateral"),
    (r"(asset[s]?|equipment)\s+(old|ageing|obsolete|worn\s+out|dilapidated)",
     "collateral", -5.0, "medium", "Assets old or dilapidated"),

    # ---- POSITIVE CONDITIONS -----------------------------------------------
    (r"(sector|industry)\s+(tail.?wind|growing|boom|favourable|recovering)",
     "conditions", +5.0, "low", "Favourable sector conditions"),
    (r"(export|government|tender)\s+(order[s]?|contract[s]?)\s+(received|secured|in\s+hand)",
     "conditions", +6.0, "low", "Export or government orders in hand"),

    # ---- NEGATIVE CONDITIONS -----------------------------------------------
    (r"(sector|industry)\s+(head.?wind|downturn|declining|under\s+pressure|crisis)",
     "conditions", -6.0, "high", "Sector under stress"),
    (r"(rbi|sebi|gst|mca|customs)\s+(notice|inquiry|raid|investigation|action)",
     "conditions", -8.0, "critical", "Regulatory action/inquiry"),
    (r"(gst|tax)\s+(demand|notice|arrest)",
     "conditions", -9.0, "critical", "Tax demand or GST notice"),
    (r"(imports|chinese|cheap)\s+(competition|alternative|substitute)",
     "conditions", -5.0, "medium", "Import competition pressure"),
]


@dataclass
class RiskSignal:
    """A single qualitative risk/positive signal extracted from notes."""
    component:   str    # Five C component
    delta:       float  # Score adjustment (+/-)
    severity:    str    # low | medium | high | critical
    description: str
    matched_text: str


@dataclass
class QualitativeResult:
    """Output from QualitativeAdjuster.process()."""
    raw_notes:        str
    risk_signals:     List[RiskSignal] = field(default_factory=list)
    score_deltas:     Dict[str, float] = field(default_factory=dict)
    llm_summary:      str = ""
    llm_used:         bool = False
    signal_count:     int = 0

    def adjusted_five_cs(self, base_scores: Dict[str, float]) -> Dict[str, float]:
        """Apply deltas to base Five Cs scores, clamping to [0, 100]."""
        result: Dict[str, float] = {}
        for c, base in base_scores.items():
            delta = self.score_deltas.get(c, 0.0)
            result[c] = max(0.0, min(100.0, base + delta))
        return result

    def to_json(self) -> Dict[str, Any]:
        return {
            "score_deltas":   self.score_deltas,
            "llm_summary":    self.llm_summary,
            "llm_used":       self.llm_used,
            "signal_count":   self.signal_count,
            "risk_signals": [
                {
                    "component":   s.component,
                    "delta":       s.delta,
                    "severity":    s.severity,
                    "description": s.description,
                }
                for s in self.risk_signals
            ],
        }


# ── Adjuster class ────────────────────────────────────────────────────────────

class QualitativeAdjuster:
    """
    Parses credit officer qualitative notes into Five Cs score adjustments.

    Always runs the rule-based extractor.  If an LLM key is available in
    settings, also calls the LLM for richer semantic parsing and merges the
    results.
    """

    # Maximum absolute delta per component (prevents runaway adjustments)
    _MAX_DELTA: float = 20.0

    def __init__(self) -> None:
        self._compiled = [
            (re.compile(pat, re.IGNORECASE), comp, delta, sev, desc)
            for pat, comp, delta, sev, desc in _SIGNALS
        ]

    # ── Public API ────────────────────────────────────────────────────────────

    def process(
        self,
        notes: str,
        company_name: str = "",
    ) -> QualitativeResult:
        """
        Parse qualitative notes and return score deltas + structured signals.

        Parameters
        ----------
        notes : str
            Free-form text from the credit officer (factory visit, mgmt DD, etc.)
        company_name : str
            Used to personalise LLM prompts (optional).

        Returns
        -------
        QualitativeResult
        """
        if not notes or not notes.strip():
            return QualitativeResult(raw_notes="", llm_summary="No qualitative notes provided.")

        result = QualitativeResult(raw_notes=notes)

        # ── Stage 1: Rule-based extraction ───────────────────────────────────
        result = self._rule_based_extract(notes, result)

        # ── Stage 2: LLM enhancement (optional) ──────────────────────────────
        try:
            result = self._llm_enhance(notes, company_name, result)
        except Exception as exc:
            logger.warning("LLM enhancement failed, using rule-based only: %s", exc)
            if not result.llm_summary:
                result.llm_summary = self._build_fallback_summary(result)

        result.signal_count = len(result.risk_signals)
        logger.info(
            "QualitativeAdjuster: %d signals, deltas=%s",
            result.signal_count,
            result.score_deltas,
        )
        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _rule_based_extract(
        self, notes: str, result: QualitativeResult
    ) -> QualitativeResult:
        """Apply regex patterns to extract signals."""
        raw_deltas: Dict[str, float] = {}

        for pattern, component, delta, severity, description in self._compiled:
            match = pattern.search(notes)
            if match:
                signal = RiskSignal(
                    component=component,
                    delta=delta,
                    severity=severity,
                    description=description,
                    matched_text=match.group(0),
                )
                result.risk_signals.append(signal)
                raw_deltas[component] = raw_deltas.get(component, 0.0) + delta

        # Clamp each component delta to ±MAX_DELTA
        result.score_deltas = {
            c: max(-self._MAX_DELTA, min(self._MAX_DELTA, v))
            for c, v in raw_deltas.items()
        }
        return result

    def _llm_enhance(
        self, notes: str, company_name: str, result: QualitativeResult
    ) -> QualitativeResult:
        """Try OpenAI then Gemini for richer semantic parsing."""
        from config.settings import settings

        # --- Try OpenAI -------------------------------------------------------
        if settings.openai_api_key:
            try:
                import openai
                client = openai.OpenAI(api_key=settings.openai_api_key)
                response = client.chat.completions.create(
                    model=settings.openai_model,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user",   "content": _build_user_prompt(notes, company_name)},
                    ],
                    temperature=0.1,
                    max_tokens=800,
                    timeout=20,
                )
                raw = response.choices[0].message.content or ""
                return self._merge_llm_response(raw, result)
            except Exception as e:
                logger.debug("OpenAI call failed: %s", e)

        # --- Try Gemini -------------------------------------------------------
        if settings.gemini_api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=settings.gemini_api_key)
                model = genai.GenerativeModel(settings.gemini_model)
                response = model.generate_content(
                    f"{_SYSTEM_PROMPT}\n\n{_build_user_prompt(notes, company_name)}"
                )
                return self._merge_llm_response(response.text, result)
            except Exception as e:
                logger.debug("Gemini call failed: %s", e)

        # No LLM available
        result.llm_summary = self._build_fallback_summary(result)
        return result

    def _merge_llm_response(
        self, raw_text: str, result: QualitativeResult
    ) -> QualitativeResult:
        """Parse LLM JSON response and merge into result."""
        # Extract JSON block
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not json_match:
            result.llm_summary = raw_text.strip()
            result.llm_used = True
            return result

        try:
            data = json.loads(json_match.group(0))
        except json.JSONDecodeError:
            result.llm_summary = raw_text.strip()
            result.llm_used = True
            return result

        # Merge additional signals
        for adj in data.get("adjustments", []):
            comp  = adj.get("component", "").lower()
            delta = float(adj.get("delta", 0))
            sev   = adj.get("severity", "medium")
            desc  = adj.get("description", "")
            if comp in {"character", "capacity", "capital", "collateral", "conditions"}:
                result.risk_signals.append(
                    RiskSignal(component=comp, delta=delta, severity=sev,
                               description=desc, matched_text="(llm)")
                )
                cur = result.score_deltas.get(comp, 0.0)
                result.score_deltas[comp] = max(
                    -self._MAX_DELTA,
                    min(self._MAX_DELTA, cur + delta)
                )

        result.llm_summary = data.get("summary", raw_text.strip())
        result.llm_used = True
        return result

    @staticmethod
    def _build_fallback_summary(result: QualitativeResult) -> str:
        """Build a rule-based NL summary when no LLM is available."""
        if not result.risk_signals:
            return "No significant qualitative signals detected in the field notes."
        positives = [s.description for s in result.risk_signals if s.delta > 0]
        negatives = [s.description for s in result.risk_signals if s.delta < 0]
        parts: List[str] = []
        if positives:
            parts.append("Positive observations: " + "; ".join(positives[:3]) + ".")
        if negatives:
            parts.append("Risk flags: " + "; ".join(negatives[:3]) + ".")
        net = sum(result.score_deltas.values())
        direction = "improves" if net >= 0 else "reduces"
        parts.append(
            f"Net qualitative adjustment {direction} the overall credit profile "
            f"(net delta: {net:+.1f} points across Five Cs)."
        )
        return " ".join(parts)


# ── LLM Prompts ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a senior credit analyst AI. A credit officer has provided qualitative
field notes about a loan applicant. Analyse the notes and return a JSON object with:
{
  "adjustments": [
    {"component": "character|capacity|capital|collateral|conditions",
     "delta": <float -15 to +15>,
     "severity": "low|medium|high|critical",
     "description": "<one-line finding>"}
  ],
  "summary": "<3-5 sentence professional summary of key qualitative risks and positives>"
}
Focus on India-specific lending context. Return ONLY the JSON, no other text."""


def _build_user_prompt(notes: str, company_name: str) -> str:
    ctx = f"Company: {company_name}\n" if company_name else ""
    return f"{ctx}Field Notes:\n{notes}"
