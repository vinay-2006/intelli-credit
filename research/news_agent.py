"""
research/news_agent.py
=======================
News Intelligence Agent

Fetches and analyses news articles about a target company from:
  1. NewsAPI.org      — structured news API (requires API key)
  2. Google News RSS  — free, no key required, good India coverage
  3. Google Custom Search API — broader web search (optional key)

Classification pipeline
-----------------------
Each article is scored against three risk buckets:

  - FRAUD_KEYWORDS        → fraud, money laundering, embezzlement …
  - BANKRUPTCY_KEYWORDS   → insolvency, NCLT, liquidation, NPA …
  - INVESTIGATION_KEYWORDS→ CBI, ED, SEBI probe, arrest, raid …
  - POSITIVE_KEYWORDS     → profit, growth, dividend, expansion …

Key outputs
-----------
  - ``negative_news_score``  → float [0, 1] — proportion of negative articles
  - ``sentiment_score``      → float [-1, +1] — weighted sentiment average
  - ``risk_flags``           → list of high-severity article titles / summaries
  - ``risk_breakdown``       → { "fraud": n, "bankruptcy": n, "investigation": n }

Public API
----------
    agent = NewsAgent()
    result = agent.fetch(company_name="Tata Motors", gstin="27AAACT2727Q1ZW")

    result.negative_news_score   # 0.42
    result.sentiment_score       # -0.15
    result.risk_flags            # ["⚠ Company under ED probe for…"]
    result.to_json()             # flat dict for pipeline output
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import quote_plus

from config.settings import settings

logger = logging.getLogger(__name__)


# ── Risk keyword dictionaries ─────────────────────────────────────────────────

FRAUD_KEYWORDS: List[str] = [
    "fraud", "scam", "embezzlement", "money laundering", "cheating",
    "misappropriation", "benami", "hawala", "fictitious", "bogus",
    "forged", "falsified", "fir", "chargesheet",
]

BANKRUPTCY_KEYWORDS: List[str] = [
    "insolvency", "nclt", "ib code", "liquidation", "bankruptcy",
    "wilful defaulter", "npa", "npa account", "debt restructuring",
    "write-off", "stressed asset", "resolution plan", "arp",
    "moratorium", "drt",
]

INVESTIGATION_KEYWORDS: List[str] = [
    "cbi", "ed raid", "enforcement directorate", "sebi probe", "sfio",
    "it raid", "income tax raid", "arrest", "detention",
    "look-out notice", "red corner notice", "roc investigation",
    "fema violation", "customs raid",
]

NEGATIVE_KEYWORDS: List[str] = (
    FRAUD_KEYWORDS
    + BANKRUPTCY_KEYWORDS
    + INVESTIGATION_KEYWORDS
    + [
        "default", "penalty", "downgrade", "losses", "fine",
        "suspension", "cancellation", "deregistered",
    ]
)

POSITIVE_KEYWORDS: List[str] = [
    "profit", "growth", "expansion", "dividend", "award", "recognition",
    "upgrade", "record revenue", "strong earnings", "investment",
    "acquisition", "ipo", "rights issue", "bonus", "buyback",
    "capacity addition", "export order", "contract win",
]

LITIGATION_KEYWORDS: List[str] = [
    "court", "lawsuit", "judgment", "fir", "nclt", "arbitration",
    "tribunal", "appeal", "contempt", "case filed",
]


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class Article:
    """A single news article with classification metadata."""
    title: str
    url: str
    source: str
    published: str = ""
    summary: str = ""
    sentiment: str = "neutral"       # "positive" | "negative" | "neutral"
    risk_category: str = ""          # "fraud" | "bankruptcy" | "investigation" | "litigation" | ""
    neg_keyword_count: int = 0       # Raw count of negative keyword matches
    pos_keyword_count: int = 0


@dataclass
class NewsResult:
    """Aggregated output from the news intelligence agent."""
    company_name: str
    articles: List[Article] = field(default_factory=list)

    # Sentiment metrics
    sentiment_score: float = 0.0       # Weighted avg: -1 (very negative) to +1 (very positive)
    negative_news_score: float = 0.0   # [0, 1] fraction of articles classified as negative

    # Risk breakdown by category
    risk_breakdown: Dict[str, int] = field(default_factory=dict)  # {fraud:n, bankruptcy:n, …}
    risk_flags: List[str] = field(default_factory=list)
    sources_checked: List[str] = field(default_factory=list)

    @property
    def negative_count(self) -> int:
        return sum(1 for a in self.articles if a.sentiment == "negative")

    @property
    def positive_count(self) -> int:
        return sum(1 for a in self.articles if a.sentiment == "positive")

    def to_json(self) -> Dict:
        """
        Return a flat canonical dict for pipeline/orchestrator integration.

        Example
        -------
        {
            "negative_news_score": 0.42,
            "sentiment_score": -0.15,
            "total_articles": 30,
            "negative_count": 13,
            "positive_count": 8,
            "fraud_articles": 4,
            "bankruptcy_articles": 3,
            "investigation_articles": 6,
            "risk_flag_count": 5,
            "sources_checked": ["Google News RSS", "NewsAPI.org"]
        }
        """
        rb = self.risk_breakdown
        return {
            "negative_news_score":   round(self.negative_news_score, 4),
            "sentiment_score":       round(self.sentiment_score, 4),
            "total_articles":        len(self.articles),
            "negative_count":        self.negative_count,
            "positive_count":        self.positive_count,
            "fraud_articles":        rb.get("fraud", 0),
            "bankruptcy_articles":   rb.get("bankruptcy", 0),
            "investigation_articles": rb.get("investigation", 0),
            "risk_flag_count":       len(self.risk_flags),
            "sources_checked":       self.sources_checked,
        }

    def to_json_str(self, indent: int = 2) -> str:
        return json.dumps(self.to_json(), indent=indent)


# ── Agent ─────────────────────────────────────────────────────────────────────

class NewsAgent:
    """
    Fetches company news from multiple sources and classifies sentiment and risk.

    Parameters
    ----------
    max_articles : int
        Maximum total articles to analyse (default 30).
    request_timeout : int
        HTTP request timeout in seconds.
    risk_flag_threshold : int
        Minimum negative keyword hits for an article to raise a risk flag.
    """

    GOOGLE_NEWS_RSS = (
        "https://news.google.com/rss/search"
        "?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    )
    NEWSAPI_URL = "https://newsapi.org/v2/everything"

    def __init__(
        self,
        max_articles: int = 30,
        request_timeout: int | None = None,
        risk_flag_threshold: int = 2,
    ) -> None:
        self.max_articles = max_articles
        self.timeout = request_timeout or getattr(settings, "request_timeout_seconds", 15)
        self.risk_flag_threshold = risk_flag_threshold

    # ── Public fetch ──────────────────────────────────────────────────────────

    def fetch(
        self,
        company_name: str,
        gstin: Optional[str] = None,
    ) -> NewsResult:
        """
        Fetch and classify news for a company.

        Parameters
        ----------
        company_name : str
            Full legal name of the company to research.
        gstin : str, optional
            Used to extend search scope via GSTIN-related queries.
        """
        result = NewsResult(company_name=company_name)

        # ── Source 1: Google News RSS ─────────────────────────────────────────
        try:
            rss_articles = self._fetch_google_news_rss(company_name)
            result.articles.extend(rss_articles)
            result.sources_checked.append("Google News RSS")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Google News RSS failed: %s", exc)

        # ── Source 2: NewsAPI.org ─────────────────────────────────────────────
        news_api_key = getattr(settings, "news_api_key", None)
        if news_api_key:
            try:
                newsapi_articles = self._fetch_newsapi(company_name, news_api_key)
                result.articles.extend(newsapi_articles)
                result.sources_checked.append("NewsAPI.org")
            except Exception as exc:  # noqa: BLE001
                logger.warning("NewsAPI fetch failed: %s", exc)

        # ── Deduplicate by URL ────────────────────────────────────────────────
        seen_urls: set = set()
        unique: List[Article] = []
        for article in result.articles:
            if article.url not in seen_urls:
                seen_urls.add(article.url)
                unique.append(article)
        result.articles = unique[: self.max_articles]

        # ── Classify + score ──────────────────────────────────────────────────
        result = self._classify_articles(result)
        result.sentiment_score      = self._compute_sentiment_score(result.articles)
        result.negative_news_score  = self._compute_negative_news_score(result.articles)
        result.risk_breakdown       = self._compute_risk_breakdown(result.articles)

        logger.info(
            "NewsAgent: %d articles for '%s' | sentiment=%.2f | neg_score=%.2f | flags=%d",
            len(result.articles), company_name,
            result.sentiment_score, result.negative_news_score,
            len(result.risk_flags),
        )
        return result

    # ── Fetchers ──────────────────────────────────────────────────────────────

    def _fetch_google_news_rss(self, company_name: str) -> List[Article]:
        import feedparser  # lazy import
        query = quote_plus(f'"{company_name}" India')
        url = self.GOOGLE_NEWS_RSS.format(query=query)
        feed = feedparser.parse(url)
        articles: List[Article] = []
        for entry in feed.entries[: self.max_articles]:
            articles.append(Article(
                title=entry.get("title", ""),
                url=entry.get("link", ""),
                source="Google News",
                published=entry.get("published", ""),
                summary=entry.get("summary", "")[:400],
            ))
        return articles

    def _fetch_newsapi(self, company_name: str, api_key: str) -> List[Article]:
        import httpx  # lazy import
        params = {
            "q": company_name,
            "apiKey": api_key,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 20,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(self.NEWSAPI_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        articles: List[Article] = []
        for item in data.get("articles", []):
            articles.append(Article(
                title=item.get("title") or "",
                url=item.get("url") or "",
                source=item.get("source", {}).get("name", "NewsAPI"),
                published=item.get("publishedAt", ""),
                summary=(item.get("description") or "")[:400],
            ))
        return articles

    # ── Classification ────────────────────────────────────────────────────────

    def _classify_articles(self, result: NewsResult) -> NewsResult:
        """
        Classify each article into:
        - Sentiment     : positive / negative / neutral
        - Risk category : fraud / bankruptcy / investigation / litigation / ""
        """
        for article in result.articles:
            combined = (article.title + " " + article.summary).lower()

            # Count keyword hits in each bucket
            fraud_hits        = sum(1 for kw in FRAUD_KEYWORDS        if kw in combined)
            bankruptcy_hits   = sum(1 for kw in BANKRUPTCY_KEYWORDS   if kw in combined)
            investigation_hits = sum(1 for kw in INVESTIGATION_KEYWORDS if kw in combined)
            positive_hits     = sum(1 for kw in POSITIVE_KEYWORDS     if kw in combined)

            total_neg = fraud_hits + bankruptcy_hits + investigation_hits
            article.neg_keyword_count = total_neg
            article.pos_keyword_count = positive_hits

            # Sentiment
            if total_neg > positive_hits:
                article.sentiment = "negative"
            elif positive_hits > total_neg:
                article.sentiment = "positive"
            else:
                article.sentiment = "neutral"

            # Risk category (highest-scoring bucket wins)
            bucket_scores = {
                "fraud":         fraud_hits,
                "bankruptcy":    bankruptcy_hits,
                "investigation": investigation_hits,
            }
            top_bucket = max(bucket_scores, key=bucket_scores.get)  # type: ignore[arg-type]
            if bucket_scores[top_bucket] > 0:
                article.risk_category = top_bucket
            elif any(kw in combined for kw in LITIGATION_KEYWORDS):
                article.risk_category = "litigation"

            # Risk flag (high confidence negative articles)
            if total_neg >= self.risk_flag_threshold:
                category_label = article.risk_category.upper() or "RISK"
                snippet = article.title[:120]
                result.risk_flags.append(f"⚠ [{category_label}] {snippet}")

        return result

    # ── Scoring helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _compute_sentiment_score(articles: List[Article]) -> float:
        """Weighted average sentiment: positive=+1, negative=-1, neutral=0."""
        if not articles:
            return 0.0
        sentiment_map = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}
        total = sum(sentiment_map[a.sentiment] for a in articles)
        return round(total / len(articles), 4)

    @staticmethod
    def _compute_negative_news_score(articles: List[Article]) -> float:
        """
        Compute negative_news_score as the fraction of articles classified
        as negative, weighted by their negative keyword density.

        Returns a float in [0, 1].
        """
        if not articles:
            return 0.0
        neg_articles = [a for a in articles if a.sentiment == "negative"]
        if not neg_articles:
            return 0.0
        # Simple fraction — can be upgraded to TF-IDF weighting
        return round(len(neg_articles) / len(articles), 4)

    @staticmethod
    def _compute_risk_breakdown(articles: List[Article]) -> Dict[str, int]:
        """Return count of articles per risk category."""
        breakdown: Dict[str, int] = {
            "fraud": 0, "bankruptcy": 0, "investigation": 0,
            "litigation": 0, "other_negative": 0,
        }
        for article in articles:
            if article.risk_category in breakdown:
                breakdown[article.risk_category] += 1
            elif article.sentiment == "negative":
                breakdown["other_negative"] += 1
        return breakdown
