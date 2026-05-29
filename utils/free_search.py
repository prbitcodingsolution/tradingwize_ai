"""
Free web-search helpers used as the PRIMARY search backend, with Tavily as a
paid fallback (see tools.py / tavily_news_fetcher.py).

Two independent, key-less providers:
    - DuckDuckGo (via the `ddgs` package) for general web search. Returns
      results shaped like Tavily's (title / url / content) so callers don't
      need to change.
    - Google News RSS (via `feedparser`) for stock news, restricted to a list
      of trusted financial domains using `site:` operators.

Both are free and require no API key. They are intentionally defensive: any
failure returns an empty list so the caller can fall back to Tavily.
"""

import logging
from typing import List, Dict, Optional
from urllib.parse import quote_plus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DuckDuckGo general web search
# ---------------------------------------------------------------------------

def ddg_search(
    query: str,
    domains: Optional[List[str]] = None,
    max_results: int = 5,
    region: str = "in-en",
) -> List[Dict]:
    """
    Run a free DuckDuckGo text search.

    Args:
        query:       Search phrase.
        domains:     Optional list of domains to restrict results to. Applied
                     as an OR-ed group of `site:` operators (mirrors Tavily's
                     `include_domains`).
        max_results: How many results to return.
        region:      DDG region code (default India-English).

    Returns:
        List of dicts in Tavily-compatible shape:
            {"title": str, "url": str, "content": str}
        Empty list on any error (so the caller can fall back to Tavily).
    """
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            # Older package name
            from duckduckgo_search import DDGS  # type: ignore
        except ImportError:
            logger.warning("ddgs not installed; cannot run free DuckDuckGo search")
            return []

    full_query = query
    if domains:
        site_filter = " OR ".join(f"site:{d}" for d in domains)
        full_query = f"{query} ({site_filter})"

    results: List[Dict] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(full_query, region=region, max_results=max_results):
                title = (r.get("title") or "").strip()
                href = (r.get("href") or r.get("url") or "").strip()
                body = (r.get("body") or "").strip()
                if not title or not href:
                    continue
                results.append({
                    "title": title,
                    "url": href,
                    "content": body[:500],
                })
    except Exception as exc:  # noqa: BLE001 - defensive, fall back to Tavily
        logger.warning(f"DuckDuckGo search failed for {query!r}: {exc}")
        return []

    return results


# ---------------------------------------------------------------------------
# Google News RSS (news fetching)
# ---------------------------------------------------------------------------

def google_news_rss(
    symbol: str,
    domains: Optional[List[str]] = None,
    max_results: int = 20,
) -> List[Dict]:
    """
    Fetch stock news for a symbol from Google News RSS, restricted to trusted
    financial domains. Free, key-less, and unlimited.

    Args:
        symbol:      Stock ticker (with or without exchange suffix).
        domains:     Financial news domains to restrict to (site: filters).
        max_results: Max unique items to return.

    Returns:
        List of dicts shaped like the existing Tavily news fetcher output:
            {"title", "publisher", "link", "summary", "source"}
        Empty list on any error (so the caller can fall back to Tavily).
    """
    try:
        import feedparser
    except ImportError:
        logger.warning("feedparser not installed; cannot run Google News RSS")
        return []

    clean_symbol = symbol.split(".")[0].upper()
    query = f"{clean_symbol} stock"
    if domains:
        site_filter = " OR ".join(f"site:{d}" for d in domains)
        query = f"{query} ({site_filter})"

    url = (
        "https://news.google.com/rss/search?q="
        f"{quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    )

    collected: List[Dict] = []
    seen_titles = set()
    try:
        feed = feedparser.parse(url)
        for entry in feed.entries:
            title = (entry.get("title") or "").strip()
            link = (entry.get("link") or "").strip()
            if not title or not link or len(title) < 10:
                continue

            dedup_key = title.lower()[:60]
            if dedup_key in seen_titles:
                continue
            seen_titles.add(dedup_key)

            # Google News nests the publisher under "source"
            source = entry.get("source", {})
            publisher = (source.get("title") if isinstance(source, dict) else "") or "google-news"

            collected.append({
                "title": title,
                "publisher": publisher,
                "link": link,
                "summary": (entry.get("summary") or "").strip()[:300],
                "source": "google-news-rss",
            })

            if len(collected) >= max_results:
                break
    except Exception as exc:  # noqa: BLE001 - defensive, fall back to Tavily
        logger.warning(f"Google News RSS failed for {symbol!r}: {exc}")
        return []

    return collected
