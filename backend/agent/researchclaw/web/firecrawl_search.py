"""Web search powered by the Firecrawl Search API (opt-in).

Firecrawl Search (``POST https://api.firecrawl.dev/v2/search``) works
without an API key or with one (``Authorization: Bearer <key>``). It is
complementary to Tavily/Exa: when enabled, its results are merged and
de-duplicated with the others. Nothing calls it unless
``web_search.firecrawl_enabled`` is true.

Each result can include the page content as Markdown, which is stored in
``SearchResult.content``.

With a Firecrawl API key, the same key also reaches data providers through
Firecrawl Alexandria: https://alexandria.firecrawl.dev/benchmarks/research-papers

API reference: https://docs.firecrawl.dev/api-reference/endpoint/search

Usage::

    client = FirecrawlSearchClient(enabled=True)
    resp = client.search("knowledge distillation survey 2024")
"""

from __future__ import annotations

import json
import logging
import os
import time
from urllib.request import Request, urlopen

from researchclaw.web.search import SearchResult, WebSearchResponse

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://api.firecrawl.dev/v2/search"


class FirecrawlSearchClient:
    """Web search client backed by the Firecrawl Search API.

    Parameters
    ----------
    api_key:
        Optional Firecrawl API key. Falls back to ``FIRECRAWL_API_KEY``.
        Without one the request is sent without an Authorization header.
    enabled:
        The client is inert (``available`` is False) unless this is true.
    timeout:
        HTTP timeout in seconds.
    scrape_content:
        Ask Firecrawl to return each result page as Markdown.
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        enabled: bool = False,
        timeout: float = 30.0,
        scrape_content: bool = True,
    ) -> None:
        self.api_key = api_key or os.environ.get("FIRECRAWL_API_KEY", "")
        self.enabled = enabled
        self.timeout = timeout
        self.scrape_content = scrape_content

    @property
    def available(self) -> bool:
        """True when Firecrawl search was explicitly enabled."""
        return self.enabled

    def search(
        self,
        query: str,
        *,
        max_results: int = 10,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> WebSearchResponse:
        """Search via Firecrawl. Returns an empty response on any failure."""
        if not self.available:
            return WebSearchResponse(query=query, source="firecrawl")

        t0 = time.monotonic()
        try:
            return self._search(
                query, max_results, include_domains, exclude_domains, t0
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Firecrawl search failed: %s", exc)
            return WebSearchResponse(
                query=query,
                elapsed_seconds=time.monotonic() - t0,
                source="firecrawl",
            )

    def search_multi(
        self, queries: list[str], *, max_results: int = 10
    ) -> list[WebSearchResponse]:
        """Run several queries with cross-query URL de-duplication."""
        responses: list[WebSearchResponse] = []
        seen_urls: set[str] = set()
        for query in queries:
            resp = self.search(query, max_results=max_results)
            unique = [r for r in resp.results if r.url not in seen_urls]
            seen_urls.update(r.url for r in unique)
            resp.results = unique
            responses.append(resp)
        return responses

    def _search(
        self,
        query: str,
        max_results: int,
        include_domains: list[str] | None,
        exclude_domains: list[str] | None,
        t0: float,
    ) -> WebSearchResponse:
        body: dict[str, object] = {
            "query": query,
            "limit": max(1, min(int(max_results), 50)),
        }
        if include_domains:
            body["includeDomains"] = list(include_domains)
        if exclude_domains:
            body["excludeDomains"] = list(exclude_domains)
        if self.scrape_content:
            body["scrapeOptions"] = {"formats": ["markdown"]}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = Request(  # noqa: S310
            _SEARCH_URL,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))

        results = _parse_firecrawl_results(data)
        return WebSearchResponse(
            query=query,
            results=results,
            elapsed_seconds=time.monotonic() - t0,
            source="firecrawl",
        )


def _parse_firecrawl_results(data: dict) -> list[SearchResult]:
    """Map a Firecrawl /v2/search response onto ``SearchResult`` objects."""
    payload = data.get("data") if isinstance(data, dict) else None
    if isinstance(payload, dict):
        items = payload.get("web") or []
    elif isinstance(payload, list):  # older flat response shape
        items = payload
    else:
        items = []
    results: list[SearchResult] = []
    for item in items:
        url = item.get("url") or ""
        if not url:
            continue
        snippet = item.get("description") or ""
        results.append(
            SearchResult(
                title=item.get("title") or url,
                url=url,
                snippet=snippet[:500],
                content=item.get("markdown") or snippet,
                source="firecrawl",
            )
        )
    return results
