"""Web search powered by the Keenable search API (opt-in).

Keenable works without an API key (public endpoint) or with one
(``X-API-Key``). It is complementary to Tavily/Exa: when enabled, its
results are merged and de-duplicated with the others. Nothing calls it
unless ``web_search.keenable_enabled`` is true.

Requests are logged on Keenable's default data policy, with or without a
key: https://docs.keenable.ai/data-privacy

API reference: https://docs.keenable.ai/api-reference/search

Usage::

    client = KeenableSearchClient()  # keyless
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

_SEARCH_URL = "https://api.keenable.ai/v1/search"
_PUBLIC_SEARCH_URL = "https://api.keenable.ai/v1/search/public"


class KeenableSearchClient:
    """Web search client backed by the Keenable API.

    Parameters
    ----------
    api_key:
        Optional Keenable API key. Falls back to ``KEENABLE_API_KEY``.
        Without one the keyless public endpoint is used.
    enabled:
        The client is inert (``available`` is False) unless this is true.
    timeout:
        HTTP timeout in seconds.
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        enabled: bool = False,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("KEENABLE_API_KEY", "")
        self.enabled = enabled
        self.timeout = timeout

    @property
    def available(self) -> bool:
        """True when Keenable search was explicitly enabled."""
        return self.enabled

    def search(
        self,
        query: str,
        *,
        max_results: int = 10,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> WebSearchResponse:
        """Search via Keenable. Returns an empty response on any failure."""
        if not self.available:
            return WebSearchResponse(query=query, source="keenable")

        t0 = time.monotonic()
        try:
            return self._search(
                query, max_results, include_domains, exclude_domains, t0
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Keenable search failed: %s", exc)
            return WebSearchResponse(
                query=query,
                elapsed_seconds=time.monotonic() - t0,
                source="keenable",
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
            "max_results": max(1, min(int(max_results), 50)),
        }
        # Keenable takes a single `site`; only send it for one domain.
        if include_domains and len(include_domains) == 1:
            body["site"] = include_domains[0]
        if exclude_domains:
            body["exclude_domains"] = exclude_domains

        headers = {
            "Content-Type": "application/json",
            "X-Keenable-Title": "ResearchClaw",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        req = Request(  # noqa: S310
            _SEARCH_URL if self.api_key else _PUBLIC_SEARCH_URL,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))

        results = _parse_keenable_results(data)
        return WebSearchResponse(
            query=query,
            results=results,
            elapsed_seconds=time.monotonic() - t0,
            source="keenable",
        )


def _parse_keenable_results(data: dict) -> list[SearchResult]:
    """Map a Keenable /v1/search response onto ``SearchResult`` objects."""
    results: list[SearchResult] = []
    for item in data.get("results") or []:
        url = item.get("url") or ""
        if not url:
            continue
        snippet = item.get("snippet") or ""
        results.append(
            SearchResult(
                title=item.get("title") or url,
                url=url,
                snippet=snippet[:500],
                content=snippet,
                source="keenable",
            )
        )
    return results
