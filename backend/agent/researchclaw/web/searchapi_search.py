"""Google web results from SearchApi (https://www.searchapi.io).

Complementary to Tavily/Exa: when an API key is configured, its results
are merged and de-duplicated with the others. Without a key the client is
inert. SearchApi is a separate service from SerpApi and Serper.

API reference: https://www.searchapi.io/docs/google

Usage::

    client = SearchApiSearchClient(api_key="...")
    resp = client.search("knowledge distillation survey 2024")
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from researchclaw.web.search import SearchResult, WebSearchResponse

logger = logging.getLogger(__name__)

_SEARCH_URL = "https://www.searchapi.io/api/v1/search"
_NO_RESULTS = "Google didn't return any results."
# Google returns some results as redirect links instead of publisher URLs.
GOOGLE_REDIRECT_PREFIX = "https://www.google.com/goto?"


class SearchApiSearchClient:
    """Web search client backed by the SearchApi Google engine.

    Parameters
    ----------
    api_key:
        SearchApi API key. Falls back to ``SEARCHAPI_API_KEY``.
    timeout:
        HTTP timeout in seconds.
    """

    def __init__(self, *, api_key: str = "", timeout: float = 20.0) -> None:
        self.api_key = (api_key or os.environ.get("SEARCHAPI_API_KEY", "")).strip()
        self.timeout = timeout

    @property
    def available(self) -> bool:
        """True when an API key is configured."""
        return bool(self.api_key)

    def search(self, query: str, *, max_results: int = 10) -> WebSearchResponse:
        """Search via SearchApi. Returns an empty response on any failure."""
        if not self.available:
            return WebSearchResponse(query=query, source="searchapi")

        t0 = time.monotonic()
        results: list[SearchResult] = []
        try:
            results = _parse_searchapi_results(self._fetch(query))[: max(0, max_results)]
        except HTTPError as exc:
            logger.warning("SearchApi search failed: HTTP %s", exc.code)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SearchApi search failed: %s", exc)
        return WebSearchResponse(
            query=query,
            results=results,
            elapsed_seconds=time.monotonic() - t0,
            source="searchapi",
        )

    def search_multi(
        self, queries: list[str], *, max_results: int = 10
    ) -> list[WebSearchResponse]:
        """Run several queries with cross-query URL de-duplication.

        Queries run in parallel: a search takes a few seconds, and the
        literature stage gives all web work together 60 seconds.
        """
        responses: list[WebSearchResponse] = []
        seen_urls: set[str] = set()
        with ThreadPoolExecutor(max_workers=4) as pool:
            answers = list(
                pool.map(lambda q: self.search(q, max_results=max_results), queries)
            )
        for resp in answers:
            unique = [r for r in resp.results if r.url not in seen_urls]
            seen_urls.update(r.url for r in unique)
            resp.results = unique
            responses.append(resp)
        return responses

    def _fetch(self, query: str) -> Any:
        # http.client quotes an illegal header value in its error, so a
        # malformed key must be refused before it can reach the log.
        if not re.fullmatch(r"[!-~]+", self.api_key):
            raise ValueError("the API key contains invalid characters")
        req = Request(  # noqa: S310
            f"{_SEARCH_URL}?{urlencode({'engine': 'google', 'q': query})}",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            },
        )
        with urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))


def _parse_searchapi_results(data: Any) -> list[SearchResult]:
    """Map a SearchApi answer onto ``SearchResult`` objects.

    An HTTP 200 can still be a failed search: raises ``ValueError`` unless
    the answer is complete and has usable rows or is a real "no results".
    """
    metadata = data.get("search_metadata") if isinstance(data, dict) else None
    if not isinstance(metadata, dict) or metadata.get("status") != "Success":
        raise ValueError("the search did not finish")
    error = data.get("error")
    if error == _NO_RESULTS:
        return []
    if error:
        raise ValueError("the answer reports an error")
    rows = data.get("organic_results")
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ValueError("unexpected answer format")

    results: list[SearchResult] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        url = item.get("link")
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        title = str(item.get("title") or url)
        site = str(item.get("domain") or "").removeprefix("www.")
        if site and url.startswith(GOOGLE_REDIRECT_PREFIX):
            title = f"{title} ({site})"
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=str(item.get("snippet") or "")[:500],
                source="searchapi",
            )
        )
    if rows and not results:
        raise ValueError("no usable result in the answer")
    return results
