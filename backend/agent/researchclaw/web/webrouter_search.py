"""Web search through WebRouter (opt-in).

WebRouter (https://github.com/Nimbleway/webrouter) sends each query to one
search provider and falls back to the next when a provider fails or returns
nothing. It works without any key: it walks a chain of providers that offer
keyless search. It is complementary to Tavily/Exa: when enabled, its results
are merged and de-duplicated with the others. Nothing calls it unless
``web_search.webrouter_enabled`` is true.

Provider keys in the environment (``TAVILY_API_KEY``, ``EXA_API_KEY`` ...)
are never read by this client: it always searches keyless.

What leaves the machine: the query, sent to each provider WebRouter tries,
in order, until one answers (with the request metadata that provider's
client sends). The keyless order is WebRouter's own
(``web_router.constants.AUTO_KEYLESS``).

Requires the optional dependency: ``pip install "webrouter>=0.18,<0.19"``.

Usage::

    client = WebRouterSearchClient(enabled=True)
    resp = client.search("knowledge distillation survey 2024")
"""

from __future__ import annotations

import logging
import time

from researchclaw.web.search import SearchResult, WebSearchResponse

logger = logging.getLogger(__name__)


class WebRouterSearchClient:
    """Web search client backed by WebRouter, keyless.

    Parameters
    ----------
    enabled:
        The client is inert (``available`` is False) unless this is true.
    timeout:
        Time budget per query in seconds, across the providers it tries.
    total_budget:
        Time budget in seconds for all queries of one ``search_multi`` call.
        No new query starts once it is spent, and the last query gets only
        what is left, so WebRouter stays well inside the caller's overall
        web-search timeout.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        timeout: float = 10.0,
        total_budget: float = 25.0,
    ) -> None:
        self.enabled = enabled
        self.timeout = timeout
        self.total_budget = total_budget

    @property
    def available(self) -> bool:
        """True when WebRouter search was explicitly enabled."""
        return self.enabled

    def search(
        self,
        query: str,
        *,
        max_results: int = 10,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> WebSearchResponse:
        """Search via WebRouter. Returns an empty response on any failure."""
        if not self.available:
            return WebSearchResponse(query=query, source="webrouter")

        return self._safe_search(
            None, query, max_results, include_domains, exclude_domains, self.timeout
        )

    def search_multi(
        self,
        queries: list[str],
        *,
        max_results: int = 10,
        total_budget: float | None = None,
    ) -> list[WebSearchResponse]:
        """Run several queries with cross-query URL de-duplication.

        All queries share one router and one time budget: ``total_budget`` if
        given (capped at the client's own), else the client's. Queries that
        would start after the budget is spent are skipped.
        """
        if not self.available or not queries:
            return []
        budget = self.total_budget if total_budget is None else min(self.total_budget, total_budget)
        start = time.monotonic()
        responses: list[WebSearchResponse] = []
        seen_urls: set[str] = set()
        try:
            # Imported here so the package is only loaded when the feature is on.
            from web_router import WebRouter

            # use_environment=False: never read provider keys from the environment.
            with WebRouter(use_environment=False) as router:
                for query in queries:
                    remaining = budget - (time.monotonic() - start)
                    if remaining < 1.0:
                        logger.info(
                            "WebRouter time budget (%.0fs) spent; skipping %d queries",
                            budget,
                            len(queries) - len(responses),
                        )
                        break
                    resp = self._safe_search(
                        router, query, max_results, None, None,
                        min(self.timeout, remaining),
                    )
                    unique = [r for r in resp.results if r.url not in seen_urls]
                    seen_urls.update(r.url for r in unique)
                    resp.results = unique
                    responses.append(resp)
        except ImportError:
            logger.warning(
                "WebRouter search is enabled but the package is not installed: "
                'pip install "webrouter>=0.18,<0.19"'
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("WebRouter search failed: %s", exc)
        return responses

    def _safe_search(
        self,
        router,
        query: str,
        max_results: int,
        include_domains: list[str] | None,
        exclude_domains: list[str] | None,
        timeout: float,
    ) -> WebSearchResponse:
        """One query; returns an empty response on any failure."""
        t0 = time.monotonic()
        try:
            return self._search(
                router, query, max_results, include_domains, exclude_domains,
                timeout, t0,
            )
        except ImportError:
            logger.warning(
                "WebRouter search is enabled but the package is not installed: "
                'pip install "webrouter>=0.18,<0.19"'
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("WebRouter search failed: %s", exc)
        return WebSearchResponse(
            query=query,
            elapsed_seconds=time.monotonic() - t0,
            source="webrouter",
        )

    def _search(
        self,
        router,
        query: str,
        max_results: int,
        include_domains: list[str] | None,
        exclude_domains: list[str] | None,
        timeout: float,
        t0: float,
    ) -> WebSearchResponse:
        kwargs: dict[str, object] = {
            "max_results": max(1, min(int(max_results), 50)),
            "timeout": timeout,
            "data_apis": False,
        }
        if include_domains:
            kwargs["include_domains"] = include_domains
        if exclude_domains:
            kwargs["exclude_domains"] = exclude_domains

        if router is None:
            # Imported here so the package is only loaded when the feature is on.
            from web_router import WebRouter

            # use_environment=False: never read provider keys from the environment.
            with WebRouter(use_environment=False) as own_router:
                response = own_router.search(query, **kwargs)
        else:
            response = router.search(query, **kwargs)

        logger.debug("WebRouter answered %r with provider %s", query, response.provider)
        return WebSearchResponse(
            query=query,
            results=_to_search_results(response.results),
            elapsed_seconds=time.monotonic() - t0,
            source="webrouter",
        )


def _to_search_results(items) -> list[SearchResult]:
    """Map WebRouter results onto ``SearchResult`` objects."""
    results: list[SearchResult] = []
    for item in items or []:
        url = getattr(item, "url", "") or ""
        if not url:
            continue
        description = getattr(item, "description", "") or ""
        results.append(
            SearchResult(
                title=getattr(item, "title", "") or url,
                url=url,
                snippet=description[:500],
                content=getattr(item, "content", "") or description,
                score=float(getattr(item, "score", 0.0) or 0.0),
                source="webrouter",
            )
        )
    return results
