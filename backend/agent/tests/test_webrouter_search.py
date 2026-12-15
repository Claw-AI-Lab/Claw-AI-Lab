"""Tests for researchclaw.web.webrouter_search — WebRouterSearchClient."""

from __future__ import annotations

import builtins
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from researchclaw.web.agent import WebSearchAgent, WebSearchAgentResult
from researchclaw.web.search import SearchResult, WebSearchResponse
from researchclaw.web.webrouter_search import (
    WebRouterSearchClient,
    _to_search_results,
)


def _item(url="https://a.com", title="T", description="S", content="Full", score=0.5):
    return SimpleNamespace(
        url=url, title=title, description=description, content=content, score=score
    )


def _fake_web_router(results=None, error=None):
    """A stand-in ``web_router`` module whose ``WebRouter`` records its calls."""
    router = MagicMock()
    if error is not None:
        router.search.side_effect = error
    else:
        router.search.return_value = SimpleNamespace(
            provider="nimble", results=results or []
        )
    cls = MagicMock()
    cls.return_value.__enter__.return_value = router
    module = types.ModuleType("web_router")
    module.WebRouter = cls
    return module, cls, router


class TestMapping:
    def test_maps_fields(self):
        out = _to_search_results([_item()])
        assert len(out) == 1
        assert out[0].title == "T"
        assert out[0].url == "https://a.com"
        assert out[0].snippet == "S"
        assert out[0].content == "Full"
        assert out[0].score == 0.5
        assert out[0].source == "webrouter"

    def test_skips_missing_url_and_empty(self):
        assert _to_search_results([_item(url="")]) == []
        assert _to_search_results([]) == []
        assert _to_search_results(None) == []

    def test_falls_back_to_url_and_description(self):
        out = _to_search_results([_item(title="", content="", score=None)])
        assert out[0].title == "https://a.com"
        assert out[0].content == "S"
        assert out[0].score == 0.0


class TestClient:
    def test_inert_unless_enabled(self):
        module, cls, _ = _fake_web_router()
        with patch.dict(sys.modules, {"web_router": module}):
            resp = WebRouterSearchClient().search("q")
        cls.assert_not_called()
        assert resp.results == []
        assert resp.source == "webrouter"

    def test_keyless_and_ignores_environment_keys(self, monkeypatch):
        # Provider keys in the environment must never reach WebRouter.
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-from-env")
        monkeypatch.setenv("EXA_API_KEY", "exa-from-env")
        module, cls, router = _fake_web_router([_item()])
        with patch.dict(sys.modules, {"web_router": module}):
            resp = WebRouterSearchClient(enabled=True).search(
                "q", max_results=3, exclude_domains=["pinterest.com"]
            )
        args, kwargs = cls.call_args
        assert args == ()
        assert kwargs == {"use_environment": False}
        router.search.assert_called_once_with(
            "q",
            max_results=3,
            timeout=10.0,
            data_apis=False,
            exclude_domains=["pinterest.com"],
        )
        assert [r.url for r in resp.results] == ["https://a.com"]
        assert resp.source == "webrouter"

    def test_error_returns_empty(self):
        module, _, _ = _fake_web_router(error=RuntimeError("boom"))
        with patch.dict(sys.modules, {"web_router": module}):
            resp = WebRouterSearchClient(enabled=True).search("q")
        assert resp.results == []
        assert resp.source == "webrouter"

    def test_missing_package_returns_empty(self, caplog):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "web_router":
                raise ImportError("No module named 'web_router'")
            return real_import(name, *args, **kwargs)

        with patch.dict(sys.modules), patch("builtins.__import__", fake_import):
            sys.modules.pop("web_router", None)
            resp = WebRouterSearchClient(enabled=True).search("q")
        assert resp.results == []
        assert "pip install" in caplog.text

    def test_search_multi_dedupes(self):
        module, _, _ = _fake_web_router([_item(url="https://same.com")])
        with patch.dict(sys.modules, {"web_router": module}):
            out = WebRouterSearchClient(enabled=True).search_multi(["a", "b"])
        assert len(out[0].results) == 1
        assert out[1].results == []


class TestAgentWiring:
    def test_agent_merges_webrouter_results_without_duplicates(self):
        agent = WebSearchAgent(
            enable_scholar=False,
            enable_crawling=False,
            enable_pdf=False,
            webrouter_enabled=True,
        )
        existing = SimpleNamespace(url="https://dup.com")
        result = WebSearchAgentResult(topic="t")
        result.web_results.append(existing)
        module, _, _ = _fake_web_router(
            [_item(url="https://dup.com"), _item(url="https://new.com")]
        )
        with patch.object(agent.web_client, "search_multi", return_value=[]), patch.object(
            agent.exa_client, "search_multi", return_value=[]
        ), patch.dict(sys.modules, {"web_router": module}):
            agent._run_web_search(result, ["q"])
        assert [r.url for r in result.web_results] == ["https://dup.com", "https://new.com"]

    def test_agent_default_is_off(self):
        agent = WebSearchAgent(enable_scholar=False, enable_crawling=False, enable_pdf=False)
        assert not agent.webrouter_client.available


class TestTimeBudget:
    def test_one_router_per_run_and_keyless(self):
        module, cls, router = _fake_web_router([_item()])
        with patch.dict(sys.modules, {"web_router": module}):
            WebRouterSearchClient(enabled=True).search_multi(["a", "b", "c"])
        cls.assert_called_once_with(use_environment=False)
        assert router.search.call_count == 3

    def test_budget_stops_new_queries(self):
        # Each query "takes" 10s on a fake clock; with a 25s budget the third
        # query gets only the remaining 5s and the fourth never starts.
        clock = {"t": 0.0}
        module, _, router = _fake_web_router([_item()])

        def slow_search(query, **kwargs):
            clock["t"] += 10.0
            return SimpleNamespace(provider="nimble", results=[_item(url=f"https://{query}.com")])

        router.search.side_effect = slow_search
        client = WebRouterSearchClient(enabled=True, timeout=10.0, total_budget=25.0)
        with patch.dict(sys.modules, {"web_router": module}), patch(
            "researchclaw.web.webrouter_search.time.monotonic", lambda: clock["t"]
        ):
            out = client.search_multi(["a", "b", "c", "d"])
        assert [r.query for r in out] == ["a", "b", "c"]
        timeouts = [c.kwargs["timeout"] for c in router.search.call_args_list]
        assert timeouts == [10.0, 10.0, 5.0]

    def test_failed_query_does_not_stop_the_rest(self):
        module, _, router = _fake_web_router()
        router.search.side_effect = [
            RuntimeError("boom"),
            SimpleNamespace(provider="nimble", results=[_item(url="https://ok.com")]),
        ]
        with patch.dict(sys.modules, {"web_router": module}):
            out = WebRouterSearchClient(enabled=True).search_multi(["a", "b"])
        assert out[0].results == []
        assert [r.url for r in out[1].results] == ["https://ok.com"]

    def test_search_multi_missing_package_returns_empty(self, caplog):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "web_router":
                raise ImportError("No module named 'web_router'")
            return real_import(name, *args, **kwargs)

        with patch.dict(sys.modules), patch("builtins.__import__", fake_import):
            sys.modules.pop("web_router", None)
            out = WebRouterSearchClient(enabled=True).search_multi(["a"])
        assert out == []
        assert "pip install" in caplog.text


class TestOuterDeadline:
    """WebRouter only gets what is left of the caller's search time budget."""

    def _run(self, first_provider_seconds):
        clock = {"t": 0.0}
        module, _, router = _fake_web_router()

        def slow_router_search(query, **kwargs):
            clock["t"] += kwargs["timeout"]
            return SimpleNamespace(provider="nimble", results=[_item(url=f"https://wr-{query}.com")])

        router.search.side_effect = slow_router_search

        def slow_first_provider(queries, **kwargs):
            clock["t"] += first_provider_seconds
            return [
                WebSearchResponse(
                    query=queries[0],
                    results=[SearchResult(title="First", url="https://first.com", snippet="")],
                    answer="first answer",
                )
            ]

        agent = WebSearchAgent(
            enable_scholar=False,
            enable_crawling=False,
            enable_pdf=False,
            webrouter_enabled=True,
            search_time_budget=60.0,
        )
        fake_clock = lambda: clock["t"]  # noqa: E731
        with patch.object(agent.web_client, "search_multi", side_effect=slow_first_provider), patch.object(
            agent.exa_client, "search_multi", return_value=[]
        ), patch.dict(sys.modules, {"web_router": module}), patch(
            "researchclaw.web.agent.time.monotonic", fake_clock
        ), patch("researchclaw.web.webrouter_search.time.monotonic", fake_clock):
            result = agent.search_and_extract("topic", search_queries=["a", "b", "c"])
        return result, router, clock["t"]

    def test_slow_first_provider_caps_webrouter_and_keeps_results(self):
        # First provider uses 40s of the 60s budget; WebRouter may use at most
        # 60 - 40 - 10 (margin) = 10s, so only one 10s query runs.
        result, router, elapsed = self._run(40.0)
        urls = [r.url for r in result.web_results]
        assert urls[0] == "https://first.com"
        assert result.search_answer == "first answer"
        assert [c.kwargs["timeout"] for c in router.search.call_args_list] == [10.0]
        assert elapsed <= 60.0 - 10.0

    def test_no_time_left_skips_webrouter(self):
        result, router, elapsed = self._run(52.0)
        assert [r.url for r in result.web_results] == ["https://first.com"]
        assert result.search_answer == "first answer"
        router.search.assert_not_called()

    def test_without_budget_uses_client_budget(self):
        agent = WebSearchAgent(enable_scholar=False, enable_crawling=False, enable_pdf=False)
        assert agent.search_time_budget is None
