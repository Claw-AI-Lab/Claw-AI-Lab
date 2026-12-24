"""Tests for researchclaw.web.searchapi_search — SearchApiSearchClient."""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from researchclaw.config import RCConfig, WebSearchConfig
from researchclaw.web.agent import WebSearchAgent, WebSearchAgentResult
from researchclaw.web.search import SearchResult, WebSearchResponse
from researchclaw.web.searchapi_search import (
    SearchApiSearchClient,
    _parse_searchapi_results,
)

URLOPEN = "researchclaw.web.searchapi_search.urlopen"
GOTO = "https://www.google.com/goto?url=abc"
OK = {"search_metadata": {"status": "Success"}}


@pytest.fixture(autouse=True)
def _no_real_key(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)


def _fake_urlopen(payload: object):
    cm = MagicMock()
    cm.__enter__.return_value.read.return_value = json.dumps(payload).encode("utf-8")
    return cm


def _rows(*urls: str) -> dict:
    return {**OK, "organic_results": [{"title": "T", "link": u} for u in urls]}


class TestParse:
    def test_maps_fields_and_skips_unusable_rows(self):
        out = _parse_searchapi_results(
            {
                **OK,
                "organic_results": [
                    {"title": "A", "link": "https://a.com", "domain": "a.com", "snippet": "s" * 600},
                    {"title": "B", "link": GOTO, "domain": "www.b.com"},
                    {"title": "C", "link": GOTO + "d"},
                    {"link": "https://d.com"},
                    {"title": "no link"},
                    {"title": "bad", "link": "javascript:alert(1)"},
                    "not a row",
                ],
            }
        )
        assert [(r.title, r.url) for r in out] == [
            ("A", "https://a.com"),
            ("B (b.com)", GOTO),
            ("C", GOTO + "d"),
            ("https://d.com", "https://d.com"),
        ]
        assert len(out[0].snippet) == 500
        assert {r.source for r in out} == {"searchapi"}

    @pytest.mark.parametrize(
        "extra",
        [{"error": "Google didn't return any results."}, {"organic_results": []}, {}],
    )
    def test_no_results(self, extra):
        assert _parse_searchapi_results({**OK, **extra}) == []

    @pytest.mark.parametrize(
        "data",
        [
            None,
            [],
            {},
            {"organic_results": []},
            {"error": "Google didn't return any results."},
            {**_rows("https://a.com"), "search_metadata": {"status": "Processing"}},
            {**_rows("https://a.com"), "error": "detail"},
            {**OK, "organic_results": 5},
            {**OK, "organic_results": [{"title": "no link"}]},
        ],
    )
    def test_failed_answer_raises(self, data):
        with pytest.raises(ValueError):
            _parse_searchapi_results(data)


class TestClient:
    def test_inert_without_key(self, caplog):
        client = SearchApiSearchClient()
        assert not client.available
        with patch(URLOPEN) as m:
            assert client.search("q").results == []
        m.assert_not_called()
        assert not caplog.records

    def test_key_from_environment(self, monkeypatch):
        monkeypatch.setenv("SEARCHAPI_API_KEY", " env-key\n")
        assert SearchApiSearchClient().api_key == "env-key"
        assert SearchApiSearchClient(api_key="mine").api_key == "mine"

    def test_request(self):
        with patch(URLOPEN, return_value=_fake_urlopen(_rows("https://a.com", "https://b.com"))) as m:
            resp = SearchApiSearchClient(api_key="k").search("a & b", max_results=1)
        req = m.call_args.args[0]
        url = urlsplit(req.full_url)
        assert f"{url.scheme}://{url.netloc}{url.path}" == "https://www.searchapi.io/api/v1/search"
        assert parse_qs(url.query) == {"engine": ["google"], "q": ["a & b"]}
        assert req.get_method() == "GET"
        assert req.get_header("Authorization") == "Bearer k"
        assert m.call_args.kwargs["timeout"] == 20.0
        assert [r.url for r in resp.results] == ["https://a.com"]
        assert resp.source == "searchapi"

    @pytest.mark.parametrize(
        ("effect", "logged"),
        [
            (HTTPError("u", 401, "Unauthorized", {}, None), "HTTP 401"),
            (TimeoutError("timed out"), "timed out"),
            ([_fake_urlopen({"error": "detail"})], "did not finish"),
        ],
    )
    def test_failure_is_logged_and_empty(self, effect, logged, caplog):
        with caplog.at_level(logging.WARNING), patch(URLOPEN, side_effect=effect):
            resp = SearchApiSearchClient(api_key="k").search("q")
        assert resp.results == []
        assert resp.source == "searchapi"
        assert logged in caplog.text

    @pytest.mark.parametrize("key", ["se\ncret", "se cret", "secr\u00e9t"])
    def test_malformed_key_never_reaches_the_log(self, key, caplog):
        with caplog.at_level(logging.WARNING), patch(URLOPEN) as m:
            assert SearchApiSearchClient(api_key=key).search("q").results == []
        m.assert_not_called()
        assert "invalid characters" in caplog.text
        assert key not in caplog.text

    def test_search_multi_dedupes(self):
        with patch(URLOPEN, side_effect=lambda *a, **k: _fake_urlopen(_rows("https://same.com"))):
            out = SearchApiSearchClient(api_key="k").search_multi(["a", "b"])
        assert [len(r.results) for r in out] == [1, 0]


class TestWiring:
    def test_config_defaults_and_overrides(self, tmp_path):
        assert WebSearchConfig().searchapi_api_key == ""
        assert WebSearchConfig().searchapi_api_key_env == "SEARCHAPI_API_KEY"
        data = {
            "project": {"name": "demo", "mode": "docs-first"},
            "research": {"topic": "t"},
            "runtime": {"timezone": "UTC"},
            "notifications": {"channel": "local"},
            "knowledge_base": {"backend": "markdown", "root": "kb"},
            "openclaw_bridge": {},
            "llm": {"base_url": "https://example.invalid/v1", "api_key_env": "K"},
            "web_search": {"searchapi_api_key": "k", "searchapi_api_key_env": "OTHER"},
        }
        cfg = RCConfig.from_dict(data, project_root=tmp_path, check_paths=False).web_search
        assert (cfg.searchapi_api_key, cfg.searchapi_api_key_env) == ("k", "OTHER")

    def test_agent_merges_after_the_other_backends(self):
        agent = WebSearchAgent(searchapi_api_key="k", max_web_results=4)
        first = WebSearchResponse(query="q", results=[SearchResult(title="A", url="https://a.com")])
        with (
            patch.object(agent.web_client, "search_multi", return_value=[first]),
            patch(URLOPEN, return_value=_fake_urlopen(_rows("https://a.com", "https://b.com"))),
        ):
            result = WebSearchAgentResult(topic="t")
            agent._run_web_search(result, ["q"])
        assert [(r.url, r.source) for r in result.web_results] == [
            ("https://a.com", ""),
            ("https://b.com", "searchapi"),
        ]

    def test_agent_does_not_crawl_google_redirects(self):
        result = WebSearchAgentResult(
            topic="t",
            web_results=[SearchResult(title="A", url=GOTO), SearchResult(title="B", url="https://b.com")],
        )
        assert WebSearchAgent(max_crawl_urls=1)._select_urls_to_crawl(result) == ["https://b.com"]
