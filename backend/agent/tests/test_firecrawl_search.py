"""Tests for researchclaw.web.firecrawl_search: FirecrawlSearchClient."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from researchclaw.web.firecrawl_search import (
    FirecrawlSearchClient,
    _parse_firecrawl_results,
)


def _fake_urlopen(payload: dict):
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    cm = MagicMock()
    cm.__enter__.return_value = resp
    return cm


_SAMPLE = {
    "success": True,
    "data": {
        "web": [
            {
                "title": "T",
                "url": "https://a.com",
                "description": "S",
                "markdown": "# T\n\nBody",
            }
        ]
    },
}


class TestParse:
    def test_maps_fields(self):
        out = _parse_firecrawl_results(_SAMPLE)
        assert len(out) == 1
        assert out[0].title == "T"
        assert out[0].snippet == "S"
        assert out[0].content == "# T\n\nBody"
        assert out[0].source == "firecrawl"

    def test_falls_back_to_description_without_markdown(self):
        out = _parse_firecrawl_results(
            {"data": {"web": [{"title": "T", "url": "https://a.com", "description": "S"}]}}
        )
        assert out[0].content == "S"

    def test_skips_missing_url_and_empty(self):
        assert _parse_firecrawl_results({"data": {"web": [{"title": "x"}]}}) == []
        assert _parse_firecrawl_results({}) == []


class TestClient:
    def test_inert_unless_enabled(self):
        client = FirecrawlSearchClient()
        assert not client.available
        with patch("researchclaw.web.firecrawl_search.urlopen") as m:
            resp = client.search("q")
        m.assert_not_called()
        assert resp.results == []

    @patch("researchclaw.web.firecrawl_search.urlopen")
    def test_without_key_sends_no_authorization(self, mock_urlopen):
        mock_urlopen.return_value = _fake_urlopen(_SAMPLE)
        client = FirecrawlSearchClient(enabled=True)
        client.api_key = ""
        resp = client.search("q", max_results=3, exclude_domains=["pinterest.com"])
        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "https://api.firecrawl.dev/v2/search"
        assert req.get_method() == "POST"
        assert req.get_header("Authorization") is None
        body = json.loads(req.data)
        assert body == {
            "query": "q",
            "limit": 3,
            "excludeDomains": ["pinterest.com"],
            "scrapeOptions": {"formats": ["markdown"]},
        }
        assert resp.source == "firecrawl"
        assert [r.url for r in resp.results] == ["https://a.com"]

    @patch("researchclaw.web.firecrawl_search.urlopen")
    def test_with_key_sends_bearer(self, mock_urlopen):
        mock_urlopen.return_value = _fake_urlopen({"success": True, "data": {"web": []}})
        FirecrawlSearchClient(api_key="k", enabled=True).search("q")
        req = mock_urlopen.call_args[0][0]
        assert req.get_header("Authorization") == "Bearer k"

    @patch("researchclaw.web.firecrawl_search.urlopen")
    def test_error_returns_empty(self, mock_urlopen):
        mock_urlopen.side_effect = Exception("boom")
        resp = FirecrawlSearchClient(enabled=True).search("q")
        assert resp.results == []
        assert resp.source == "firecrawl"

    @patch("researchclaw.web.firecrawl_search.urlopen")
    def test_search_multi_dedupes(self, mock_urlopen):
        mock_urlopen.side_effect = lambda *a, **k: _fake_urlopen(_SAMPLE)
        out = FirecrawlSearchClient(enabled=True).search_multi(["a", "b"])
        assert len(out[0].results) == 1
        assert out[1].results == []


class TestConfig:
    def test_disabled_by_default_and_parsed(self):
        from researchclaw.config import WebSearchConfig

        assert WebSearchConfig().firecrawl_enabled is False
        assert WebSearchConfig().firecrawl_api_key_env == "FIRECRAWL_API_KEY"
