"""Tests for researchclaw.web.keenable_search — KeenableSearchClient."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from researchclaw.web.keenable_search import (
    KeenableSearchClient,
    _parse_keenable_results,
)


def _fake_urlopen(payload: dict):
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    cm = MagicMock()
    cm.__enter__.return_value = resp
    return cm


class TestParse:
    def test_maps_fields(self):
        out = _parse_keenable_results(
            {"results": [{"title": "T", "url": "https://a.com", "snippet": "S"}]}
        )
        assert len(out) == 1
        assert out[0].title == "T"
        assert out[0].snippet == "S"
        assert out[0].source == "keenable"

    def test_skips_missing_url_and_empty(self):
        assert _parse_keenable_results({"results": [{"title": "x"}]}) == []
        assert _parse_keenable_results({}) == []


class TestClient:
    def test_inert_unless_enabled(self):
        client = KeenableSearchClient()
        assert not client.available
        with patch("researchclaw.web.keenable_search.urlopen") as m:
            resp = client.search("q")
        m.assert_not_called()
        assert resp.results == []

    @patch("researchclaw.web.keenable_search.urlopen")
    def test_keyless_uses_public_endpoint(self, mock_urlopen):
        mock_urlopen.return_value = _fake_urlopen(
            {"results": [{"title": "T", "url": "https://a.com", "snippet": "S"}]}
        )
        client = KeenableSearchClient(enabled=True)
        client.api_key = ""
        resp = client.search("q", max_results=3, exclude_domains=["pinterest.com"])
        req = mock_urlopen.call_args[0][0]
        assert req.full_url.endswith("/v1/search/public")
        assert req.get_header("X-api-key") is None
        body = json.loads(req.data)
        assert body == {
            "query": "q",
            "max_results": 3,
            "exclude_domains": ["pinterest.com"],
        }
        assert resp.source == "keenable"
        assert [r.url for r in resp.results] == ["https://a.com"]

    @patch("researchclaw.web.keenable_search.urlopen")
    def test_keyed_uses_search_endpoint(self, mock_urlopen):
        mock_urlopen.return_value = _fake_urlopen({"results": []})
        KeenableSearchClient(api_key="k", enabled=True).search("q")
        req = mock_urlopen.call_args[0][0]
        assert req.full_url.endswith("/v1/search")
        assert not req.full_url.endswith("/public")
        assert req.get_header("X-api-key") == "k"

    @patch("researchclaw.web.keenable_search.urlopen")
    def test_error_returns_empty(self, mock_urlopen):
        mock_urlopen.side_effect = Exception("boom")
        resp = KeenableSearchClient(enabled=True).search("q")
        assert resp.results == []
        assert resp.source == "keenable"

    @patch("researchclaw.web.keenable_search.urlopen")
    def test_search_multi_dedupes(self, mock_urlopen):
        mock_urlopen.side_effect = lambda *a, **k: _fake_urlopen(
            {"results": [{"title": "T", "url": "https://same.com", "snippet": "S"}]}
        )
        out = KeenableSearchClient(enabled=True).search_multi(["a", "b"])
        assert len(out[0].results) == 1
        assert out[1].results == []
