"""Offline tests for the Kalshi/Polymarket market adapters.

Every HTTP call is monkeypatched: these tests never touch the network.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd
import pytest

from tfa import cli, markets
from tfa.data import DataError, load_data

KALSHI_MARKET_URL = (
    "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-24dec31-t71"
)
KALSHI_EVENT_URL = "https://kalshi.com/events/kxhighny-24dec31"
KALSHI_SERIES_URL = "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc"
KALSHI_API_URL = "https://api.elections.kalshi.com/trade-api/v2/markets/KXHIGHNY-24DEC31-T71"
POLY_EVENT_URL = "https://polymarket.com/event/will-it-rain"
POLY_MARKET_URL = "https://polymarket.com/market/will-it-rain"

KALSHI_MARKET = {
    "ticker": "KXHIGHNY-24DEC31-T71",
    "event_ticker": "KXHIGHNY-24DEC31",
    "title": "Will NYC be above 71?",
    "status": "open",
    "open_time": "2024-12-01T00:00:00Z",
    "close_time": "2025-01-01T00:00:00Z",
    "volume": 1234,
    "open_interest": 456,
}

KALSHI_EVENT = {
    "event": {
        "event_ticker": "KXHIGHNY-24DEC31",
        "series_ticker": "KXHIGHNY",
        "title": "NYC high temperature",
    },
    "markets": [
        {
            "ticker": "KXHIGHNY-24DEC31-T71",
            "event_ticker": "KXHIGHNY-24DEC31",
            "series_ticker": "KXHIGHNY",
            "volume": 100,
        },
        {
            "ticker": "KXHIGHNY-24DEC31-T72",
            "event_ticker": "KXHIGHNY-24DEC31",
            "series_ticker": "KXHIGHNY",
            "volume": 2000,
        },
    ],
}

KALSHI_CANDLES = {
    "candlesticks": [
        {
            "end_period_ts": 1733086400,
            "price": {"close": 60, "mean": 59},
            "volume": 20,
            "open_interest": 120,
            "yes_bid": {"close": 59},
            "yes_ask": {"close": 61},
        },
        {
            "end_period_ts": 1733000000,
            "price": {"close": 55, "mean": 54},
            "volume": 10,
            "open_interest": 100,
            "yes_bid": {"close": 54},
            "yes_ask": {"close": 56},
        },
    ]
}

KALSHI_HISTORY = {
    "history": [
        {"created_ts": 1733000000, "yes_price": 40, "count": 5},
        {"created_ts": 1733000000, "yes_price": 42, "count": 7},
        {"created_ts": 1733086400, "yes_price": 45, "count": 3},
    ]
}

POLY_MARKET = {
    "id": "123",
    "slug": "will-it-rain",
    "question": "Will it rain?",
    "conditionId": "0xabc",
    "clobTokenIds": json.dumps(["tok-yes", "tok-no"]),
    "outcomes": json.dumps(["Yes", "No"]),
    "outcomePrices": json.dumps(["0.4", "0.6"]),
    "volume": 10000,
    "volume24hr": 500,
    "liquidity": 5000,
    "active": True,
    "closed": False,
    "startDate": "2024-12-01T00:00:00Z",
    "endDate": "2025-01-01T00:00:00Z",
}

POLY_EVENT = {
    "id": "evt-1",
    "slug": "will-it-rain",
    "title": "Will it rain?",
    "markets": [POLY_MARKET],
}

POLY_PRICES = {
    "history": [
        {"t": 1733086400, "p": 0.45},
        {"t": 1733000000, "p": 0.40},
    ]
}


class HTTPRecorder:
    """Stand-in for ``markets._get_json`` with route matching by path."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, *, params=None, headers=None, timeout=0, retries=0, service=""):
        clean = dict(params or {})
        self.calls.append((url, clean))
        return self.handler(url, clean)


def install_http(monkeypatch, handler) -> HTTPRecorder:
    recorder = HTTPRecorder(handler)
    monkeypatch.setattr(markets, "_get_json", recorder)
    return recorder


def kalshi_handler(url: str, params: dict):
    path = urllib.parse.urlparse(url).path
    if path.endswith("/candlesticks"):
        return KALSHI_CANDLES
    if path.endswith("/history"):
        return KALSHI_HISTORY
    if "/trade-api/v2/markets/" in path:
        ticker = path.rsplit("/", 1)[-1].upper()
        market = dict(KALSHI_MARKET, ticker=ticker)
        return {"market": market}
    if "/trade-api/v2/events/" in path:
        return KALSHI_EVENT
    if path.endswith("/markets"):
        series = params.get("series_ticker")
        if series:
            cursor = params.get("cursor")
            if not cursor:
                return {"markets": [KALSHI_EVENT["markets"][0]], "cursor": "page-2"}
            return {"markets": [KALSHI_EVENT["markets"][1]], "cursor": ""}
        return {"markets": []}
    raise AssertionError(f"unexpected URL {url}")


def polymarket_handler(url: str, params: dict):
    host = urllib.parse.urlparse(url).hostname
    path = urllib.parse.urlparse(url).path
    if host == "gamma-api.polymarket.com" and path.endswith("/events"):
        return [POLY_EVENT]
    if host == "gamma-api.polymarket.com" and path.endswith("/markets"):
        return [POLY_MARKET]
    if host == "clob.polymarket.com" and path.endswith("/prices-history"):
        return POLY_PRICES
    raise AssertionError(f"unexpected URL {url}")


# ---------------------------------------------------------------------------
# URL detection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("url", "provider", "kind", "field", "value"),
    [
        (KALSHI_MARKET_URL, "kalshi", "market", "market", "kxhighny-24dec31-t71"),
        (KALSHI_SERIES_URL, "kalshi", "series", "series", "kxhighny"),
        (KALSHI_EVENT_URL, "kalshi", "event", "event", "kxhighny-24dec31"),
        (KALSHI_API_URL, "kalshi", "market", "market", "KXHIGHNY-24DEC31-T71"),
        (
            "https://api.elections.kalshi.com/trade-api/v2/events/KXHIGHNY-24DEC31",
            "kalshi",
            "event",
            "event",
            "KXHIGHNY-24DEC31",
        ),
        (
            "https://api.elections.kalshi.com/trade-api/v2/series/KXHIGHNY",
            "kalshi",
            "series",
            "series",
            "KXHIGHNY",
        ),
        (
            "https://api.elections.kalshi.com/trade-api/v2/series/KXHIGHNY/"
            "markets/KXHIGHNY-24DEC31-T71/candlesticks",
            "kalshi",
            "market",
            "market",
            "KXHIGHNY-24DEC31-T71",
        ),
        (POLY_EVENT_URL, "polymarket", "event", "event", "will-it-rain"),
        (POLY_MARKET_URL, "polymarket", "market", "market", "will-it-rain"),
        (
            "https://gamma-api.polymarket.com/markets?slug=will-it-rain",
            "polymarket",
            "market",
            "market",
            "will-it-rain",
        ),
        (
            "https://gamma-api.polymarket.com/events?slug=will-it-rain",
            "polymarket",
            "event",
            "event",
            "will-it-rain",
        ),
        (
            "https://clob.polymarket.com/prices-history?market=tok-yes",
            "polymarket",
            "token",
            "token",
            "tok-yes",
        ),
        (
            "https://polymarket.com/event/will-it-rain/tomorrow",
            "polymarket",
            "market",
            "market",
            "tomorrow",
        ),
    ],
)
def test_detect_market_urls(url, provider, kind, field, value):
    ref = markets.detect(url)
    assert ref is not None
    assert ref.provider == provider
    assert ref.kind == kind
    assert getattr(ref, field) == value
    assert markets.is_market_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/sales.csv",
        "not-a-url",
        "sales.csv",
    ],
)
def test_non_market_urls_are_ignored(url):
    assert markets.detect(url) is None
    assert not markets.is_market_url(url)


@pytest.mark.parametrize("url", ["https://kalshi.com/", "https://polymarket.com/"])
def test_market_hosts_without_a_market_are_detected_but_unresolvable(url, monkeypatch):
    install_http(monkeypatch, lambda url, params: {})
    assert markets.detect(url) is not None
    assert markets.is_market_url(url)
    with pytest.raises(markets.MarketError):
        markets.resolve(url)


def test_detect_short_link_kind():
    ref = markets.detect("https://polymarket.com/s/abc123")
    assert ref is not None
    assert ref.kind == "short"


def test_short_link_is_expanded_before_resolution(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    monkeypatch.setattr(markets, "_follow_redirect", lambda url, **kwargs: POLY_EVENT_URL)
    result = markets.fetch("https://polymarket.com/s/abc123")
    assert result.market.token_id == "tok-yes"


# ---------------------------------------------------------------------------
# Kalshi normalization
# ---------------------------------------------------------------------------
def test_kalshi_market_fetch_normalizes_prices(monkeypatch):
    recorder = install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_MARKET_URL, limit=1000)

    frame = result.frame
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.tz is not None
    assert frame.index.is_monotonic_increasing
    assert list(frame.columns) == ["price", "volume", "open_interest", "yes_bid", "yes_ask"]
    assert frame["price"].tolist() == [0.55, 0.60]
    assert frame["volume"].tolist() == [10.0, 20.0]
    assert frame["open_interest"].tolist() == [100.0, 120.0]
    assert result.target == "price"
    assert result.market.market_ticker == "KXHIGHNY-24DEC31-T71"
    assert result.meta["provider"] == "kalshi"
    assert result.meta["read_only"] is True
    # The series slug in the URL is used for the candlestick endpoint.
    candle_calls = [call for call in recorder.calls if call[0].endswith("/candlesticks")]
    assert candle_calls
    assert "/series/KXHIGHNY/markets/KXHIGHNY-24DEC31-T71/" in candle_calls[0][0]
    assert candle_calls[0][1]["period_interval"] in {1, 60, 1440}


def test_kalshi_event_url_picks_the_liquid_market(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_EVENT_URL)
    assert result.market.market_ticker == "KXHIGHNY-24DEC31-T72"


def test_kalshi_series_url_uses_paginated_market_list(monkeypatch):
    recorder = install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_SERIES_URL)
    assert result.market.market_ticker == "KXHIGHNY-24DEC31-T72"
    market_calls = [call for call in recorder.calls if call[0].endswith("/markets")]
    assert len(market_calls) == 2
    assert market_calls[0][1].get("cursor") is None
    assert market_calls[1][1]["cursor"] == "page-2"


def test_kalshi_history_fallback_and_aggregation(monkeypatch):
    def handler(url: str, params: dict):
        path = urllib.parse.urlparse(url).path
        if path.endswith("/candlesticks"):
            return {"candlesticks": []}
        if path.endswith("/history"):
            return KALSHI_HISTORY
        return kalshi_handler(url, params)

    install_http(monkeypatch, handler)
    result = markets.fetch(KALSHI_MARKET_URL)
    frame = result.frame
    assert frame["price"].tolist() == [0.42, 0.45]
    assert frame["volume"].tolist() == [12.0, 3.0]


def test_kalshi_series_selection_volume(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_MARKET_URL, series="volume")
    assert result.target == "volume"
    assert list(result.frame.columns)[0] == "volume"


def test_kalshi_empty_history_is_a_clear_error(monkeypatch):
    def handler(url: str, params: dict):
        path = urllib.parse.urlparse(url).path
        if path.endswith("/candlesticks"):
            return {"candlesticks": []}
        if path.endswith("/history"):
            return {"history": []}
        return kalshi_handler(url, params)

    install_http(monkeypatch, handler)
    with pytest.raises(markets.MarketError, match="no price history"):
        markets.fetch(KALSHI_MARKET_URL)


# ---------------------------------------------------------------------------
# Polymarket normalization
# ---------------------------------------------------------------------------
def test_polymarket_event_fetch_normalizes_prices(monkeypatch):
    recorder = install_http(monkeypatch, polymarket_handler)
    result = markets.fetch(POLY_EVENT_URL)

    frame = result.frame
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame["price"].tolist() == [0.40, 0.45]
    assert result.market.token_id == "tok-yes"
    assert result.market.outcome == "Yes"
    assert result.meta["provider"] == "polymarket"
    assert result.meta["condition_id"] == "0xabc"
    clob_calls = [call for call in recorder.calls if "clob" in call[0]]
    assert clob_calls[0][1]["market"] == "tok-yes"


def test_polymarket_market_url_and_no_outcome(monkeypatch):
    recorder = install_http(monkeypatch, polymarket_handler)
    result = markets.fetch(POLY_MARKET_URL, outcome="no")
    assert result.market.token_id == "tok-no"
    assert result.market.outcome == "No"
    clob_calls = [call for call in recorder.calls if "clob" in call[0]]
    assert clob_calls[0][1]["market"] == "tok-no"


def test_polymarket_unknown_outcome_is_rejected(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    with pytest.raises(markets.MarketError, match="available outcomes"):
        markets.fetch(POLY_EVENT_URL, outcome="maybe")


def test_polymarket_direct_token_url(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    result = markets.fetch("https://clob.polymarket.com/prices-history?market=tok-yes")
    assert result.market.token_id == "tok-yes"
    assert result.frame["price"].tolist() == [0.40, 0.45]


def test_polymarket_volume_is_not_invented(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    with pytest.raises(markets.MarketError, match="no per-point volume"):
        markets.fetch(POLY_EVENT_URL, series="volume")


def test_polymarket_empty_history_is_a_clear_error(monkeypatch):
    def handler(url: str, params: dict):
        if url.endswith("/prices-history"):
            return {"history": []}
        return polymarket_handler(url, params)

    install_http(monkeypatch, handler)
    with pytest.raises(markets.MarketError, match="no price history"):
        markets.fetch(POLY_EVENT_URL)


# ---------------------------------------------------------------------------
# HTTP failure modes
# ---------------------------------------------------------------------------
def test_malformed_json_is_reported(monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"<html>not json</html>"

    def fake_urlopen(request, timeout=None):
        seen["headers"] = request.headers
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(markets.MarketError, match="invalid JSON"):
        markets._get_json("https://example.com/api", retries=0, service="Kalshi")
    assert "tfa/" in seen["headers"].get("User-agent", "")


def test_http_error_is_reported(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url,
            500,
            "Server Error",
            None,
            io.BytesIO(b'{"error":"boom"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(markets.MarketError, match="HTTP 500.*boom"):
        markets._get_json("https://example.com/api", retries=0, service="Kalshi")


def test_kalshi_auth_is_optional(monkeypatch):
    monkeypatch.delenv("KALSHI_API_KEY", raising=False)
    monkeypatch.delenv("KALSHI_API_SECRET", raising=False)
    assert markets._kalshi_headers("GET", "/trade-api/v2/markets") == {}


def test_network_failure_mentions_network_and_venue(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(markets.MarketError, match="network"):
        markets.fetch(KALSHI_MARKET_URL, retries=0)
    with pytest.raises(markets.MarketError, match="Polymarket"):
        markets.fetch(POLY_EVENT_URL, retries=0)


# ---------------------------------------------------------------------------
# Integration with tfa.data.load_data
# ---------------------------------------------------------------------------
def test_load_data_auto_detects_kalshi(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    series = load_data(KALSHI_MARKET_URL)
    assert series.targets == ["price"]
    assert series.meta["source_type"] == "market"
    assert series.meta["market"]["provider"] == "kalshi"
    assert series.n == 2
    assert series.freq == "D"


def test_load_data_market_series_option_selects_volume(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    series = load_data(KALSHI_MARKET_URL, market_series="volume")
    assert series.targets == ["volume"]
    assert series.frame.columns.tolist() == ["volume"]


def test_load_data_auto_detects_polymarket(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    series = load_data(POLY_EVENT_URL)
    assert series.targets == ["price"]
    assert series.meta["market"]["provider"] == "polymarket"
    assert series.meta["market"]["outcome"] == "Yes"


def test_load_data_keeps_ordinary_urls_working(monkeypatch):
    from tfa import data as data_module

    def fake_download(url):
        return b"ds,y\n2024-01-01,1\n2024-01-02,3\n", "text/csv"

    monkeypatch.setattr(data_module, "_download", fake_download)
    series = load_data("https://example.com/sales.csv")
    assert series.targets == ["y"]
    assert series.frame["y"].tolist() == [1.0, 3.0]
    assert series.meta["source_type"] == "url"


def test_load_data_reports_market_network_errors(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(DataError, match="network"):
        load_data(KALSHI_MARKET_URL, market_retries=0)


def test_load_data_rejects_bad_market_options_for_plain_source(monkeypatch):
    from tfa import data as data_module

    monkeypatch.setattr(data_module, "_download", lambda url: (b"ds,y\n2024-01-01,1\n", "text/csv"))
    # market_* options are simply ignored for ordinary sources, preserving
    # the existing API.
    series = load_data("https://example.com/sales.csv", market_limit=10)
    assert series.targets == ["y"]


# ---------------------------------------------------------------------------
# CLI smoke test (in-process, mocked network)
# ---------------------------------------------------------------------------
def test_cli_data_market_smoke(monkeypatch, tmp_path, capsys):
    install_http(monkeypatch, kalshi_handler)
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "store"))
    code = cli.main(["data", KALSHI_MARKET_URL, "--json", "--market-limit", "50"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["rows"] == 2
    assert payload["market"]["provider"] == "kalshi"
    assert payload["targets"] == ["price"]
