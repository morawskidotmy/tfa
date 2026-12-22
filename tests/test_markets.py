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
KALSHI_CANDIDATE_EVENT_URL = (
    "https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28"
)
KALSHI_SERIES_URL = "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc"
KALSHI_API_URL = "https://api.elections.kalshi.com/trade-api/v2/markets/KXHIGHNY-24DEC31-T71"
KALSHI_PERP_URL = "https://kalshi.com/perps/kxgoldperp"
KALSHI_PERP_API_URL = "https://external-api.kalshi.com/trade-api/v2/margin/markets/KXGOLDPERP"
POLY_EVENT_URL = "https://polymarket.com/event/will-it-rain"
POLY_MARKET_URL = "https://polymarket.com/market/will-it-rain"

KALSHI_MARKET = {
    "ticker": "KXHIGHNY-24DEC31-T71",
    "event_ticker": "KXHIGHNY-24DEC31",
    "title": "Will NYC be above 71?",
    "status": "active",
    "open_time": "2024-12-01T00:00:00Z",
    "close_time": "2025-01-01T00:00:00Z",
    "volume_fp": "1234.00",
    "open_interest_fp": "456.00",
    "yes_bid_dollars": "0.5900",
    "yes_ask_dollars": "0.6100",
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
            "volume_fp": "100.00",
        },
        {
            "ticker": "KXHIGHNY-24DEC31-T72",
            "event_ticker": "KXHIGHNY-24DEC31",
            "volume_fp": "2000.00",
        },
    ],
}

KALSHI_CANDIDATE_EVENT = {
    "event": {
        "event_ticker": "KXPRESNOMD-28",
        "series_ticker": "KXPRESNOMD",
        "title": "2028 Democratic presidential nominee",
        "markets": [
            {
                "ticker": "KXPRESNOMD-28-AOC",
                "event_ticker": "KXPRESNOMD-28",
                "series_ticker": "KXPRESNOMD",
                "custom_strike": {"Candidate": "Alexandria Ocasio-Cortez"},
                "yes_sub_title": "Alexandria Ocasio-Cortez",
                "last_price_dollars": "0.0080",
                "volume_fp": "16514288.62",
                "open_interest_fp": "6700980.78",
                "status": "active",
            },
            {
                "ticker": "KXPRESNOMD-28-JOSS",
                "event_ticker": "KXPRESNOMD-28",
                "series_ticker": "KXPRESNOMD",
                "custom_strike": {"Candidate": "Jon Ossoff"},
                "yes_sub_title": "Jon Ossoff",
                "last_price_dollars": "0.2300",
                "volume_fp": "14941645.17",
                "open_interest_fp": "6772099.72",
                "status": "active",
            },
            {
                "ticker": "KXPRESNOMD-28-GN",
                "event_ticker": "KXPRESNOMD-28",
                "series_ticker": "KXPRESNOMD",
                "custom_strike": {"Candidate": "Gavin Newsom"},
                "yes_sub_title": "Gavin Newsom",
                "last_price_dollars": "0.1200",
                "volume_fp": "14123904.57",
                "open_interest_fp": "6640773.61",
                "status": "active",
            },
            {
                "ticker": "KXPRESNOMD-28-PB",
                "event_ticker": "KXPRESNOMD-28",
                "series_ticker": "KXPRESNOMD",
                "custom_strike": {"Candidate": "Pete Buttigieg"},
                "yes_sub_title": "Pete Buttigieg",
                "last_price_dollars": "0.0810",
                "volume_fp": "9406264.80",
                "open_interest_fp": "6283181.87",
                "status": "active",
            },
            {
                "ticker": "KXPRESNOMD-28-CLOSED",
                "event_ticker": "KXPRESNOMD-28",
                "series_ticker": "KXPRESNOMD",
                "custom_strike": {"Candidate": "Closed Candidate"},
                "last_price_dollars": "0.9990",
                "volume_fp": "999999999.00",
                "status": "closed",
            },
        ],
    }
}

KALSHI_CANDIDATE_CANDLES = {
    "candlesticks": [
        {
            "end_period_ts": 1797288300 + offset * 3600,
            "price": {"close_dollars": price},
            "volume_fp": "100.00",
        }
        for offset, price in enumerate(("0.15", "0.18", "0.20", "0.23"))
    ]
}

KALSHI_CANDIDATE_MARKET = {
    **KALSHI_MARKET,
    "series_ticker": "KXPRESNOMD",
    "event_ticker": "KXPRESNOMD-28",
    "open_time": "2026-12-01T00:00:00Z",
    "close_time": "2028-11-07T15:00:00Z",
}


KALSHI_CANDLES = {
    "candlesticks": [
        {
            "end_period_ts": 1733086400,
            "price": {
                "close_dollars": "0.6000",
                "mean_dollars": "0.5900",
            },
            "volume_fp": "20.00",
            "open_interest_fp": "120.00",
            "yes_bid": {"close_dollars": "0.5900"},
            "yes_ask": {"close_dollars": "0.6100"},
        },
        {
            "end_period_ts": 1733000000,
            "price": {
                "close_dollars": "0.5500",
                "mean_dollars": "0.5400",
            },
            "volume_fp": "10.00",
            "open_interest_fp": "100.00",
            "yes_bid": {"close_dollars": "0.5400"},
            "yes_ask": {"close_dollars": "0.5600"},
        },
    ]
}

KALSHI_TRADES = {
    "trades": [
        {
            "created_time": "2024-12-01T00:00:00Z",
            "yes_price_dollars": "0.4000",
            "count_fp": "5.00",
        },
        {
            "created_time": "2024-12-01T00:00:00Z",
            "yes_price_dollars": "0.4200",
            "count_fp": "7.00",
        },
        {
            "created_time": "2024-12-02T00:00:00Z",
            "yes_price_dollars": "0.4500",
            "count_fp": "3.00",
        },
    ]
}

# Perps ("margin" API) fixtures. Prices are dollars per contract, not
# probabilities, so they stay well above 1.0.
KALSHI_PERP_MARKET = {
    "ticker": "KXGOLDPERP",
    "title": "Gold",
    "status": "active",
    "asset_class": "Metals",
    "underlying_ticker": "Metal.Index.1OZGOLD/USD",
    "contract_size": "0.001000",
    "underlying_multiplier": "1.000000",
    "price": "3.6626",
    "bid": "3.6634",
    "ask": "3.6644",
    "volume": "1223052494.00",
    "volume_24h": "24645809.00",
    "open_interest": "3147913.00",
    "settlement_mark_price": {"price": "3.6633", "ts_ms": 1797288366389},
}

KALSHI_PERP_CANDLES = {
    "ticker": "KXGOLDPERP",
    "candlesticks": [
        {
            "end_period_ts": 1796706000,
            "price": {
                "open": "3.7684",
                "high": "3.7997",
                "low": "3.7488",
                "close": "3.7778",
                "mean": "3.7752",
                "previous": "3.7688",
            },
            "bid": {"open": "3.7684", "high": "3.7995", "low": "3.7484", "close": "3.7773"},
            "ask": {"open": "3.7687", "high": "3.7999", "low": "3.7489", "close": "3.7778"},
            "volume": "18892604.00",
            "open_interest": "3362551.00",
        },
        {
            "end_period_ts": 1797224400,
            "price": {
                "open": "3.7328",
                "high": "3.7497",
                "low": "3.7005",
                "close": "3.7018",
                "mean": "3.7271",
                "previous": "3.7329",
            },
            "bid": {"open": "3.7324", "high": "3.7493", "low": "3.7005", "close": "3.7012"},
            "ask": {"open": "3.7328", "high": "3.7498", "low": "3.7009", "close": "3.7017"},
            "volume": "8454331.00",
            "open_interest": "3289398.00",
        },
    ],
}

KALSHI_PERP_TRADES = {
    "cursor": "",
    "trades": [
        {
            "created_time": "2026-12-14T22:46:09.747144Z",
            "price": "3.6634",
            "count": "16.00",
            "ticker": "KXGOLDPERP",
            "taker_side": "ask",
        },
        {
            "created_time": "2026-12-14T22:46:20.748083Z",
            "price": "3.6700",
            "count": "4.00",
            "ticker": "KXGOLDPERP",
            "taker_side": "bid",
        },
    ],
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
    "data": [
        {"timestamp": 1733000000, "price": 0.40, "resolution_seconds": 3600},
        {"timestamp": 1733086400, "price": 0.45, "resolution_seconds": 3600},
    ],
    "pagination": {"limit": 500, "offset": 0, "has_more": False, "next_cursor": None},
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
    if path.startswith("/trade-api/v2/margin/"):
        if path.endswith("/candlesticks"):
            return KALSHI_PERP_CANDLES
        if path.endswith("/trades"):
            return KALSHI_PERP_TRADES
        if path.endswith("/markets"):
            tickers = str(params.get("tickers") or "").upper()
            if tickers and "KXGOLDPERP" not in tickers:
                return {"markets": []}
            return {"markets": [KALSHI_PERP_MARKET]}
        if "/margin/markets/" in path:
            ticker = path.rsplit("/", 1)[-1].upper()
            if ticker == "KXGOLDPERP":
                return {"market": dict(KALSHI_PERP_MARKET, ticker=ticker)}
            raise markets.MarketNotFoundError(f"no margin market {ticker}")
    if path.endswith("/candlesticks"):
        if "KXPRESNOMD-28" in path:
            return KALSHI_CANDIDATE_CANDLES
        return KALSHI_CANDLES
    if path.endswith("/markets/trades"):
        return KALSHI_TRADES
    if "/trade-api/v2/markets/" in path:
        ticker = path.rsplit("/", 1)[-1].upper()
        if ticker.startswith("KXPRESNOMD-28-"):
            return {"market": dict(KALSHI_CANDIDATE_MARKET, ticker=ticker)}
        market = dict(KALSHI_MARKET, ticker=ticker)
        return {"market": market}
    if "/trade-api/v2/events/" in path:
        event_ticker = path.rsplit("/", 1)[-1].upper()
        if event_ticker == "KXPRESNOMD-28":
            return KALSHI_CANDIDATE_EVENT
        if event_ticker == "KXGOLDPERP":
            # /events/<perps-ticker> redirects to /markets/<ticker> on the site.
            raise markets.MarketNotFoundError(f"no event {event_ticker}")
        return KALSHI_EVENT
    if path.endswith("/markets"):
        event = str(params.get("event_ticker") or "").upper()
        if event == "KXPRESNOMD-28":
            return {"markets": KALSHI_CANDIDATE_EVENT["event"]["markets"], "cursor": ""}
        series = params.get("series_ticker")
        if series:
            if str(series).upper() == "KXGOLDPERP":
                return {"markets": []}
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
    if host == "data-api.polymarket.com" and path.endswith("/v2/prices-history"):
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
        (
            KALSHI_CANDIDATE_EVENT_URL,
            "kalshi",
            "event",
            "event",
            "kxpresnomd-28",
        ),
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
        (KALSHI_PERP_URL, "kalshi", "perps", "market", "kxgoldperp"),
        (
            "https://kalshi.com/perps/KXGOLDPERP/",
            "kalshi",
            "perps",
            "market",
            "KXGOLDPERP",
        ),
        (
            "https://kalshi.com/perps/kxgoldperp?utm_source=share#price",
            "kalshi",
            "perps",
            "market",
            "kxgoldperp",
        ),
        (
            "https://kalshi.com/perps/markets/kxgoldperp",
            "kalshi",
            "perps",
            "market",
            "kxgoldperp",
        ),
        (
            "https://kalshi.com/perps/kxgoldperp/overview",
            "kalshi",
            "perps",
            "market",
            "kxgoldperp",
        ),
        (KALSHI_PERP_API_URL, "kalshi", "perps", "market", "KXGOLDPERP"),
        (
            "https://external-api.kalshi.com/trade-api/v2/margin/markets/KXGOLDPERP/candlesticks",
            "kalshi",
            "perps",
            "market",
            "KXGOLDPERP",
        ),
        (
            "https://external-api.kalshi.com/trade-api/v2/margin/markets?tickers=KXGOLDPERP",
            "kalshi",
            "perps",
            "market",
            "KXGOLDPERP",
        ),
        (
            "https://external-api.kalshi.com/trade-api/v2/margin/trades?ticker=KXGOLDPERP",
            "kalshi",
            "perps",
            "market",
            "KXGOLDPERP",
        ),
        (
            "https://kalshi.com/markets/kxgoldperp",
            "kalshi",
            "series",
            "series",
            "kxgoldperp",
        ),
        (
            "https://kalshi.com/events/kxgoldperp",
            "kalshi",
            "event",
            "event",
            "kxgoldperp",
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
            "https://data-api.polymarket.com/v2/prices-history?tokenId=tok-yes",
            "polymarket",
            "token",
            "token",
            "tok-yes",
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
        if path.endswith("/markets/trades"):
            return KALSHI_TRADES
        return kalshi_handler(url, params)

    recorder = install_http(monkeypatch, handler)
    result = markets.fetch(KALSHI_MARKET_URL)
    frame = result.frame
    assert frame["price"].tolist() == [0.42, 0.45]
    assert frame["volume"].tolist() == [12.0, 3.0]
    trades_calls = [call for call in recorder.calls if call[0].endswith("/markets/trades")]
    assert trades_calls[0][1]["ticker"] == "KXHIGHNY-24DEC31-T71"


def test_kalshi_new_schema_uses_bid_ask_and_previous_price(monkeypatch):
    def handler(url: str, params: dict):
        path = urllib.parse.urlparse(url).path
        if path.endswith("/candlesticks"):
            return {
                "candlesticks": [
                    {
                        "end_period_ts": 1733086400,
                        "price": {},
                        "volume_fp": "1.50",
                        "open_interest_fp": "10.00",
                        "yes_bid": {"close_dollars": "0.3000"},
                        "yes_ask": {"close_dollars": "0.3200"},
                    },
                    {
                        "end_period_ts": 1733000000,
                        "price": {"previous_dollars": "0.2500"},
                        "volume_fp": "0.00",
                        "open_interest_fp": "0.00",
                    },
                ]
            }
        return kalshi_handler(url, params)

    install_http(monkeypatch, handler)
    result = markets.fetch(KALSHI_MARKET_URL)
    assert result.frame["price"].tolist() == [0.25, 0.31]
    assert result.frame["volume"].tolist() == [0.0, 1.5]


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
        if path.endswith("/markets/trades"):
            return {"trades": []}
        return kalshi_handler(url, params)

    install_http(monkeypatch, handler)
    with pytest.raises(markets.MarketError, match="no price history"):
        markets.fetch(KALSHI_MARKET_URL)


# ---------------------------------------------------------------------------
# Kalshi perps (perpetual futures)
# ---------------------------------------------------------------------------
def test_kalshi_perps_fetch_normalizes_dollar_prices(monkeypatch):
    recorder = install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_PERP_URL)

    frame = result.frame
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.tz is not None
    assert frame.index.is_monotonic_increasing
    assert list(frame.columns) == ["price", "volume", "open_interest", "bid", "ask"]
    # Perps prices are USD per contract, not probabilities in [0, 1].
    assert frame["price"].tolist() == [3.7778, 3.7018]
    assert frame["volume"].tolist() == [18892604.0, 8454331.0]
    assert frame["open_interest"].tolist() == [3362551.0, 3289398.0]
    assert frame["bid"].tolist() == [3.7773, 3.7012]
    assert frame["ask"].tolist() == [3.7778, 3.7017]

    assert result.market.market_ticker == "KXGOLDPERP"
    assert result.market.event_ticker is None
    assert result.market.series_ticker is None
    assert result.meta["market_type"] == "perpetual"
    assert result.meta["price_unit"] == "USD per contract"
    assert result.meta["asset_class"] == "Metals"
    assert result.meta["underlying_ticker"] == "Metal.Index.1OZGOLD/USD"
    assert result.meta["contract_size"] == 0.001
    assert result.market.volume == 1223052494.0
    assert result.market.open_interest == 3147913.0

    candle_calls = [call for call in recorder.calls if call[0].endswith("/candlesticks")]
    assert candle_calls
    assert "/margin/markets/KXGOLDPERP/candlesticks" in candle_calls[0][0]
    assert candle_calls[0][1]["period_interval"] in {1, 60, 1440}


@pytest.mark.parametrize(
    "url",
    [
        KALSHI_PERP_URL,
        "https://kalshi.com/perps/KXGOLDPERP/",
        "https://kalshi.com/perps/kxgoldperp?utm_source=share#price",
        "https://kalshi.com/perps/markets/kxgoldperp",
        KALSHI_PERP_API_URL,
        ("https://external-api.kalshi.com/trade-api/v2/margin/markets/KXGOLDPERP/candlesticks"),
        "https://external-api.kalshi.com/trade-api/v2/margin/markets?tickers=KXGOLDPERP",
    ],
)
def test_kalshi_perps_url_variants_resolve(monkeypatch, url):
    install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(url)
    assert result.market.market_ticker == "KXGOLDPERP"
    assert result.meta["market_type"] == "perpetual"
    assert result.frame["price"].tolist() == [3.7778, 3.7018]


def test_kalshi_perps_trades_fallback(monkeypatch):
    def handler(url: str, params: dict):
        path = urllib.parse.urlparse(url).path
        if path.startswith("/trade-api/v2/margin/") and path.endswith("/candlesticks"):
            return {"ticker": "KXGOLDPERP", "candlesticks": []}
        return kalshi_handler(url, params)

    recorder = install_http(monkeypatch, handler)
    result = markets.fetch(KALSHI_PERP_URL)
    assert result.frame["price"].tolist() == [3.6634, 3.67]
    assert result.frame["volume"].tolist() == [16.0, 4.0]
    trade_calls = [call for call in recorder.calls if call[0].endswith("/margin/trades")]
    assert trade_calls
    assert trade_calls[0][1]["ticker"] == "KXGOLDPERP"


def test_kalshi_perps_market_page_falls_back_to_margin(monkeypatch):
    recorder = install_http(monkeypatch, kalshi_handler)
    result = markets.fetch("https://kalshi.com/markets/kxgoldperp")
    assert result.market.market_ticker == "KXGOLDPERP"
    assert result.meta["market_type"] == "perpetual"
    assert any(call[0].endswith("/margin/markets/KXGOLDPERP") for call in recorder.calls)


def test_kalshi_perps_event_page_falls_back_to_margin(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    result = markets.fetch("https://kalshi.com/events/kxgoldperp")
    assert result.market.market_ticker == "KXGOLDPERP"
    assert result.meta["market_type"] == "perpetual"


def test_kalshi_perps_volume_target(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_PERP_URL, series="volume")
    assert result.target == "volume"
    assert list(result.frame.columns)[0] == "volume"


def test_kalshi_perps_empty_history_is_a_clear_error(monkeypatch):
    def handler(url: str, params: dict):
        path = urllib.parse.urlparse(url).path
        if path.startswith("/trade-api/v2/margin/"):
            if path.endswith("/candlesticks"):
                return {"ticker": "KXGOLDPERP", "candlesticks": []}
            if path.endswith("/trades"):
                return {"trades": []}
        return kalshi_handler(url, params)

    install_http(monkeypatch, handler)
    with pytest.raises(markets.MarketError, match="perps market"):
        markets.fetch(KALSHI_PERP_URL)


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
    history_calls = [call for call in recorder.calls if "prices-history" in call[0]]
    assert history_calls[0][1]["tokenId"] == "tok-yes"


def test_polymarket_market_url_and_no_outcome(monkeypatch):
    recorder = install_http(monkeypatch, polymarket_handler)
    result = markets.fetch(POLY_MARKET_URL, outcome="no")
    assert result.market.token_id == "tok-no"
    assert result.market.outcome == "No"
    history_calls = [call for call in recorder.calls if "prices-history" in call[0]]
    assert history_calls[0][1]["tokenId"] == "tok-no"


def test_polymarket_unknown_outcome_is_rejected(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    with pytest.raises(markets.MarketError, match="available outcomes"):
        markets.fetch(POLY_EVENT_URL, outcome="maybe")


def test_polymarket_direct_token_url(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    result = markets.fetch("https://data-api.polymarket.com/v2/prices-history?tokenId=tok-yes")
    assert result.market.token_id == "tok-yes"
    assert result.frame["price"].tolist() == [0.40, 0.45]


def test_polymarket_retired_clob_url_is_rewritten(monkeypatch):
    recorder = install_http(monkeypatch, polymarket_handler)
    result = markets.fetch("https://clob.polymarket.com/prices-history?market=tok-yes")
    assert result.market.token_id == "tok-yes"
    history_calls = [call for call in recorder.calls if "prices-history" in call[0]]
    assert history_calls
    assert "data-api.polymarket.com/v2/prices-history" in history_calls[0][0]
    assert "clob.polymarket.com" not in history_calls[0][0]
    assert history_calls[0][1]["tokenId"] == "tok-yes"


def test_polymarket_request_uses_epoch_range_and_bucket(monkeypatch):
    recorder = install_http(monkeypatch, polymarket_handler)
    markets.fetch(
        POLY_EVENT_URL,
        start="2024-12-01T00:00:00Z",
        end="2024-12-02T00:00:00Z",
        interval="1h",
        limit=100,
    )
    history = [call for call in recorder.calls if "prices-history" in call[0]][0]
    params = history[1]
    assert params["tokenId"] == "tok-yes"
    assert params["start"] == 1733011200
    assert params["end"] == 1733097600
    assert params["bucketSeconds"] == 3600
    assert "interval" not in params
    assert "market" not in params


def test_polymarket_long_range_uses_interval_max(monkeypatch):
    recorder = install_http(monkeypatch, polymarket_handler)
    markets.fetch(
        POLY_EVENT_URL,
        start="2020-01-01T00:00:00Z",
        end="2024-12-02T00:00:00Z",
        limit=100,
    )
    history = [call for call in recorder.calls if "prices-history" in call[0]][0]
    assert history[1]["interval"] == "max"
    assert history[1]["bucketSeconds"] >= 600
    assert "start" not in history[1] or history[1]["start"] > 0


def test_polymarket_follows_cursor_pagination(monkeypatch):
    seen_cursors = []

    def handler(url: str, params: dict):
        if url.endswith("/prices-history"):
            seen_cursors.append(params.get("cursor"))
            if not params.get("cursor"):
                return {
                    "data": [{"timestamp": 1733000000, "price": 0.40}],
                    "pagination": {
                        "limit": 500,
                        "offset": 0,
                        "has_more": True,
                        "next_cursor": "next-page",
                    },
                }
            return {
                "data": [{"timestamp": 1733086400, "price": 0.45}],
                "pagination": {
                    "limit": 500,
                    "offset": 1,
                    "has_more": False,
                    "next_cursor": None,
                },
            }
        return polymarket_handler(url, params)

    install_http(monkeypatch, handler)
    result = markets.fetch(POLY_EVENT_URL)
    assert seen_cursors == [None, "next-page"]
    assert result.frame["price"].tolist() == [0.40, 0.45]


def test_retired_clob_price_history_reports_migration(monkeypatch):
    body = json.dumps(
        {
            "error": "CLOB price history has been retired",
            "migration": "https://data-api.polymarket.com/v2/prices-history",
            "docs": "https://docs.polymarket.com/market-data/prices-order-books",
        }
    ).encode()

    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 410, "Gone", None, io.BytesIO(body))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(
        markets.MarketError,
        match="retired.*data-api\\.polymarket\\.com/v2/prices-history",
    ):
        markets._get_json(
            "https://clob.polymarket.com/prices-history",
            retries=0,
            service="Polymarket CLOB",
        )


def test_polymarket_volume_is_not_invented(monkeypatch):
    install_http(monkeypatch, polymarket_handler)
    with pytest.raises(markets.MarketError, match="no per-point volume"):
        markets.fetch(POLY_EVENT_URL, series="volume")


def test_polymarket_empty_history_is_a_clear_error(monkeypatch):
    def handler(url: str, params: dict):
        if url.endswith("/prices-history"):
            return {"data": [], "pagination": {"has_more": False}}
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
        def __init__(self):
            self.sent = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            if self.sent:
                return b""
            self.sent = True
            return b"<html>not json</html>"

    def fake_urlopen(request, timeout=None):
        seen["headers"] = request.headers
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(markets.MarketError, match="invalid JSON"):
        markets._get_json("https://example.com/api", retries=0, service="Kalshi")
    assert "tfa/" in seen["headers"].get("User-agent", "")


def test_market_json_recursion_errors_become_market_errors(monkeypatch):
    class Response:
        def __init__(self):
            self.sent = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            if self.sent:
                return b""
            self.sent = True
            return b'{"a": 1}'

    def fake_urlopen(request, timeout=None):
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        markets.json,
        "loads",
        lambda *a, **k: (_ for _ in ()).throw(RecursionError("deep")),
    )
    with pytest.raises(markets.MarketError, match="invalid JSON"):
        markets._get_json("https://example.com/api", retries=0, service="Kalshi")
    assert markets._error_text('{"a": 1}') == '{"a": 1}'


def test_market_json_huge_int_becomes_market_error(monkeypatch):
    class Response:
        def __init__(self):
            self.sent = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            if self.sent:
                return b""
            self.sent = True
            return b'{"y": ' + b"9" * 5000 + b"}"

    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout=None: Response())
    with pytest.raises(markets.MarketError, match="invalid JSON"):
        markets._get_json("https://example.com/api", retries=0, service="Kalshi")
    assert markets._error_text('{"y": ' + "9" * 5000 + "}").startswith('{"y"')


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


def test_load_data_auto_detects_kalshi_perps(monkeypatch):
    """The exact URL from the original failure must load a valid mock frame."""
    install_http(monkeypatch, kalshi_handler)
    series = load_data("https://kalshi.com/perps/kxgoldperp")
    assert series.targets == ["price"]
    assert series.meta["source_type"] == "market"
    assert series.meta["market"]["provider"] == "kalshi"
    assert series.meta["market"]["market_type"] == "perpetual"
    assert series.meta["market"]["market_ticker"] == "KXGOLDPERP"
    assert series.n == 2
    assert list(series.frame.columns) == ["price"]
    assert series.frame["price"].notna().all()
    assert float(series.frame["price"].min()) >= 0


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


def test_close_price_accepts_zero_probability():
    assert markets._close_price({"close_dollars": "0.0000"}) == 0.0
    assert markets._close_price({"close_dollars": 0, "close": 50}) == 0.0
    frame = markets._candle_frame(
        [
            {
                "end_period_ts": 1733086400,
                "price": {"close_dollars": "0.0000"},
            }
        ]
    )
    assert len(frame) == 1
    assert frame["price"].iloc[0] == 0.0


def test_trades_fallback_respects_requested_window(monkeypatch):
    def kalshi_window_handler(url: str, params: dict):
        path = urllib.parse.urlparse(url).path
        if path.endswith("/candlesticks"):
            return {"candlesticks": []}
        return kalshi_handler(url, params)

    install_http(monkeypatch, kalshi_window_handler)
    frame = markets.fetch(
        KALSHI_MARKET_URL,
        start="2024-12-01T12:00:00Z",
        end="2024-12-02T12:00:00Z",
    )
    assert len(frame.frame) == 1
    assert (
        pd.Timestamp("2024-12-01T12:00:00Z")
        <= frame.frame.index[0]
        <= pd.Timestamp("2024-12-02T12:00:00Z")
    )
    with pytest.raises(markets.MarketError, match="no price history"):
        markets.fetch(
            KALSHI_MARKET_URL,
            start="2024-12-03T00:00:00Z",
            end="2024-12-04T00:00:00Z",
        )

    def perps_window_handler(url: str, params: dict):
        path = urllib.parse.urlparse(url).path
        if path.endswith("/candlesticks") and "/margin/" in path:
            return {"candlesticks": []}
        return kalshi_handler(url, params)

    install_http(monkeypatch, perps_window_handler)
    perps = markets.fetch(
        KALSHI_PERP_URL,
        start="2026-12-14T00:00:00Z",
        end="2026-12-15T00:00:00Z",
    )
    assert len(perps.frame) == 2
    with pytest.raises(markets.MarketError, match="no price history"):
        markets.fetch(
            KALSHI_PERP_URL,
            start="2026-12-15T00:00:00Z",
            end="2026-12-15T23:00:00Z",
        )


def test_history_bare_price_is_cents():
    frame = markets._history_frame(
        [
            {"created_time": "2024-12-01T00:00:00Z", "price": 1},
            {"created_time": "2024-12-01T01:00:00Z", "price_dollars": "1.00"},
            {"created_time": "2024-12-01T02:00:00Z", "price": 50},
        ]
    )
    assert frame["price"].tolist() == pytest.approx([0.01, 1.0, 0.5])


def test_invalid_kalshi_secret_path_is_market_error(monkeypatch):
    monkeypatch.setenv("KALSHI_API_KEY", "key-id")
    monkeypatch.setenv("KALSHI_API_SECRET", "~nosuchuser_tfa_xyz/key.pem")
    with pytest.raises(markets.MarketError, match="KALSHI_API_SECRET"):
        markets._kalshi_headers("GET", "/trade-api/v2/markets")


def test_price_to_prob_is_field_aware():
    assert markets._price_to_prob(1, cents=True) == pytest.approx(0.01)
    assert markets._price_to_prob(50, cents=True) == pytest.approx(0.5)
    assert markets._price_to_prob("1.00", cents=False) == pytest.approx(1.0)
    assert markets._market_probability({"last_price": 1}) == pytest.approx(0.01)
    assert markets._market_probability({"last_price_dollars": "1.00"}) == pytest.approx(1.0)
    frame = markets._history_frame([{"created_time": "2024-12-01T00:00:00Z", "yes_price": 1}])
    assert frame["price"].iloc[0] == pytest.approx(0.01)


def test_market_numeric_helpers_handle_edge_values():
    assert markets._num("inf") is None
    assert markets._num("-Infinity") is None
    assert markets._num("NaN") is None
    stamp = markets._to_datetime("1700000000")
    assert stamp is not None
    assert (stamp.year, stamp.month, stamp.day) == (2023, 11, 14)
    frame = markets._candle_frame(
        [
            {
                "end_period_ts": 1733086400,
                "price": {"close_dollars": "0.5000"},
                "volume": "0",
                "volume_fp": "99",
            }
        ]
    )
    assert frame["volume"].iloc[0] == 0.0


def test_kalshi_candidate_event_url_returns_all_active_contracts(monkeypatch):
    recorder = install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_CANDIDATE_EVENT_URL, limit=20, candidates="all")
    assert result.target == "all"
    assert list(result.frame.columns) == [
        "Jon Ossoff",
        "Gavin Newsom",
        "Pete Buttigieg",
        "Alexandria Ocasio-Cortez",
    ]
    assert result.meta["multi_series"] is True
    assert result.meta["candidate_count"] == 4
    assert result.meta["candidate_markets"][0]["implied_probability"] == pytest.approx(0.23)
    assert len([call for call in recorder.calls if call[0].endswith("/candlesticks")]) == 4


def test_kalshi_candidate_event_defaults_to_three_contracts(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_CANDIDATE_EVENT_URL, limit=20)
    assert result.meta["candidate_count"] == 3
    assert list(result.frame.columns) == ["Jon Ossoff", "Gavin Newsom", "Pete Buttigieg"]


def test_kalshi_candidate_event_url_can_limit_candidates(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    result = markets.fetch(KALSHI_CANDIDATE_EVENT_URL, limit=20, candidates=3)
    assert list(result.frame.columns) == ["Jon Ossoff", "Gavin Newsom", "Pete Buttigieg"]
    assert result.frame.shape == (4, 3)


def test_kalshi_candidate_event_skips_contracts_without_history(monkeypatch):
    def handler(url: str, params: dict) -> dict:
        dead = params.get("ticker") == "KXPRESNOMD-28-PB" or "KXPRESNOMD-28-PB" in url
        if dead and url.endswith(("/candlesticks", "/markets/trades")):
            return {"candlesticks": [], "trades": []}
        return kalshi_handler(url, params)

    install_http(monkeypatch, handler)
    result = markets.fetch(KALSHI_CANDIDATE_EVENT_URL, limit=20)
    assert list(result.frame.columns) == [
        "Jon Ossoff",
        "Gavin Newsom",
        "Alexandria Ocasio-Cortez",
    ]
    assert result.meta["candidate_count"] == 3
    assert [row["ticker"] for row in result.meta["skipped_candidates"]] == ["KXPRESNOMD-28-PB"]


def test_kalshi_candidate_event_backfills_when_candidate_is_empty(monkeypatch):
    """A dead top contract must not reduce the requested chart count."""

    def handler(url: str, params: dict) -> dict:
        dead = params.get("ticker") == "KXPRESNOMD-28-JOSS" or "KXPRESNOMD-28-JOSS" in url
        if dead and url.endswith(("/candlesticks", "/markets/trades")):
            return {"candlesticks": [], "trades": []}
        return kalshi_handler(url, params)

    install_http(monkeypatch, handler)
    result = markets.fetch(KALSHI_CANDIDATE_EVENT_URL, limit=20, candidates=3)
    assert list(result.frame.columns) == [
        "Gavin Newsom",
        "Pete Buttigieg",
        "Alexandria Ocasio-Cortez",
    ]
    assert result.meta["candidate_count"] == 3


def test_data_load_candidate_event_auto_selects_all(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    series = load_data(KALSHI_CANDIDATE_EVENT_URL, market_candidates="all")
    assert series.targets == [
        "Jon Ossoff",
        "Gavin Newsom",
        "Pete Buttigieg",
        "Alexandria Ocasio-Cortez",
    ]
    assert series.meta["market"]["multi_series"] is True


def test_data_load_candidate_event_defaults_to_three(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    series = load_data(KALSHI_CANDIDATE_EVENT_URL)
    assert len(series.targets) == 3


def test_data_load_candidate_event_respects_limit(monkeypatch):
    install_http(monkeypatch, kalshi_handler)
    series = load_data(KALSHI_CANDIDATE_EVENT_URL, market_candidates=3)
    assert series.frame.shape == (4, 3)


def test_three_candidate_histories_render_as_timelines():
    from io import StringIO

    from rich.console import Console

    from tfa.render import print_forecast

    results = []
    for i, candidate in enumerate(("Alexandria Ocasio-Cortez", "Jon Ossoff", "Gavin Newsom")):
        history_values = [0.1 + (i * 0.1) + j * 0.02 for j in range(12)]
        results.append(
            {
                "model": "auto:latest",
                "engine": "auto",
                "target": candidate,
                "horizon": 2,
                "freq": "D",
                "data": {"rows": 12, "span": "t0 → t11"},
                "market": {"multi_series": True, "status": "active"},
                "history": {
                    "timestamps": [f"2026-01-{j + 1:02d}" for j in range(12)],
                    "values": history_values,
                },
                "forecast": [
                    {"timestamp": "2026-01-13", "value": history_values[-1] + 0.01},
                    {"timestamp": "2026-01-14", "value": history_values[-1] + 0.02},
                ],
                "values": [history_values[-1] + 0.01, history_values[-1] + 0.02],
                "metrics": {},
                "warnings": [],
            }
        )
    output = StringIO()
    print_forecast(Console(file=output, force_terminal=False, width=120), {"results": results})
    text = output.getvalue()
    for candidate in ("Alexandria Ocasio-Cortez", "Jon Ossoff", "Gavin Newsom"):
        assert candidate in text
    assert text.count("Legend:") == 1
    assert "Jon Ossoff" in text
    assert "Gavin Newsom" in text
