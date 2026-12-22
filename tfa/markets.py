"""Read-only market data adapters for Kalshi and Polymarket.

Point :func:`tfa.data.load_data` at a public Kalshi or Polymarket URL and the
market is resolved through the official public APIs, then converted into a
normal ``timestamp -> value`` time series.  Nothing in this module can place,
amend or cancel an order.

Public surface
--------------
``detect`` / ``is_market_url``
    Recognise Kalshi and Polymarket pages and API URLs.
``resolve``
    Turn a URL into a :class:`Market` (ticker, token id, title, dates).
``fetch`` / ``fetch_market``
    Return a :class:`MarketSeries` whose frame has a ``DatetimeIndex`` and
    numeric ``price`` (probability in ``[0, 1]``), plus ``volume`` and
    ``open_interest`` where the venue exposes them.

The functions accept ``timeout`` and ``retries`` and always send an explicit
User-Agent.  Public market reads need no credentials.  Optional Kalshi RSA
credentials may be supplied through ``KALSHI_API_KEY`` + ``KALSHI_API_SECRET``
for deployments where even public history is keyed; see ``RATE_LIMIT_NOTE``.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

USER_AGENT = "tfa/0.1 (time-series forecasting; read-only market data)"

KALSHI_API_BASE = "https://api.elections.kalshi.com/trade-api/v2"
# Perps (perpetual futures / "margin" in the API) live under /margin on a
# separate REST host.  The event-contract host above also serves these
# read-only endpoints, but the documented production host is used by default.
KALSHI_MARGIN_API_BASE = "https://external-api.kalshi.com/trade-api/v2"
POLYMARKET_GAMMA_BASE = "https://gamma-api.polymarket.com"
POLYMARKET_DATA_BASE = "https://data-api.polymarket.com"

KALSHI_HOSTS = {
    "kalshi.com",
    "www.kalshi.com",
    "api.kalshi.com",
    "api.elections.kalshi.com",
    "external-api.kalshi.com",
    "external-api.demo.kalshi.co",
    "trading-api.kalshi.com",
    "demo-api.kalshi.co",
}
POLYMARKET_HOSTS = {
    "polymarket.com",
    "www.polymarket.com",
    "gamma-api.polymarket.com",
    "clob.polymarket.com",
    "data-api.polymarket.com",
}

DEFAULT_TIMEOUT = 15.0
DEFAULT_RETRIES = 2
MAX_RESPONSE_BYTES = 25 * 1024 * 1024
DEFAULT_LIMIT = 1000
DEFAULT_CANDIDATES = 3
MAX_LIMIT = 5000
MAX_PAGES = 5
PAGE_LIMIT = 200
POLYMARKET_PAGE_LIMIT = 500
POLYMARKET_MAX_PAGES = 10
POLYMARKET_MAX_RANGE = timedelta(days=14)
KALSHI_PERIODS = (1, 60, 1440)
_RETRY_STATUS = {429, 500, 502, 503, 504}
_MARKET_TICKER = re.compile(r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+){2,}$")
_EVENT_TICKER = re.compile(r"^[A-Za-z0-9]+-[A-Za-z0-9]+$")

RATE_LIMIT_NOTE = (
    "Public read-only data; tfa never sends orders. Kalshi's trading API is "
    "documented around 10 requests/s per key/IP; Polymarket Gamma/Data limits "
    "are per endpoint and can change. Poll live markets gently (>=30s) and use "
    "--market-limit to keep history requests small."
)


class MarketError(ValueError):
    """A market URL or public market API response could not be used."""


class MarketNotFoundError(MarketError):
    """The market/event/series does not exist (HTTP 404)."""


@dataclass(frozen=True)
class MarketRef:
    """A parsed Kalshi or Polymarket URL."""

    provider: str
    url: str
    kind: str = "page"
    market: str | None = None
    event: str | None = None
    series: str | None = None
    token: str | None = None

    def describe(self) -> str:
        parts = [self.provider, self.kind]
        for key in ("series", "event", "market", "token"):
            value = getattr(self, key)
            if value:
                parts.append(f"{key}={value}")
        return " ".join(parts)


@dataclass
class Market:
    """A resolved tradable market/outcome."""

    provider: str
    market_id: str
    title: str
    url: str
    market_ticker: str | None = None
    event_ticker: str | None = None
    series_ticker: str | None = None
    token_id: str | None = None
    outcome: str | None = None
    status: str | None = None
    open_time: datetime | None = None
    close_time: datetime | None = None
    volume: float | None = None
    liquidity: float | None = None
    open_interest: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def as_meta(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "market_id": self.market_id,
            "title": self.title,
            "market_ticker": self.market_ticker,
            "event_ticker": self.event_ticker,
            "series_ticker": self.series_ticker,
            "token_id": self.token_id,
            "outcome": self.outcome,
            "status": self.status,
            "open_time": _iso(self.open_time),
            "close_time": _iso(self.close_time),
            "volume": self.volume,
            "liquidity": self.liquidity,
            "open_interest": self.open_interest,
            **self.meta,
        }


@dataclass
class MarketSeries:
    """A normalized market history ready for ``tfa.data.load_data``."""

    frame: pd.DataFrame
    market: Market
    target: str = "price"

    @property
    def source(self) -> str:
        return self.market.url

    @property
    def meta(self) -> dict[str, Any]:
        return {
            **self.market.as_meta(),
            "series": self.target,
            "points": int(len(self.frame)),
            "read_only": True,
            "rate_limits": RATE_LIMIT_NOTE,
        }


# ---------------------------------------------------------------------------
# URL detection
# ---------------------------------------------------------------------------
def _host(parsed: urllib.parse.ParseResult) -> str:
    return (parsed.hostname or "").lower()


def _segments(parsed: urllib.parse.ParseResult) -> list[str]:
    raw = parsed.path.strip("/")
    return [urllib.parse.unquote(piece) for piece in raw.split("/") if piece]


def _query(parsed: urllib.parse.ParseResult) -> dict[str, str]:
    values = urllib.parse.parse_qs(parsed.query)
    return {key.lower(): items[-1] for key, items in values.items() if items}


def _is_market_ticker(value: str | None) -> bool:
    if not value or not _MARKET_TICKER.match(value):
        return False
    if any(char.isupper() for char in value):
        return True
    # Market pages also contain human-readable slugs. Kalshi tickers carry a
    # date/strike segment such as "-24DEC31" or "-25JAN0117-T71".
    return bool(re.search(r"-\d{1,2}[a-z]{3}\d{2,4}(?:-|$)", value, re.IGNORECASE))


def _is_event_ticker(value: str | None) -> bool:
    return bool(value and _EVENT_TICKER.match(value))


def _detect_kalshi(url: str, parsed: urllib.parse.ParseResult) -> MarketRef:
    segments = _segments(parsed)
    query = _query(parsed)
    market = event = series = token = None
    kind = "page"

    if "trade-api" in segments or "v2" in segments:
        try:
            start = segments.index("v2") + 1
        except ValueError:
            start = segments.index("trade-api") + 1
        rest = segments[start:]
        head = rest[0].lower() if rest else ""
        if head == "margin" and len(rest) >= 2:
            # Perps REST namespace: /margin/markets[/<ticker>], /margin/trades.
            section = rest[1].lower()
            if section in {"markets", "market"}:
                if len(rest) >= 3 and rest[2].lower() not in {"candlesticks", "trades"}:
                    market = rest[2]
                    kind = "perps"
                else:
                    market = (
                        query.get("ticker")
                        or query.get("tickers")
                        or query.get("market_ticker")
                        or query.get("market")
                    )
                    kind = "perps" if market else "page"
            elif section == "trades":
                market = query.get("ticker") or query.get("market_ticker") or query.get("market")
                kind = "perps" if market else "page"
        elif head in {"markets", "market"} and len(rest) >= 2:
            market = rest[1]
            kind = "market"
        elif head in {"events", "event"} and len(rest) >= 2:
            event = rest[1]
            kind = "event"
        elif head == "series" and len(rest) >= 4 and rest[2] == "markets":
            series = rest[1]
            market = rest[3]
            kind = "market"
        elif head == "series" and len(rest) >= 2:
            series = rest[1]
            kind = "series"
    elif _host(parsed).endswith("kalshi.com") and segments:
        head = segments[0].lower()
        if head == "perps":
            if len(segments) >= 2:
                candidate = segments[1]
                lowered = candidate.lower()
                if lowered in {"categories", "explore"}:
                    kind = "page"
                elif lowered in {"markets", "market"} and len(segments) >= 3:
                    market, kind = segments[2], "perps"
                elif lowered in {"markets", "market", "series"}:
                    kind = "page"
                else:
                    market, kind = candidate, "perps"
            else:
                # The perps index has no single market; query params may still
                # name one (for example ?ticker=KXGOLDPERP).
                kind = "perps"
        elif head in {"markets", "market"}:
            if len(segments) == 2:
                candidate = segments[1]
                if _is_market_ticker(candidate):
                    market, kind = candidate, "market"
                elif _is_event_ticker(candidate):
                    event, kind = candidate, "event"
                else:
                    series, kind = candidate, "series"
            elif len(segments) >= 3:
                series = segments[1]
                candidate = segments[-1]
                if _is_market_ticker(candidate):
                    market = candidate
                    kind = "market"
                elif _is_event_ticker(candidate):
                    event = candidate
                    kind = "event"
                else:
                    kind = "page"
        elif head in {"events", "event"} and len(segments) >= 2:
            event, kind = segments[1], "event"
        elif head in {"series"} and len(segments) >= 2:
            series, kind = segments[1], "series"
        elif head in {"s", "m", "share", "r"}:
            kind = "short"

    market = (
        market
        or query.get("market_ticker")
        or query.get("market")
        or query.get("ticker")
        or query.get("tickers")
    )
    if market and "," in market:
        market = market.split(",", 1)[0].strip()
    event = event or query.get("event_ticker") or query.get("event")
    series = series or query.get("series_ticker") or query.get("series")
    token = query.get("token_id") or query.get("token")
    if kind != "perps":
        if market and _is_market_ticker(market):
            kind = "market"
        elif event:
            kind = "event"
        elif series:
            kind = "series"
    return MarketRef(
        provider="kalshi",
        url=url,
        kind=kind,
        market=market,
        event=event,
        series=series,
        token=token,
    )


def _detect_polymarket(url: str, parsed: urllib.parse.ParseResult) -> MarketRef:
    host = _host(parsed)
    segments = _segments(parsed)
    fragment = parsed.fragment.strip("/")
    if fragment:
        segments.extend(piece for piece in fragment.split("/") if piece)
    query = _query(parsed)
    market = event = token = None
    kind = "page"

    if host in {"polymarket.com", "www.polymarket.com"}:
        if segments:
            head = segments[0].lower()
            if head in {"event", "events"} and len(segments) >= 2:
                event, kind = segments[1], "event"
                if len(segments) >= 3:
                    market = segments[2]
                    kind = "market"
            elif head in {"market", "markets"} and len(segments) >= 2:
                market, kind = segments[1], "market"
            elif head in {"s", "share", "r"}:
                kind = "short"
        market = market or query.get("market") or query.get("slug")
        event = event or query.get("event")
    elif host == "gamma-api.polymarket.com":
        if segments and segments[0] == "markets":
            kind = "market"
            if len(segments) >= 2:
                market = segments[1]
            else:
                market = (
                    query.get("slug")
                    or query.get("id")
                    or query.get("condition_ids")
                    or query.get("condition_id")
                )
        elif segments and segments[0] == "events":
            kind = "event"
            if len(segments) >= 2:
                event = segments[1]
            else:
                event = query.get("slug") or query.get("id")
        token = query.get("clob_token_ids") or query.get("clob_token_id")
    elif host in {"data-api.polymarket.com", "clob.polymarket.com"} and (
        "prices-history" in segments or "prices_history" in segments
    ):
        # The CLOB path is retired but still accepted as an input URL; the
        # adapter rewrites it to the data-api endpoint.
        kind = "token"
        token = (
            query.get("tokenid")
            or query.get("token_id")
            or query.get("token")
            or query.get("market")
        )

    if token:
        kind = "token" if not market else kind
    elif market:
        kind = "market"
    elif event:
        kind = "event"
    return MarketRef(
        provider="polymarket",
        url=url,
        kind=kind,
        market=market,
        event=event,
        token=token,
    )


def detect(source: Any) -> MarketRef | None:
    """Return a :class:`MarketRef` for a Kalshi/Polymarket URL, else ``None``."""
    if not isinstance(source, str):
        return None
    text = source.strip()
    if not text.lower().startswith(("http://", "https://")):
        return None
    parsed = urllib.parse.urlparse(text)
    host = _host(parsed)
    if host in KALSHI_HOSTS or host.endswith(".kalshi.com"):
        return _detect_kalshi(text, parsed)
    if host in POLYMARKET_HOSTS or host.endswith(".polymarket.com"):
        return _detect_polymarket(text, parsed)
    return None


def is_market_url(source: Any) -> bool:
    """True when ``source`` is a Kalshi or Polymarket URL."""
    return detect(source) is not None


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------
def _env_base(name: str, default: str) -> str:
    return os.environ.get(name, default).strip().rstrip("/")


def _short_url(url: str, limit: int = 120) -> str:
    return url if len(url) <= limit else url[: limit - 1] + "…"


def _sleep(attempt: int) -> None:
    time.sleep(min(2.0**attempt, 8.0))


def _error_text(body: str) -> str:
    if not body:
        return ""
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return body.strip()[:300]
    if isinstance(payload, dict):
        for key in ("error", "message", "detail", "error_message"):
            value = payload.get(key)
            if value:
                text = str(value)[:300]
                migration = payload.get("migration")
                if migration:
                    text = f"{text} (migration: {migration})"
                return text
    return body.strip()[:300]


def _get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
    service: str = "market",
) -> Any:
    """GET a JSON document with retries and a descriptive error on failure."""
    if params:
        clean = {key: value for key, value in params.items() if value is not None}
        if clean:
            url = f"{url}?{urllib.parse.urlencode(clean)}"
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    request_headers.update(headers or {})
    attempts = max(0, int(retries)) + 1
    last_error = ""
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers=request_headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_RESPONSE_BYTES:
                        raise MarketError(
                            f"{service} API response exceeds "
                            f"{MAX_RESPONSE_BYTES // (1024 * 1024)} MB limit for "
                            f"{_short_url(url)}"
                        )
                    chunks.append(chunk)
                raw = b"".join(chunks)
            text = raw.decode("utf-8", errors="replace")
            if not text.strip():
                return {}
            try:
                return json.loads(text)
            except (ValueError, RecursionError) as exc:
                raise MarketError(
                    f"{service} API returned invalid JSON for {_short_url(url)}: {text[:200]!r}"
                ) from exc
        except urllib.error.HTTPError as exc:
            body = exc.read(MAX_RESPONSE_BYTES).decode("utf-8", errors="replace")
            if exc.code in _RETRY_STATUS and attempt + 1 < attempts:
                _sleep(attempt)
                continue
            message = _error_text(body) or str(exc.reason)
            error = MarketNotFoundError if exc.code == 404 else MarketError
            raise error(
                f"{service} API returned HTTP {exc.code} for {_short_url(url)}: {message}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            last_error = str(reason)
            if attempt + 1 < attempts:
                _sleep(attempt)
                continue
    raise MarketError(
        f"cannot reach the {service} API ({_short_url(url)}): {last_error}. "
        "Check your network connection — market data is read-only public data."
    )


def _kalshi_base() -> str:
    return _env_base("KALSHI_API_BASE", KALSHI_API_BASE)


def _kalshi_margin_base() -> str:
    return _env_base("KALSHI_MARGIN_API_BASE", KALSHI_MARGIN_API_BASE)


def _gamma_base() -> str:
    return _env_base("POLYMARKET_GAMMA_BASE", POLYMARKET_GAMMA_BASE)


def _data_base() -> str:
    return _env_base("POLYMARKET_DATA_BASE", POLYMARKET_DATA_BASE)


def _private_key_material(secret: str) -> str:
    try:
        path = Path(secret).expanduser()
    except (OSError, RuntimeError, ValueError) as exc:
        raise MarketError(f"invalid KALSHI_API_SECRET path: {exc}") from exc
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except OSError:
        pass
    if "BEGIN" in secret:
        return secret.replace("\\n", "\n")
    try:
        decoded = base64.b64decode(secret, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return secret
    return decoded


def _kalshi_headers(method: str, path: str) -> dict[str, str]:
    """Optional RSA-PSS auth; public market reads normally need no key."""
    key_id = os.environ.get("KALSHI_API_KEY", "").strip()
    secret = os.environ.get("KALSHI_API_SECRET", "").strip()
    if not key_id or not secret:
        return {}
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise MarketError(
            "KALSHI_API_KEY/KALSHI_API_SECRET are set but the optional "
            "'cryptography' package is missing; install it or unset the "
            "credentials (public market reads usually work without keys)."
        ) from exc
    timestamp = str(int(time.time() * 1000))
    message = f"{timestamp}{method}{path}".encode()
    try:
        private_key = serialization.load_pem_private_key(
            _private_key_material(secret).encode(), password=None
        )
        signature = private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
    except (ValueError, TypeError) as exc:
        raise MarketError(f"could not load the Kalshi API secret: {exc}") from exc
    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        "KALSHI-ACCESS-TIMESTAMP": timestamp,
    }


def _kalshi_get(
    path: str,
    params: dict[str, Any] | None = None,
    *,
    timeout: float,
    retries: int,
) -> Any:
    base = _kalshi_base()
    sign_path = urllib.parse.urlparse(base).path.rstrip("/") + path
    return _get_json(
        f"{base}{path}",
        params=params,
        headers=_kalshi_headers("GET", sign_path),
        timeout=timeout,
        retries=retries,
        service="Kalshi",
    )


def _kalshi_margin_get(
    path: str,
    params: dict[str, Any] | None = None,
    *,
    timeout: float,
    retries: int,
) -> Any:
    """Read-only GET against the perps/margin namespace (public data)."""
    base = _kalshi_margin_base()
    sign_path = urllib.parse.urlparse(base).path.rstrip("/") + path
    return _get_json(
        f"{base}{path}",
        params=params,
        headers=_kalshi_headers("GET", sign_path),
        timeout=timeout,
        retries=retries,
        service="Kalshi perps",
    )


def _gamma_get(
    path: str,
    params: dict[str, Any] | None = None,
    *,
    timeout: float,
    retries: int,
) -> Any:
    return _get_json(
        f"{_gamma_base()}{path}",
        params=params,
        timeout=timeout,
        retries=retries,
        service="Polymarket Gamma",
    )


def _data_get(
    path: str,
    params: dict[str, Any] | None = None,
    *,
    timeout: float,
    retries: int,
) -> Any:
    return _get_json(
        f"{_data_base()}{path}",
        params=params,
        timeout=timeout,
        retries=retries,
        service="Polymarket Data",
    )


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------
def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _first_num(*values: Any) -> float | None:
    for value in values:
        number = _num(value)
        if number is not None:
            return number
    return None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            return [piece.strip() for piece in text.split(",") if piece.strip()]
        return parsed if isinstance(parsed, list) else [parsed]
    return [value]


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _to_datetime(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit() and len(text.lstrip("-")) >= 9:
            value = float(text)
    if isinstance(value, (int, float)):
        seconds = float(value)
        if not math.isfinite(seconds):
            return None
        if abs(seconds) > 1e11:
            seconds /= 1000.0
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if stamp is pd.NaT:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.to_pydatetime()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _price_to_prob(value: Any, *, cents: bool | None = None) -> float | None:
    number = _num(value)
    if number is None:
        return None
    if cents is True or cents is None and number > 1.0:
        number /= 100.0
    return min(1.0, max(0.0, number))


def _close_price(obj: Any, *, cents: bool = True) -> float | None:
    """Extract a probability from an old (cents) or new (dollars) price object."""
    if isinstance(obj, dict):
        value: float | None = None
        for key, key_is_cents in (
            ("close_dollars", False),
            ("mean_dollars", False),
            ("previous_dollars", False),
            ("last_dollars", False),
            ("close", True),
            ("mean", True),
            ("previous", True),
            ("last", True),
        ):
            number = _num(obj.get(key))
            if number is not None:
                value = number
                cents = cents and key_is_cents
                break
        if value is None:
            return None
    else:
        value = _num(obj)
        if value is None:
            return None
    if cents:
        value /= 100.0
    return min(1.0, max(0.0, value))


def _market_active(market: dict[str, Any]) -> bool:
    status = str(market.get("status") or "").lower()
    if status in {"closed", "settled", "finalized", "resolved", "expired"}:
        return False
    return market.get("closed") is not True


def _market_rank(market: dict[str, Any]) -> tuple[int, float, float]:
    volume = (
        _first_num(
            market.get("volume"),
            market.get("volume_fp"),
            market.get("volume24hr"),
            market.get("volume_24h_fp"),
        )
        or 0.0
    )
    liquidity = (
        _first_num(
            market.get("liquidity"),
            market.get("liquidityNum"),
            market.get("open_interest"),
            market.get("open_interest_fp"),
        )
        or 0.0
    )
    return (1 if _market_active(market) else 0, volume, liquidity)


def _pick_market(markets: list[Any], *, market: str | None = None) -> dict[str, Any]:
    valid = [item for item in markets if isinstance(item, dict)]
    if market:
        wanted = market.lower()
        matches = [
            item
            for item in valid
            if str(item.get("ticker") or item.get("slug") or item.get("id") or "").lower() == wanted
        ]
        if matches:
            return matches[0]
        token_matches = [
            item
            for item in valid
            if wanted in {str(token).lower() for token in _as_list(item.get("clobTokenIds"))}
        ]
        if token_matches:
            return token_matches[0]
        raise MarketNotFoundError(f"no market matching {market!r} in the API response")
    if not valid:
        raise MarketNotFoundError("the API response contains no markets")
    return max(valid, key=_market_rank)


# ---------------------------------------------------------------------------
# Kalshi resolution and history
# ---------------------------------------------------------------------------
def _kalshi_market(ticker: str, *, timeout: float, retries: int) -> dict[str, Any] | None:
    try:
        payload = _kalshi_get(
            f"/markets/{urllib.parse.quote(ticker, safe='')}",
            timeout=timeout,
            retries=retries,
        )
    except MarketNotFoundError:
        return None
    if isinstance(payload, dict) and isinstance(payload.get("market"), dict):
        return payload["market"]
    return payload if isinstance(payload, dict) and payload.get("ticker") else None


def _kalshi_margin_market(ticker: str, *, timeout: float, retries: int) -> dict[str, Any] | None:
    """A perps ("margin") market, or ``None`` when the ticker is not one."""
    try:
        payload = _kalshi_margin_get(
            f"/margin/markets/{urllib.parse.quote(ticker, safe='')}",
            timeout=timeout,
            retries=retries,
        )
    except MarketNotFoundError:
        return None
    if isinstance(payload, dict) and isinstance(payload.get("market"), dict):
        return payload["market"]
    return payload if isinstance(payload, dict) and payload.get("ticker") else None


def _kalshi_margin_markets(
    *, status: str | None = None, timeout: float, retries: int
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"limit": PAGE_LIMIT}
    if status:
        params["status"] = status
    markets: list[dict[str, Any]] = []
    cursor = ""
    for _ in range(MAX_PAGES):
        if cursor:
            params["cursor"] = cursor
        payload = _kalshi_margin_get(
            "/margin/markets", params=params, timeout=timeout, retries=retries
        )
        if not isinstance(payload, dict):
            break
        batch = payload.get("markets")
        if not isinstance(batch, list):
            break
        markets.extend(item for item in batch if isinstance(item, dict))
        cursor = str(payload.get("cursor") or "")
        if not cursor or not batch:
            break
    return markets


def _kalshi_event(
    event_ticker: str, *, timeout: float, retries: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = _kalshi_get(
        f"/events/{urllib.parse.quote(event_ticker, safe='')}",
        timeout=timeout,
        retries=retries,
    )
    if not isinstance(payload, dict):
        raise MarketError(f"unexpected Kalshi event response for {event_ticker!r}")
    event = payload.get("event") if isinstance(payload.get("event"), dict) else payload
    markets = payload.get("markets")
    if not isinstance(markets, list):
        markets = event.get("markets") if isinstance(event.get("markets"), list) else []
    return event, [item for item in markets if isinstance(item, dict)]


def _kalshi_markets(
    *,
    series: str | None = None,
    event: str | None = None,
    status: str | None = None,
    timeout: float,
    retries: int,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"limit": PAGE_LIMIT}
    if series:
        params["series_ticker"] = series
    if event:
        params["event_ticker"] = event
    if status:
        params["status"] = status
    markets: list[dict[str, Any]] = []
    cursor = ""
    for _ in range(MAX_PAGES):
        if cursor:
            params["cursor"] = cursor
        payload = _kalshi_get("/markets", params=params, timeout=timeout, retries=retries)
        if not isinstance(payload, dict):
            break
        batch = payload.get("markets")
        if not isinstance(batch, list):
            break
        markets.extend(item for item in batch if isinstance(item, dict))
        cursor = str(payload.get("cursor") or "")
        if not cursor or not batch:
            break
    return markets


def _resolve_kalshi(ref: MarketRef, *, timeout: float, retries: int) -> Market:
    market_obj: dict[str, Any] | None = None
    event_obj: dict[str, Any] | None = None
    perps = ref.kind == "perps"
    if ref.market and perps:
        # A /perps/<ticker> page is authoritative: the ticker is a perps
        # market, so consult /margin first (a regular /markets lookup 404s).
        market_obj = _kalshi_margin_market(ref.market.upper(), timeout=timeout, retries=retries)
        if market_obj is None:
            market_obj = _kalshi_market(ref.market.upper(), timeout=timeout, retries=retries)
            perps = False
        if market_obj is None:
            raise MarketNotFoundError(
                f"Kalshi perps market {ref.market!r} was not found; check the ticker in the URL"
            )
    elif ref.market:
        market_obj = _kalshi_market(ref.market.upper(), timeout=timeout, retries=retries)
        if market_obj is None:
            # Newer /markets/<ticker> and API URLs may point at a perps market.
            margin_obj = _kalshi_margin_market(ref.market.upper(), timeout=timeout, retries=retries)
            if margin_obj is not None:
                market_obj, perps = margin_obj, True
        if market_obj is None:
            raise MarketNotFoundError(
                f"Kalshi market {ref.market!r} was not found; check the ticker in the URL"
            )
    if market_obj is None and ref.event:
        event_ticker = ref.event.upper()
        try:
            event_obj, markets = _kalshi_event(event_ticker, timeout=timeout, retries=retries)
        except MarketNotFoundError:
            event_obj, markets = None, []
        if not markets:
            markets = _kalshi_markets(event=event_ticker, timeout=timeout, retries=retries)
        if markets:
            market_obj = _pick_market(markets)
        else:
            # /events/<ticker> redirects to /markets/<ticker> for perps.
            margin_obj = _kalshi_margin_market(event_ticker, timeout=timeout, retries=retries)
            if margin_obj is not None:
                market_obj, perps = margin_obj, True
            else:
                raise MarketNotFoundError(
                    f"Kalshi event {ref.event!r} has no markets in the API response"
                )
    if market_obj is None and ref.series:
        series_ticker = ref.series.upper()
        markets = _kalshi_markets(
            series=series_ticker, status="open", timeout=timeout, retries=retries
        )
        if not markets:
            markets = _kalshi_markets(series=series_ticker, timeout=timeout, retries=retries)
        if markets:
            market_obj = _pick_market(markets)
        else:
            # The series endpoint also lists perps series (for example
            # KXGOLDPERP), but their markets only exist under /margin.
            margin_obj = _kalshi_margin_market(series_ticker, timeout=timeout, retries=retries)
            if margin_obj is not None:
                market_obj, perps = margin_obj, True
            else:
                raise MarketNotFoundError(
                    f"Kalshi series {ref.series!r} has no markets in the API response"
                )
    if market_obj is None:
        raise MarketError(
            "could not find a Kalshi market in that URL. Supported forms include "
            "https://kalshi.com/perps/<perps-ticker>, "
            "https://kalshi.com/markets/<series>[/<slug>[/<market-ticker>]], "
            "https://kalshi.com/events/<event-ticker>, "
            "https://api.elections.kalshi.com/trade-api/v2/markets/<ticker>, and "
            "https://external-api.kalshi.com/trade-api/v2/margin/markets/<perps-ticker>."
        )

    ticker = str(market_obj.get("ticker") or ref.market or "").strip()
    if not ticker:
        raise MarketError("Kalshi returned a market without a ticker")
    is_perp = perps or ("event_ticker" not in market_obj and "contract_size" in market_obj)
    if is_perp:
        event_ticker = None
        series_ticker = None
    else:
        event_ticker = (
            str(market_obj.get("event_ticker") or ref.event or "").strip().upper() or None
        )
        series_ticker = (
            str(market_obj.get("series_ticker") or ref.series or "").strip().upper() or None
        )
        if not series_ticker and event_ticker:
            event_obj = (
                event_obj or _kalshi_event(event_ticker, timeout=timeout, retries=retries)[0]
            )
            series_ticker = str(event_obj.get("series_ticker") or "").strip().upper() or None
        if not series_ticker and event_ticker and "-" in event_ticker:
            series_ticker = event_ticker.rsplit("-", 1)[0]

    title = (
        str(
            market_obj.get("title")
            or market_obj.get("yes_sub_title")
            or market_obj.get("subtitle")
            or ticker
        ).strip()
        or ticker
    )
    status = str(market_obj.get("status") or "").strip() or None
    open_time = _to_datetime(market_obj.get("open_time"))
    close_time = _to_datetime(market_obj.get("close_time") or market_obj.get("expiration_time"))
    meta: dict[str, Any] = {
        "yes_sub_title": market_obj.get("yes_sub_title"),
        "no_sub_title": market_obj.get("no_sub_title"),
        "url": ref.url,
        "source_kind": ref.kind,
    }
    if is_perp:
        meta.update(
            {
                "market_type": "perpetual",
                "price_unit": "USD per contract",
                "asset_class": market_obj.get("asset_class"),
                "underlying_ticker": market_obj.get("underlying_ticker"),
                "contract_size": _num(market_obj.get("contract_size")),
                "underlying_multiplier": _num(market_obj.get("underlying_multiplier")),
                "volume_24h": _num(market_obj.get("volume_24h")),
                "mark_price": _perp_price(market_obj.get("settlement_mark_price")),
            }
        )
    return Market(
        provider="kalshi",
        market_id=ticker,
        title=title,
        url=ref.url,
        market_ticker=ticker,
        event_ticker=event_ticker,
        series_ticker=series_ticker,
        status=status,
        open_time=open_time,
        close_time=close_time,
        volume=_first_num(market_obj.get("volume"), market_obj.get("volume_fp")),
        liquidity=_num(market_obj.get("liquidity")),
        open_interest=_first_num(
            market_obj.get("open_interest"), market_obj.get("open_interest_fp")
        ),
        meta=meta,
    )


def _interval_minutes(interval: str | int | None) -> int | None:
    if interval is None or interval == "" or str(interval).lower() == "auto":
        return None
    if isinstance(interval, int):
        return interval if interval > 0 else None
    text = str(interval).strip().lower()
    mapping = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "6h": 360, "1d": 1440}
    if text in mapping:
        return mapping[text]
    match = re.fullmatch(r"(\d+)(m|h|d)", text)
    if match:
        number = int(match.group(1))
        unit = match.group(2)
        return number * {"m": 1, "h": 60, "d": 1440}[unit]
    raise MarketError(f"unsupported market interval {interval!r}; use auto, 1m, 1h or 1d")


def _choose_period(start: datetime, end: datetime, limit: int) -> int:
    span_minutes = max(1.0, (end - start).total_seconds() / 60.0)
    target = span_minutes / max(1, limit)
    for period in KALSHI_PERIODS:
        if target <= period:
            return period
    return KALSHI_PERIODS[-1]


def _candle_frame(candles: list[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candle in candles:
        if not isinstance(candle, dict):
            continue
        stamp = _to_datetime(candle.get("end_period_ts") or candle.get("ts"))
        if stamp is None:
            continue
        bid = _close_price(candle.get("yes_bid"))
        ask = _close_price(candle.get("yes_ask"))
        price = _close_price(candle.get("price"))
        if price is None:
            price = _close_price(
                {
                    "close": candle.get("price"),
                    "mean": candle.get("mean_price"),
                }
            )
        if price is None and bid is not None and ask is not None:
            price = (bid + ask) / 2.0
        if price is None and bid is not None:
            price = bid
        if price is None:
            continue
        row: dict[str, Any] = {"timestamp": stamp, "price": min(1.0, max(0.0, price))}
        volume = _first_num(candle.get("volume"), candle.get("volume_fp"))
        if volume is not None:
            row["volume"] = volume
        interest = _first_num(candle.get("open_interest"), candle.get("open_interest_fp"))
        if interest is not None:
            row["open_interest"] = interest
        if bid is not None:
            row["yes_bid"] = bid
        if ask is not None:
            row["yes_ask"] = ask
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).set_index("timestamp").sort_index()
    return frame[~frame.index.duplicated(keep="last")]


def _history_frame(history: list[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for trade in history:
        if not isinstance(trade, dict):
            continue
        stamp = _to_datetime(
            trade.get("created_ts")
            or trade.get("created_time")
            or trade.get("ts")
            or trade.get("trade_time")
        )
        if stamp is None:
            continue
        price = None
        for key, cents in (
            ("yes_price_dollars", False),
            ("yes_price", True),
            ("price_dollars", False),
            ("price", True),
            ("last_price_dollars", False),
            ("last_price", True),
        ):
            if trade.get(key) is None:
                continue
            price = _price_to_prob(trade.get(key), cents=cents)
            if price is not None:
                break
        if price is None:
            continue
        volume = _first_num(trade.get("count"), trade.get("count_fp"), trade.get("volume"))
        rows.append({"timestamp": stamp, "price": price, "volume": volume})
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).set_index("timestamp").sort_index()
    grouped = frame.groupby(level=0)
    out = pd.DataFrame({"price": grouped["price"].last()})
    if frame["volume"].notna().any():
        out["volume"] = grouped["volume"].sum(min_count=1)
    return out


def _kalshi_trades(ticker: str, *, limit: int, timeout: float, retries: int) -> pd.DataFrame:
    """Recent trades for a market (Kalshi replaced /markets/{ticker}/history)."""
    records: list[Any] = []
    params: dict[str, Any] = {
        "ticker": ticker,
        "limit": min(1000, max(1, limit)),
    }
    cursor = ""
    for _ in range(MAX_PAGES):
        if cursor:
            params["cursor"] = cursor
        try:
            payload = _kalshi_get(
                "/markets/trades",
                params=params,
                timeout=timeout,
                retries=retries,
            )
        except MarketNotFoundError:
            return pd.DataFrame()
        if not isinstance(payload, dict):
            break
        trades = payload.get("trades")
        if not isinstance(trades, list):
            break
        records.extend(trades)
        cursor = str(payload.get("cursor") or "")
        if not cursor or not trades:
            break
    frame = _history_frame(records)
    return frame.tail(limit) if not frame.empty else frame


def _fetch_kalshi(
    market: Market,
    *,
    limit: int,
    start: Any,
    end: Any,
    interval: str | int | None,
    timeout: float,
    retries: int,
) -> pd.DataFrame:
    if not market.market_ticker or not market.series_ticker:
        raise MarketError(
            f"Kalshi market {market.market_id!r} is missing a series ticker; "
            "open the market page and use its full URL"
        )
    now = _utc_now()
    end_dt = _to_datetime(end)
    if end_dt is None:
        end_dt = market.close_time if market.close_time and market.close_time < now else now
    start_dt = _to_datetime(start) or market.open_time or (end_dt - timedelta(days=365))
    if start_dt >= end_dt:
        start_dt = end_dt - timedelta(days=1)

    period = _interval_minutes(interval)
    if period is None:
        period = _choose_period(start_dt, end_dt, limit)
    elif period not in KALSHI_PERIODS:
        raise MarketError(f"Kalshi candlesticks support 1m, 1h or 1d intervals, not {interval!r}")
    max_points = max(1, min(limit, MAX_LIMIT))
    span_minutes = (end_dt - start_dt).total_seconds() / 60.0
    if span_minutes / period > max_points:
        start_dt = end_dt - timedelta(minutes=period * max_points)

    candles_payload = _kalshi_get(
        "/series/{series}/markets/{ticker}/candlesticks".format(
            series=urllib.parse.quote(market.series_ticker.upper(), safe=""),
            ticker=urllib.parse.quote(market.market_ticker.upper(), safe=""),
        ),
        params={
            "start_ts": int(start_dt.timestamp()),
            "end_ts": int(end_dt.timestamp()),
            "period_interval": period,
        },
        timeout=timeout,
        retries=retries,
    )
    candles = candles_payload.get("candlesticks") if isinstance(candles_payload, dict) else None
    frame = _candle_frame(candles if isinstance(candles, list) else [])
    if frame.empty:
        frame = _kalshi_trades(
            market.market_ticker, limit=max_points, timeout=timeout, retries=retries
        )
        if not frame.empty:
            frame = frame[(frame.index >= start_dt) & (frame.index <= end_dt)]
    if frame.empty:
        raise MarketError(
            f"Kalshi returned no price history for {market.market_ticker!r}. "
            "The market may not have traded yet, or it may be too new for "
            "candlesticks; try a wider --market-start or another market."
        )
    return frame.tail(max_points)


def _market_probability(market: dict[str, Any]) -> float | None:
    """Best current YES probability exposed by the market summary."""
    for key in ("last_price_dollars", "last_price", "yes_bid_dollars", "yes_bid"):
        cents = not key.endswith("_dollars")
        value = _price_to_prob(market.get(key), cents=cents)
        if value is not None:
            if key in {"yes_bid_dollars", "yes_bid"}:
                if market.get("yes_ask_dollars") is not None:
                    ask = _price_to_prob(market.get("yes_ask_dollars"), cents=False)
                else:
                    ask = _price_to_prob(market.get("yes_ask"), cents=True)
                if ask is not None:
                    return (value + ask) / 2.0
            return value
    return None


def _market_probability_rank(market: dict[str, Any]) -> tuple[int, float, float, float, float]:
    probability = _market_probability(market)
    active, volume, liquidity = _market_rank(market)
    return (
        active,
        1.0 if probability is not None else 0.0,
        probability if probability is not None else -1.0,
        volume,
        liquidity,
    )


def _candidate_label(market: dict[str, Any]) -> str:
    strike = market.get("custom_strike")
    if isinstance(strike, dict):
        for key in ("Candidate", "candidate", "Name", "name"):
            value = strike.get(key)
            if value:
                return str(value).strip()
    for key in ("yes_sub_title", "subtitle", "title"):
        value = market.get(key)
        if value:
            return str(value).strip()
    ticker = str(market.get("ticker") or "candidate")
    return ticker.rsplit("-", 1)[-1]


def _fetch_kalshi_event_candidates(
    event_market: Market,
    *,
    limit: int,
    start: Any,
    end: Any,
    interval: str | int | None,
    timeout: float,
    retries: int,
    count: int | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch independent YES-price histories for every active event contract.

    ``count`` limits the result (``None`` keeps every active contract); the
    returned contracts are ordered by current implied probability.
    """
    if not event_market.event_ticker:
        raise MarketError("Kalshi event URL did not resolve to an event ticker")
    try:
        event_obj, candidates = _kalshi_event(
            event_market.event_ticker, timeout=timeout, retries=retries
        )
    except MarketNotFoundError:
        event_obj, candidates = {}, []
    if not candidates:
        candidates = _kalshi_markets(
            event=event_market.event_ticker,
            status="open",
            timeout=timeout,
            retries=retries,
        )
    if isinstance(event_obj, dict) and event_obj.get("title"):
        event_market.meta["event_title"] = str(event_obj["title"])
    candidates = [row for row in candidates if _market_active(row) and row.get("ticker")]
    if not candidates and event_market.market_ticker and event_market.series_ticker:
        candidates = [
            {
                "ticker": event_market.market_ticker,
                "event_ticker": event_market.event_ticker,
                "series_ticker": event_market.series_ticker,
                "yes_sub_title": event_market.meta.get("yes_sub_title"),
                "volume_fp": event_market.volume,
                "open_interest_fp": event_market.open_interest,
                "status": event_market.status or "active",
            }
        ]
    candidates = sorted(candidates, key=_market_probability_rank, reverse=True)
    if not candidates:
        raise MarketError(f"Kalshi event {event_market.event_ticker!r} has no active markets")

    wanted = None if count is None else max(1, count)
    # A candidate can be listed, active and still have no candlestick history
    # (brand new or never traded). Try a few extra contracts so the chart still
    # gets ``count`` usable series instead of failing on the first empty one.
    attempts = candidates if wanted is None else candidates[: max(wanted * 3, wanted + 2)]

    columns: dict[str, pd.Series] = {}
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in attempts:
        if wanted is not None and len(columns) >= wanted:
            break
        ticker = str(row["ticker"]).strip().upper()
        candidate = _candidate_label(row)
        label = candidate
        if label in columns:
            label = f"{candidate} ({ticker.rsplit('-', 1)[-1]})"
        try:
            child = _resolve_kalshi(
                MarketRef(
                    provider="kalshi",
                    url=event_market.url,
                    kind="market",
                    market=ticker,
                    event=event_market.event_ticker,
                    series=event_market.series_ticker,
                ),
                timeout=timeout,
                retries=retries,
            )
            history = _fetch_kalshi(
                child,
                limit=limit,
                start=start,
                end=end,
                interval=interval,
                timeout=timeout,
                retries=retries,
            )
        except MarketError as exc:
            skipped.append({"ticker": ticker, "candidate": candidate, "reason": str(exc)})
            continue
        columns[label] = history["price"].rename(label)
        selected.append(
            {
                "ticker": ticker,
                "candidate": candidate,
                "volume": child.volume,
                "open_interest": child.open_interest,
                "implied_probability": _market_probability(row),
                "points": int(len(history)),
            }
        )
    if not columns:
        detail = skipped[0]["reason"] if skipped else "no active market had a price history"
        raise MarketError(
            f"Kalshi event {event_market.event_ticker!r} has no usable candidate history. {detail}"
        )
    frame = pd.concat(columns.values(), axis=1, join="outer").sort_index()
    frame = frame.dropna(how="all")
    frame.index.name = "timestamp"
    event_market.meta.update(
        {
            "multi_series": True,
            "series_kind": "candidate_probability",
            "candidate_markets": selected,
            "candidate_count": len(selected),
            "skipped_candidates": skipped,
        }
    )
    return frame, selected


# ---------------------------------------------------------------------------
# Kalshi perps (perpetual futures, /margin namespace)
# ---------------------------------------------------------------------------
def _perp_price(value: Any) -> float | None:
    """A perps price in USD (not a probability, never clamped to cents)."""
    if isinstance(value, dict):
        for key in ("close", "mean", "previous", "open", "last", "price"):
            number = _num(value.get(key))
            if number is not None:
                return number
        return None
    return _num(value)


def _perp_candle_frame(candles: list[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candle in candles:
        if not isinstance(candle, dict):
            continue
        stamp = _to_datetime(candle.get("end_period_ts") or candle.get("ts"))
        if stamp is None:
            continue
        price = _perp_price(candle.get("price"))
        bid = _perp_price(candle.get("bid"))
        ask = _perp_price(candle.get("ask"))
        if price is None and bid is not None and ask is not None:
            price = (bid + ask) / 2.0
        if price is None:
            price = bid if bid is not None else ask
        if price is None:
            continue
        row: dict[str, Any] = {"timestamp": stamp, "price": price}
        volume = _first_num(candle.get("volume"), candle.get("volume_fp"))
        if volume is not None:
            row["volume"] = volume
        interest = _first_num(candle.get("open_interest"), candle.get("open_interest_fp"))
        if interest is not None:
            row["open_interest"] = interest
        if bid is not None:
            row["bid"] = bid
        if ask is not None:
            row["ask"] = ask
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).set_index("timestamp").sort_index()
    return frame[~frame.index.duplicated(keep="last")]


def _perp_history_frame(trades: list[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        if not isinstance(trade, dict):
            continue
        stamp = _to_datetime(
            trade.get("created_time")
            or trade.get("created_ts")
            or trade.get("ts")
            or trade.get("trade_time")
        )
        if stamp is None:
            continue
        price = _perp_price(
            trade.get("price")
            if trade.get("price") is not None
            else trade.get("price_dollars")
            if trade.get("price_dollars") is not None
            else trade.get("last_price")
        )
        if price is None:
            continue
        volume = _first_num(trade.get("count"), trade.get("count_fp"), trade.get("volume"))
        rows.append({"timestamp": stamp, "price": price, "volume": volume})
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).set_index("timestamp").sort_index()
    grouped = frame.groupby(level=0)
    out = pd.DataFrame({"price": grouped["price"].last()})
    if frame["volume"].notna().any():
        out["volume"] = grouped["volume"].sum(min_count=1)
    return out


def _kalshi_margin_trades(ticker: str, *, limit: int, timeout: float, retries: int) -> pd.DataFrame:
    records: list[Any] = []
    params: dict[str, Any] = {"ticker": ticker, "limit": min(1000, max(1, limit))}
    cursor = ""
    for _ in range(MAX_PAGES):
        if cursor:
            params["cursor"] = cursor
        try:
            payload = _kalshi_margin_get(
                "/margin/trades", params=params, timeout=timeout, retries=retries
            )
        except MarketNotFoundError:
            return pd.DataFrame()
        if not isinstance(payload, dict):
            break
        trades = payload.get("trades")
        if not isinstance(trades, list):
            break
        records.extend(trades)
        cursor = str(payload.get("cursor") or "")
        if not cursor or not trades:
            break
    frame = _perp_history_frame(records)
    return frame.tail(limit) if not frame.empty else frame


def _fetch_kalshi_perps(
    market: Market,
    *,
    limit: int,
    start: Any,
    end: Any,
    interval: str | int | None,
    timeout: float,
    retries: int,
) -> pd.DataFrame:
    if not market.market_ticker:
        raise MarketError(f"Kalshi perps market {market.market_id!r} has no ticker")
    ticker = market.market_ticker.upper()
    now = _utc_now()
    end_dt = _to_datetime(end)
    if end_dt is None or end_dt > now:
        end_dt = now
    start_dt = _to_datetime(start) or market.open_time or (end_dt - timedelta(days=365))
    if start_dt >= end_dt:
        start_dt = end_dt - timedelta(days=1)

    period = _interval_minutes(interval)
    if period is None:
        period = _choose_period(start_dt, end_dt, limit)
    elif period not in KALSHI_PERIODS:
        raise MarketError(f"Kalshi candlesticks support 1m, 1h or 1d intervals, not {interval!r}")
    max_points = max(1, min(limit, MAX_LIMIT))
    span_minutes = (end_dt - start_dt).total_seconds() / 60.0
    if span_minutes / period > max_points:
        start_dt = end_dt - timedelta(minutes=period * max_points)

    payload = _kalshi_margin_get(
        f"/margin/markets/{urllib.parse.quote(ticker, safe='')}/candlesticks",
        params={
            "start_ts": int(start_dt.timestamp()),
            "end_ts": int(end_dt.timestamp()),
            "period_interval": period,
        },
        timeout=timeout,
        retries=retries,
    )
    candles = payload.get("candlesticks") if isinstance(payload, dict) else None
    frame = _perp_candle_frame(candles if isinstance(candles, list) else [])
    if frame.empty:
        frame = _kalshi_margin_trades(ticker, limit=max_points, timeout=timeout, retries=retries)
        if not frame.empty:
            frame = frame[(frame.index >= start_dt) & (frame.index <= end_dt)]
    if frame.empty:
        raise MarketError(
            f"Kalshi returned no price history for perps market {ticker!r}. "
            "The market may be too new for candlesticks; try a wider "
            "--market-start or another perps market."
        )
    return frame.tail(max_points)


# ---------------------------------------------------------------------------
# Polymarket resolution and history
# ---------------------------------------------------------------------------
def _gamma_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("data", "markets", "events", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        if payload.get("id") or payload.get("slug") or payload.get("question"):
            return [payload]
    return []


def _gamma_market_by_slug(slug: str, *, timeout: float, retries: int) -> dict[str, Any] | None:
    try:
        payload = _gamma_get("/markets", params={"slug": slug}, timeout=timeout, retries=retries)
    except MarketNotFoundError:
        return None
    records = _gamma_records(payload)
    if records:
        return _pick_market(records, market=slug)
    if slug.isdigit():
        payload = _gamma_get(
            f"/markets/{urllib.parse.quote(slug, safe='')}",
            timeout=timeout,
            retries=retries,
        )
        records = _gamma_records(payload)
        return records[0] if records else None
    return None


def _gamma_event_by_slug(
    slug: str, *, timeout: float, retries: int
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    try:
        payload = _gamma_get("/events", params={"slug": slug}, timeout=timeout, retries=retries)
    except MarketNotFoundError:
        return None, []
    records = _gamma_records(payload)
    if not records and slug.isdigit():
        payload = _gamma_get(
            f"/events/{urllib.parse.quote(slug, safe='')}",
            timeout=timeout,
            retries=retries,
        )
        records = _gamma_records(payload)
    if not records:
        return None, []
    event = records[0]
    markets = event.get("markets")
    return event, [item for item in markets if isinstance(item, dict)] if isinstance(
        markets, list
    ) else []


def _outcome_index(outcomes: list[Any], outcome: str | None) -> int:
    if not outcomes:
        return 0
    if outcome is None or outcome == "":
        outcome = "yes"
    text = str(outcome).strip()
    if text.isdigit():
        return max(0, min(len(outcomes) - 1, int(text)))
    lowered = text.lower()
    for index, label in enumerate(outcomes):
        if str(label).strip().lower() == lowered:
            return index
    if lowered == "yes" and len(outcomes) == 2:
        return 0
    if lowered == "no" and len(outcomes) == 2:
        return 1
    raise MarketError(f"outcome {outcome!r} not found; available outcomes: {outcomes}")


def _resolve_polymarket(
    ref: MarketRef,
    *,
    outcome: str | None = None,
    timeout: float,
    retries: int,
) -> Market:
    market_obj: dict[str, Any] | None = None
    event_obj: dict[str, Any] | None = None
    if ref.market:
        market_obj = _gamma_market_by_slug(ref.market, timeout=timeout, retries=retries)
        if market_obj is None and not ref.event:
            raise MarketNotFoundError(
                f"Polymarket market {ref.market!r} was not found; check the slug in the URL"
            )
    if ref.event:
        event_obj, markets = _gamma_event_by_slug(ref.event, timeout=timeout, retries=retries)
        if event_obj is None:
            raise MarketNotFoundError(
                f"Polymarket event {ref.event!r} was not found; check the slug in the URL"
            )
        wanted = ref.market if ref.kind == "market" else None
        if markets:
            market_obj = _pick_market(markets, market=wanted or None)
        elif market_obj is None:
            raise MarketNotFoundError(
                f"Polymarket event {ref.event!r} has no markets in the API response"
            )
    if market_obj is None and ref.token:
        return Market(
            provider="polymarket",
            market_id=str(ref.token),
            title=f"Polymarket token {str(ref.token)[:14]}…",
            url=ref.url,
            token_id=str(ref.token),
            meta={"url": ref.url},
        )
    if market_obj is None:
        raise MarketError(
            "could not find a Polymarket market in that URL. Supported forms include "
            "https://polymarket.com/event/<slug>[/<market-slug>], "
            "https://polymarket.com/market/<slug>, "
            "https://gamma-api.polymarket.com/markets?slug=<slug>, and "
            "https://data-api.polymarket.com/v2/prices-history?tokenId=<token-id>."
        )

    tokens = [str(token) for token in _as_list(market_obj.get("clobTokenIds"))]
    outcomes = _as_list(market_obj.get("outcomes"))
    index = _outcome_index(outcomes, outcome)
    if not tokens:
        raise MarketError(
            f"Polymarket market {market_obj.get('slug') or market_obj.get('id')!r} "
            "has no CLOB token ids; it may be archived or not yet tradeable"
        )
    if index >= len(tokens):
        index = 0
    token_id = tokens[index]
    slug = str(market_obj.get("slug") or "").strip()
    market_id = str(market_obj.get("conditionId") or market_obj.get("id") or slug or token_id)
    title = (
        str(
            market_obj.get("question")
            or market_obj.get("title")
            or (event_obj or {}).get("title")
            or slug
            or market_id
        ).strip()
        or market_id
    )
    status = "closed" if market_obj.get("closed") else "open"
    open_time = _to_datetime(market_obj.get("startDate") or market_obj.get("startDateIso"))
    close_time = _to_datetime(market_obj.get("endDate") or market_obj.get("endDateIso"))
    meta = {
        "url": ref.url,
        "slug": slug or None,
        "condition_id": market_obj.get("conditionId"),
        "outcomes": outcomes,
        "outcome_prices": _as_list(market_obj.get("outcomePrices")),
        "volume_24hr": _num(market_obj.get("volume24hr")),
        "neg_risk": market_obj.get("negRisk"),
        "event_slug": (event_obj or {}).get("slug"),
        "event_title": (event_obj or {}).get("title"),
    }
    return Market(
        provider="polymarket",
        market_id=market_id,
        title=title,
        url=ref.url,
        token_id=token_id,
        outcome=str(outcomes[index]) if index < len(outcomes) else "Yes",
        status=status,
        open_time=open_time,
        close_time=close_time,
        volume=_num(market_obj.get("volume")),
        liquidity=_num(market_obj.get("liquidity")) or _num(market_obj.get("liquidityNum")),
        meta=meta,
    )


def _choose_fidelity(span_minutes: float, limit: int) -> int:
    target = max(1.0, span_minutes) / max(1, limit)
    for step in (1, 5, 15, 60, 240, 1440):
        if target <= step:
            return step
    return 1440


def _fetch_polymarket(
    market: Market,
    *,
    limit: int,
    start: Any,
    end: Any,
    interval: str | int | None,
    timeout: float,
    retries: int,
) -> pd.DataFrame:
    if not market.token_id:
        raise MarketError(f"Polymarket market {market.market_id!r} has no CLOB token id")
    now = _utc_now()
    end_dt = _to_datetime(end)
    requested_start = _to_datetime(start)
    start_dt = requested_start
    fidelity = _interval_minutes(interval)
    max_points = max(1, min(limit, MAX_LIMIT))

    if end_dt is None or end_dt > now:
        end_dt = now
    if start_dt is None:
        if fidelity is not None:
            start_dt = end_dt - timedelta(minutes=fidelity * max_points)
        elif market.open_time is not None and market.open_time < end_dt:
            start_dt = market.open_time
        else:
            start_dt = end_dt - timedelta(days=365)
    if start_dt >= end_dt:
        start_dt = end_dt - timedelta(days=1)

    span = end_dt - start_dt
    if fidelity is None:
        fidelity = _choose_fidelity(span.total_seconds() / 60.0, max_points)

    params: dict[str, Any] = {"tokenId": market.token_id}
    if span <= POLYMARKET_MAX_RANGE:
        # The data-api accepts absolute ranges of at most 15 days, in epoch
        # seconds (ISO strings are rejected).
        params["start"] = int(start_dt.timestamp())
        params["end"] = int(end_dt.timestamp())
        bucket_floor = 60
    else:
        # Longer histories are only available through interval=max. The API
        # still applies its own retention floors to fine-grained buckets.
        params["interval"] = "max"
        bucket_floor = 600
    params["bucketSeconds"] = min(86400, max(bucket_floor, int(fidelity) * 60))
    params["limit"] = min(MAX_LIMIT, max(max_points, POLYMARKET_PAGE_LIMIT))

    rows: list[dict[str, Any]] = []
    cursor = ""
    for _ in range(POLYMARKET_MAX_PAGES):
        page = dict(params)
        if cursor:
            page["cursor"] = cursor
        payload = _data_get("/v2/prices-history", params=page, timeout=timeout, retries=retries)
        if not isinstance(payload, dict):
            break
        data = payload.get("data")
        if not isinstance(data, list):
            break
        for point in data:
            if not isinstance(point, dict):
                continue
            stamp = _to_datetime(point.get("timestamp") or point.get("t"))
            price = _price_to_prob(
                point.get("price") if point.get("price") is not None else point.get("p")
            )
            if stamp is None or price is None:
                continue
            rows.append({"timestamp": stamp, "price": price})
        pagination = payload.get("pagination")
        if not isinstance(pagination, dict):
            break
        cursor = str(pagination.get("next_cursor") or "")
        if not cursor or not pagination.get("has_more"):
            break

    if not rows:
        raise MarketError(
            f"Polymarket data-api returned no price history for {market.title!r} "
            f"(token {market.token_id}); the response contained an empty data "
            "array. The market may be brand new, closed, or the token id may be "
            "wrong."
        )
    frame = pd.DataFrame(rows).set_index("timestamp").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if requested_start is not None:
        frame = frame[frame.index >= requested_start]
    frame = frame[frame.index <= end_dt]
    if frame.empty:
        raise MarketError(
            f"Polymarket data-api returned price history for {market.title!r} "
            f"(token {market.token_id}), but no points fall between "
            f"{_iso(start_dt)} and {_iso(end_dt)}."
        )
    return frame.tail(max_points)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _follow_redirect(url: str, *, timeout: float, retries: int) -> str:
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html"}
    attempts = max(0, int(retries)) + 1
    last_error = ""
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return response.geturl()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(getattr(exc, "reason", exc))
            if attempt + 1 < attempts:
                _sleep(attempt)
    raise MarketError(
        f"cannot expand short market link {_short_url(url)}: {last_error}. "
        "Check your network connection and pass the full market URL instead."
    )


def resolve(
    source: Any,
    *,
    outcome: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
) -> Market:
    """Resolve a Kalshi/Polymarket URL to a concrete market/outcome."""
    ref = source if isinstance(source, MarketRef) else detect(source)
    if ref is None:
        raise MarketError(
            "not a Kalshi or Polymarket URL; expected hosts such as kalshi.com, "
            "api.elections.kalshi.com, polymarket.com, gamma-api.polymarket.com "
            "or data-api.polymarket.com"
        )
    if ref.kind == "short":
        expanded = detect(_follow_redirect(ref.url, timeout=timeout, retries=retries))
        if expanded is None:
            raise MarketError(
                f"short link {_short_url(ref.url)} did not redirect to a recognised "
                "Kalshi or Polymarket market URL"
            )
        ref = expanded
    if ref.provider == "kalshi":
        return _resolve_kalshi(ref, timeout=timeout, retries=retries)
    return _resolve_polymarket(ref, outcome=outcome, timeout=timeout, retries=retries)


def fetch(
    source: Any,
    *,
    series: str = "price",
    limit: int = DEFAULT_LIMIT,
    start: Any = None,
    end: Any = None,
    interval: str | int | None = "auto",
    outcome: str | None = None,
    candidates: int | str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
) -> MarketSeries:
    """Fetch a normalized history for a Kalshi/Polymarket URL.

    ``series`` selects the preferred target column (``price``, ``volume`` or
    ``open_interest``); the frame still keeps every available numeric column.
    ``limit`` is the maximum number of most-recent points returned (capped at
    5000).  ``interval`` accepts ``auto``, ``1m``, ``1h`` or ``1d``.
    For Kalshi event URLs, ``candidates`` limits how many active contracts are
    returned.  The default is three; pass an integer for a specific count or
    ``"all"`` to keep every active contract.
    """
    series = str(series or "price").strip().lower()
    if series not in {"price", "volume", "open_interest"}:
        raise MarketError(
            f"unsupported market series {series!r}; use price, volume or open_interest"
        )
    limit = max(1, min(int(limit), MAX_LIMIT))
    count: int | None
    if isinstance(candidates, str) and candidates.strip().lower() in {"all", "every", "*"}:
        count = None
    else:
        count = DEFAULT_CANDIDATES if candidates is None else max(1, int(candidates))
    market = resolve(source, outcome=outcome, timeout=timeout, retries=retries)
    if (
        market.provider == "kalshi"
        and market.meta.get("source_kind") == "event"
        and market.event_ticker
        and market.meta.get("market_type") != "perpetual"
        and series == "price"
    ):
        frame, selected = _fetch_kalshi_event_candidates(
            market,
            limit=limit,
            start=start,
            end=end,
            interval=interval,
            timeout=timeout,
            retries=retries,
            count=count,
        )
        market.meta["candidate_markets"] = selected
        market.meta["multi_series"] = True
        market.meta["candidate_count"] = len(selected)
        target = "all"
    elif market.provider == "kalshi":
        fetcher = (
            _fetch_kalshi_perps if market.meta.get("market_type") == "perpetual" else _fetch_kalshi
        )
        frame = fetcher(
            market,
            limit=limit,
            start=start,
            end=end,
            interval=interval,
            timeout=timeout,
            retries=retries,
        )
        target = series
    else:
        if series in {"volume", "open_interest"}:
            raise MarketError(
                "Polymarket's public data-api price history has no per-point volume "
                "or open interest. Forecast the YES price, or use a Kalshi market for "
                "volume/open-interest series."
            )
        frame = _fetch_polymarket(
            market,
            limit=limit,
            start=start,
            end=end,
            interval=interval,
            timeout=timeout,
            retries=retries,
        )
        target = series
    if not market.meta.get("multi_series"):
        if series not in frame.columns:
            raise MarketError(
                f"the {market.provider} response has no {series!r} series; "
                f"available columns: {list(frame.columns)}"
            )
        ordered = [series, *(column for column in frame.columns if column != series)]
        frame = frame[ordered]
    frame.index.name = "timestamp"
    frame.attrs["target"] = None if market.meta.get("multi_series") else target
    frame.attrs["market"] = market.as_meta()
    return MarketSeries(frame=frame, market=market, target=target)


fetch_market = fetch


__all__ = [
    "DEFAULT_LIMIT",
    "DEFAULT_RETRIES",
    "DEFAULT_TIMEOUT",
    "KALSHI_API_BASE",
    "KALSHI_MARGIN_API_BASE",
    "POLYMARKET_DATA_BASE",
    "POLYMARKET_GAMMA_BASE",
    "RATE_LIMIT_NOTE",
    "Market",
    "MarketError",
    "MarketNotFoundError",
    "MarketRef",
    "MarketSeries",
    "detect",
    "fetch",
    "fetch_market",
    "is_market_url",
    "resolve",
]
