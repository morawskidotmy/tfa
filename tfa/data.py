"""Automatic data loading, schema detection and time-series normalisation."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from . import markets

TARGET_HINTS = (
    "value",
    "y",
    "target",
    "sales",
    "demand",
    "count",
    "load",
    "price",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
    "usage",
    "traffic",
    "temperature",
    "temp",
    "consumption",
    "revenue",
    "visits",
    "users",
    "qty",
    "quantity",
    "metric",
    "observation",
)

TIME_NAMES = {
    "time",
    "timestamp",
    "date",
    "datetime",
    "ds",
    "ts",
    "period",
    "index",
    "created_at",
    "event_time",
    "observed_at",
}

MARKET_OPTION_KEYS = (
    "series",
    "limit",
    "start",
    "end",
    "interval",
    "outcome",
    "candidates",
    "timeout",
    "retries",
)


class DataError(ValueError):
    pass


@dataclass
class SeriesData:
    frame: pd.DataFrame
    targets: list[str]
    time_col: str | None = None
    freq: str | None = None
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def index(self) -> pd.Index:
        return self.frame.index

    @property
    def n(self) -> int:
        return int(len(self.frame))

    def __len__(self) -> int:
        return self.n

    @property
    def span(self) -> str:
        if not self.n:
            return "empty"
        first, last = self.frame.index[0], self.frame.index[-1]
        return f"{_fmt_index(first)} → {_fmt_index(last)}"

    def values(self, target: str | None = None) -> np.ndarray:
        if target is None:
            target = self.targets[0]
        if target not in self.frame.columns:
            raise DataError(f"target {target!r} not in {list(self.frame.columns)}")
        return self.frame[target].to_numpy(dtype=float)

    def future_index(self, horizon: int) -> pd.Index:
        if not self.n:
            return pd.RangeIndex(horizon)
        last = self.frame.index[-1]
        if isinstance(self.frame.index, pd.DatetimeIndex) and self.freq:
            aligned = True
            try:
                offset = pd.tseries.frequencies.to_offset(self.freq)
                if self.freq.startswith(("MS", "ME", "BME", "QS", "QE", "BQE", "YS", "YE", "BYE")):
                    aligned = offset.rollforward(last) == last
            except (ValueError, TypeError):
                offset = None
            if offset is not None and aligned:
                try:
                    index = pd.date_range(start=last, periods=horizon + 1, freq=offset)
                    index = index[index > last][:horizon]
                    if len(index) == horizon:
                        return index
                except (ValueError, TypeError):
                    pass
            if self.freq.startswith(("MS", "ME", "BME")):
                return pd.DatetimeIndex(
                    [last + pd.DateOffset(months=i) for i in range(1, horizon + 1)]
                )
            if self.freq.startswith(("QS", "QE", "BQE")):
                return pd.DatetimeIndex(
                    [last + pd.DateOffset(months=3 * i) for i in range(1, horizon + 1)]
                )
            if self.freq.startswith(("YS", "YE", "BYE")):
                return pd.DatetimeIndex(
                    [last + pd.DateOffset(years=i) for i in range(1, horizon + 1)]
                )
            try:
                offset = pd.tseries.frequencies.to_offset(self.freq)
                index = pd.DatetimeIndex([last + offset * (i + 1) for i in range(horizon)])
                return index
            except (ValueError, TypeError):
                pass
        if isinstance(last, (int, np.integer)):
            return pd.Index(np.arange(int(last) + 1, int(last) + horizon + 1))
        if isinstance(last, pd.Timestamp):
            return pd.date_range(start=last, periods=horizon + 1, freq="D")[1:]
        return pd.RangeIndex(horizon)

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "rows": self.n,
            "targets": self.targets,
            "time_column": self.time_col,
            "freq": self.freq,
            "span": self.span,
            "warnings": self.warnings,
            **self.meta,
        }


def _fmt_index(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return (
            value.isoformat(sep=" ")
            if value.time() != pd.Timestamp(0).time()
            else value.date().isoformat()
        )
    return str(value)


def normalize_freq(freq: str | None) -> str | None:
    if not freq:
        return None
    mapping = {
        "H": "h",
        "T": "min",
        "S": "s",
        "L": "ms",
        "M": "ME",
        "Q": "QE",
        "Y": "YE",
        "A": "YE",
        "BM": "BME",
        "BQ": "BQE",
        "BA": "BYE",
    }
    text = str(freq).strip()
    if text in mapping:
        text = mapping[text]
    try:
        return pd.tseries.frequencies.to_offset(text).freqstr
    except (ValueError, TypeError):
        raise DataError(f"invalid frequency {freq!r}") from None


def _freq_from_delta(seconds: float) -> str:
    if seconds <= 0:
        return "s"
    if seconds < 1:
        return f"{max(1, round(seconds * 1000))}ms"
    if seconds < 60:
        return f"{max(1, round(seconds))}s"
    if seconds < 3600:
        return f"{max(1, round(seconds / 60))}min"
    if seconds < 86400:
        return f"{max(1, round(seconds / 3600))}h"
    if seconds < 6.5 * 86400:
        return f"{max(1, round(seconds / 86400))}D"
    if seconds < 27 * 86400:
        return f"{max(1, round(seconds / (7 * 86400)))}W"
    if seconds < 60 * 86400:
        return "MS"
    if seconds < 200 * 86400:
        return "QS"
    if seconds < 500 * 86400:
        return "YS"
    return "YS"


def _deltas_seconds(index: pd.DatetimeIndex) -> np.ndarray:
    """Unit-safe positive deltas between consecutive timestamps."""
    unit = getattr(index, "unit", "ns")
    factor = {"ns": 1e9, "us": 1e6, "ms": 1e3, "s": 1.0}.get(str(unit), 1e9)
    deltas = np.diff(index.asi8) / factor
    return deltas[deltas > 0]


def infer_freq(index: pd.Index) -> str | None:
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return None
    deltas = _deltas_seconds(index)
    if deltas.size == 0:
        return None
    median = float(np.median(deltas))
    if median <= 0:
        return None
    freq = _freq_from_delta(median)
    if freq.endswith("W"):
        # Keep the observed weekday instead of snapping to pandas' W-SUN anchor.
        freq = f"{max(1, round(median / 86400))}D"
    # Snap month/quarter/year boundaries to the observed phase.
    if freq in {"MS", "ME"}:
        median_day = float(np.median(index.day))
        if median_day >= 25:
            freq = "ME"
        elif median_day <= 3:
            freq = "MS"
    return normalize_freq(freq)


def _parse_times(series: pd.Series, *, explicit: bool = False) -> pd.Series | None:
    name = str(series.name or "").strip().lower()
    if pd.api.types.is_numeric_dtype(series):
        if not explicit and name not in TIME_NAMES:
            return None
        values = pd.to_numeric(series, errors="coerce")
        finite = values.dropna()
        if finite.empty:
            return None
        median = float(finite.abs().median())
        try:
            if median > 1e16:
                parsed = pd.to_datetime(values, unit="ns", errors="coerce")
            elif median > 1e14:
                parsed = pd.to_datetime(values, unit="us", errors="coerce")
            elif median > 1e11:
                parsed = pd.to_datetime(values, unit="ms", errors="coerce")
            elif median > 1e8:
                parsed = pd.to_datetime(values, unit="s", errors="coerce")
            else:
                return None
        except (ValueError, TypeError, OverflowError):
            return None
        if parsed.notna().mean() >= 0.8:
            return parsed
        return None
    text = series.astype(str).str.strip()
    if not len(text):
        return None
    try:
        parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    except (ValueError, TypeError, OverflowError):
        try:
            parsed = pd.to_datetime(text, errors="coerce", format="mixed", utc=True)
        except (ValueError, TypeError, OverflowError):
            return None
    if parsed.notna().mean() >= 0.8:
        return parsed
    return None


def _numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_timedelta64_dtype(series):
        return pd.Series(np.nan, index=series.index, dtype=float)
    return pd.to_numeric(series, errors="coerce")


def _pick_target(frame: pd.DataFrame, explicit: str | None) -> list[str]:
    if explicit:
        raw = [piece.strip() for piece in str(explicit).split(",") if piece.strip()]
        if len(raw) == 1 and raw[0].lower() == "all":
            numeric = [str(c) for c in frame.columns if _numeric(frame[c]).notna().mean() >= 0.5]
            if not numeric:
                raise DataError("no numeric columns available as targets")
            return numeric
        picks: list[str] = []
        for piece in raw:
            if piece in frame.columns:
                picks.append(piece)
                continue
            matches = [c for c in frame.columns if str(c).lower() == piece.lower()]
            if matches:
                picks.append(matches[0])
                continue
            raise DataError(
                f"target column {piece!r} not found; available columns: {list(frame.columns)}"
            )
        return picks

    numeric_cols = [c for c in frame.columns if _numeric(frame[c]).notna().mean() >= 0.5]
    if not numeric_cols:
        raise DataError(
            "no numeric value column found; pass --target with the column that holds the values"
        )
    lower_map = {str(c).strip().lower(): c for c in numeric_cols}
    for hint in TARGET_HINTS:
        if hint in lower_map:
            return [lower_map[hint]]
    # Drop obvious row-id columns.
    filtered = []
    for c in numeric_cols:
        name = str(c).strip().lower()
        values = _numeric(frame[c]).dropna()
        if name in {"id", "index", "idx", "row", "row_id"} and values.is_monotonic_increasing:
            continue
        filtered.append(c)
    return filtered or numeric_cols[-1:]


def _read_csv_text(text: str, delimiter: str | None = None) -> pd.DataFrame:
    if delimiter:
        separators: list[str | None] = [delimiter]
    else:
        first_line = text.splitlines()[0] if text.splitlines() else ""
        if any(char in first_line for char in ",\t;|"):
            separators = [None, ",", "\t", ";", "|"]
        else:
            separators = [","]
    last_error: Exception | None = None
    for sep in separators:
        for engine in ("python", "c"):
            try:
                return pd.read_csv(
                    io.StringIO(text),
                    sep=sep,
                    engine=engine,
                    skipinitialspace=True,
                    on_bad_lines="skip" if engine == "python" else "warn",
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
    raise DataError(f"could not parse CSV: {last_error}")


def _read_json_text(text: str) -> pd.DataFrame:
    try:
        payload = json.loads(text)
    except (ValueError, RecursionError) as exc:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) > 1:
            try:
                records = [json.loads(line) for line in lines]
            except (ValueError, RecursionError):
                records = []
            if records and all(isinstance(record, dict) for record in records):
                return _payload_frame(records)
        raise DataError(f"invalid JSON: {exc}") from exc
    return _payload_frame(payload)


def _read_jsonl_text(text: str) -> pd.DataFrame:
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except (ValueError, RecursionError) as exc:
            raise DataError(f"invalid JSONL: {exc}") from exc
    if not records:
        raise DataError("empty JSONL payload")
    return _payload_frame(records)


MAX_PAYLOAD_DEPTH = 20


def _payload_frame(payload: Any, _depth: int = 0) -> pd.DataFrame:
    if _depth > MAX_PAYLOAD_DEPTH:
        raise DataError("nested payload is too deep")
    if isinstance(payload, pd.DataFrame):
        return payload.copy()
    if isinstance(payload, pd.Series):
        return payload.to_frame(name=payload.name or "value")
    if isinstance(payload, dict):
        if "csv" in payload and isinstance(payload["csv"], str):
            if not payload["csv"].strip():
                raise DataError("CSV payload is empty")
            return _read_csv_text(payload["csv"])
        if "records" in payload and isinstance(payload["records"], list):
            try:
                return pd.DataFrame(payload["records"])
            except (TypeError, ValueError) as exc:
                raise DataError(f"invalid records payload: {exc}") from exc
        if "data" in payload and "values" not in payload:
            return _payload_frame(payload["data"], _depth + 1)
        if "values" in payload:
            values = payload["values"]
            timestamps = payload.get("timestamps")
            if timestamps is None:
                timestamps = payload.get("time")
            if timestamps is None:
                timestamps = payload.get("index")
            target_name = str(payload.get("target") or payload.get("name") or "value")
            if isinstance(values, dict):
                scalar_dict = all(
                    not isinstance(value, (list, tuple, dict, set, pd.Series, np.ndarray))
                    for value in values.values()
                )
                try:
                    frame = pd.DataFrame([values]) if scalar_dict else pd.DataFrame(values)
                except (TypeError, ValueError) as exc:
                    raise DataError(f"invalid values payload: {exc}") from exc
                if timestamps is not None:
                    if isinstance(timestamps, (list, tuple, pd.Index, pd.Series, np.ndarray)):
                        stamps = list(timestamps)
                    else:
                        stamps = [timestamps]
                    if len(stamps) != len(frame):
                        raise DataError(
                            f"timestamps length ({len(stamps)}) does not match "
                            f"values length ({len(frame)})"
                        )
                    time_name = str(payload.get("time_column") or "timestamp")
                    if time_name in frame.columns:
                        raise DataError(f"time column {time_name!r} collides with a value column")
                    frame.insert(0, time_name, stamps)
                return frame
            try:
                sequence = list(values)
            except TypeError as exc:
                raise DataError("values must be a sequence or object") from exc
            try:
                frame = pd.DataFrame({target_name: sequence})
            except (TypeError, ValueError) as exc:
                raise DataError(f"invalid values payload: {exc}") from exc
            if timestamps is not None:
                if isinstance(timestamps, (list, tuple, pd.Index, pd.Series, np.ndarray)):
                    stamps = list(timestamps)
                else:
                    stamps = [timestamps]
                if len(stamps) != len(frame):
                    raise DataError(
                        f"timestamps length ({len(stamps)}) does not match "
                        f"values length ({len(frame)})"
                    )
                time_name = str(payload.get("time_column") or "timestamp")
                if time_name in frame.columns:
                    raise DataError(f"time column {time_name!r} collides with a value column")
                frame.insert(0, time_name, stamps)
            return frame
        if payload and all(
            not isinstance(value, (list, tuple, dict, set, pd.Series, np.ndarray))
            for value in payload.values()
        ):
            return pd.DataFrame([payload])
        try:
            return pd.DataFrame(payload)
        except ValueError as exc:
            raise DataError(f"cannot turn JSON object into a table: {exc}") from exc
    if isinstance(payload, list):
        if not payload:
            raise DataError("empty data payload")
        if all(isinstance(item, dict) for item in payload):
            return pd.DataFrame(payload)
        if all(isinstance(item, (list, tuple)) for item in payload):
            return pd.DataFrame(payload)
        return pd.DataFrame({"value": payload})
    raise DataError(f"unsupported data payload of type {type(payload).__name__}")


MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024


def _download(url: str) -> tuple[bytes, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "tfa/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - user supplied
            content_type = response.headers.get_content_type()
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise DataError(
                        f"download exceeds {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB limit: {url}"
                    )
                chunks.append(chunk)
            return b"".join(chunks), content_type
    except DataError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise DataError(f"could not download {url}: {reason}") from exc


WRAPPER_KEYS = (
    set(MARKET_OPTION_KEYS)
    | {f"market_{key}" for key in MARKET_OPTION_KEYS}
    | {"source", "target", "time_column", "freq", "fill"}
)
MAX_SOURCE_WRAPPER_DEPTH = 20


def _scalar_option(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _wrapper_like(source: Any) -> bool:
    if not isinstance(source, dict) or "source" not in source:
        return False
    if not set(source).issubset(WRAPPER_KEYS):
        return False
    if not isinstance(source["source"], (str, Path, dict)):
        return False
    return all(key == "source" or _scalar_option(value) for key, value in source.items())


def is_source_wrapper(source: Any) -> bool:
    current = source
    depth = 0
    while _wrapper_like(current):
        inner = current["source"]
        if isinstance(inner, (str, Path)):
            return True
        current = inner
        depth += 1
        if depth > MAX_SOURCE_WRAPPER_DEPTH:
            return False
    return False


def wrapper_options(source: Any) -> dict[str, Any]:
    options: dict[str, Any] = {}
    current = source
    depth = 0
    while _wrapper_like(current):
        if depth > MAX_SOURCE_WRAPPER_DEPTH:
            raise DataError("data source wrapper nesting is too deep")
        for key in MARKET_OPTION_KEYS:
            alias = f"market_{key}"
            if key not in options:
                if key in current and current[key] is not None:
                    options[key] = current[key]
                elif alias in current and current[alias] is not None:
                    options[key] = current[alias]
        current = current["source"]
        depth += 1
    return options


def wrapper_fields(source: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    current = source
    depth = 0
    while _wrapper_like(current):
        if depth > MAX_SOURCE_WRAPPER_DEPTH:
            raise DataError("data source wrapper nesting is too deep")
        for key, value in current.items():
            if key != "source" and key not in fields:
                fields[key] = value
        current = current["source"]
        depth += 1
    return fields


def unwrap_source(source: Any) -> Any:
    current = source
    depth = 0
    while _wrapper_like(current):
        current = current["source"]
        depth += 1
        if depth > MAX_SOURCE_WRAPPER_DEPTH:
            raise DataError("data source wrapper nesting is too deep")
    return current


def resolve_source_path(source: Any, base_dir: Any) -> Any:
    """Resolve relative file leaves against ``base_dir`` while preserving wrappers."""
    if base_dir is None:
        return source

    def resolve_leaf(value: Any) -> Any:
        if isinstance(value, Path):
            value = str(value)
        if not isinstance(value, str) or not value or value == "-":
            return value
        if "\n" in value or "://" in value or value.lstrip().startswith(("{", "[")):
            return value
        try:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = Path(base_dir).expanduser() / path
            return str(path.resolve())
        except (OSError, RuntimeError, ValueError) as exc:
            raise DataError(f"invalid data path {value!r}: {exc}") from exc

    if isinstance(source, (str, Path)):
        return resolve_leaf(source)
    if _wrapper_like(source):
        leaf = source["source"]
        if isinstance(leaf, dict):
            new_leaf = resolve_source_path(leaf, base_dir)
        else:
            new_leaf = resolve_leaf(leaf)
        if new_leaf is leaf:
            return source
        return {**source, "source": new_leaf}
    return source


def _expand_path(source: Any) -> Path:
    try:
        return Path(source).expanduser()
    except (OSError, RuntimeError, ValueError) as exc:
        raise DataError(f"invalid data path {source!r}: {exc}") from exc


def _read_source(
    source: Any,
    delimiter: str | None,
    market_options: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Return (frame, source label, suffix)."""
    if isinstance(source, pd.DataFrame):
        return source.copy(), "dataframe", ".csv"
    if isinstance(source, pd.Series):
        return source.to_frame(name=source.name or "value"), "series", ".csv"
    if _wrapper_like(source):
        leaf = unwrap_source(source)
        inherited = wrapper_options(source)
        options = {**inherited, **(market_options or {})}
        return _read_source(leaf, delimiter, options)
    if isinstance(source, (list, tuple, dict)):
        return _payload_frame(source), "inline", ".json"
    if isinstance(source, Path):
        source = str(source)
    if not isinstance(source, str):
        raise DataError(f"unsupported source type {type(source).__name__}")

    text_source = source
    if text_source == "-":
        import sys

        text = sys.stdin.read()
        return _read_csv_text(text, delimiter), "stdin", ".csv"
    if source.startswith(("http://", "https://")):
        if markets.is_market_url(source):
            options = {
                key: value for key, value in (market_options or {}).items() if value is not None
            }
            try:
                market_series = markets.fetch(source, **options)
            except markets.MarketError as exc:
                raise DataError(str(exc)) from exc
            frame = market_series.frame.copy()
            frame.attrs["market"] = market_series.meta
            frame.attrs["target"] = market_series.target
            return frame, source, ".markets"
        raw, content_type = _download(source)
        text = raw.decode("utf-8", errors="replace")
        suffix = Path(urlparse(source).path).suffix.lower()
        if not suffix:
            suffix = ".csv" if "csv" in content_type else ".json"
        return _read_text(text, suffix, delimiter), source, suffix
    if "\n" in source:
        stripped = source.lstrip()
        if stripped.startswith(("{", "[")):
            return _read_text(source, ".json", delimiter), "inline", ".json"
        first_line = source.splitlines()[0]
        suffix = ".tsv" if "\t" in first_line and "," not in first_line else ".csv"
        return _read_text(source, suffix, delimiter), "inline", suffix
    stripped = source.lstrip()
    if stripped.startswith(("{", "[")) and len(stripped) > 2:
        return _read_text(source, ".json", delimiter), "inline", ".json"

    path = _expand_path(source)
    try:
        exists = path.exists()
        is_file = path.is_file() if exists else False
        resolved = str(path.resolve()) if exists else str(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DataError(f"invalid data path {path}: {exc}") from exc
    if not exists:
        raise DataError(
            f"data source not found: {path}\n"
            f"Tip: pass a CSV/JSON file, a URL, or inline CSV via --data"
        )
    if not is_file:
        raise DataError(f"data source is not a file: {path}")
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        try:
            return pd.read_parquet(path), resolved, suffix
        except ImportError as exc:
            raise DataError("parquet support needs pyarrow: uv pip install 'tfa[parquet]'") from exc
        except (OSError, ValueError) as exc:
            raise DataError(f"could not read {path}: {exc}") from exc
    if suffix in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(path), resolved, suffix
        except ImportError as exc:
            raise DataError("Excel support needs openpyxl: uv pip install 'tfa[excel]'") from exc
        except (OSError, ValueError) as exc:
            raise DataError(f"could not read {path}: {exc}") from exc
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise DataError(f"could not read {path}: {exc}") from exc
    return _read_text(text, suffix, delimiter), resolved, suffix


def _read_text(text: str, suffix: str, delimiter: str | None) -> pd.DataFrame:
    if not text.strip():
        raise DataError("data source is empty")
    if suffix in {".json"}:
        return _read_json_text(text)
    if suffix in {".jsonl", ".ndjson"}:
        return _read_jsonl_text(text)
    if suffix in {".tsv", ".tab"}:
        return _read_csv_text(text, delimiter or "\t")
    if suffix in {".csv", ".txt", ""}:
        return _read_csv_text(text, delimiter)
    # Unknown extension: try JSON, then CSV.
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            return _read_json_text(text)
        except DataError:
            pass
    return _read_csv_text(text, delimiter)


def _normalize(
    frame: pd.DataFrame,
    *,
    time_column: str | None,
    target: str | None,
    freq: str | None,
    fill: str,
    resample: bool,
    source: str,
) -> SeriesData:
    if frame.empty:
        raise DataError("data source has no rows")
    attrs = dict(getattr(frame, "attrs", {}) or {})
    market_meta = attrs.get("market")
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.duplicated().any():
        seen: dict[str, int] = {}
        columns = []
        for col in frame.columns:
            count = seen.get(col, 0)
            seen[col] = count + 1
            columns.append(f"{col}.{count}" if count else col)
        frame.columns = columns
    empty_columns = {
        str(column).strip().lower() for column in frame.columns if frame[column].isna().all()
    }
    frame = frame.dropna(axis=1, how="all")
    if frame.empty:
        raise DataError("all columns are empty")

    warnings: list[str] = []
    time_series: pd.Series | None = None
    selected_time = time_column
    if time_column:
        matches = [c for c in frame.columns if str(c).lower() == str(time_column).lower()]
        if matches:
            selected_time = matches[0]
            time_series = _parse_times(frame[selected_time], explicit=True)
            if time_series is None:
                raise DataError(f"time column {selected_time!r} is not parseable as timestamps")
            frame = frame.drop(columns=[selected_time])
        elif isinstance(frame.index, pd.DatetimeIndex) and (
            (frame.index.name and str(frame.index.name).lower() == str(time_column).lower())
            or (not frame.index.name and str(time_column).lower() == "timestamp")
        ):
            time_series = pd.Series(frame.index, index=frame.index)
            selected_time = time_column
        else:
            raise DataError(
                f"time column {time_column!r} not found; columns: {list(frame.columns)}"
            )
    elif isinstance(frame.index, pd.DatetimeIndex):
        time_series = pd.Series(frame.index, index=frame.index)
        selected_time = frame.index.name or "timestamp"
    else:
        for col in list(frame.columns):
            if str(col).lower() in TIME_NAMES:
                parsed = _parse_times(frame[col])
                if parsed is not None:
                    selected_time = col
                    time_series = parsed
                    frame = frame.drop(columns=[col])
                    break
        if time_series is None:
            for col in list(frame.columns):
                parsed = _parse_times(frame[col])
                if parsed is not None:
                    selected_time = col
                    time_series = parsed
                    frame = frame.drop(columns=[col])
                    break

    if target is None:
        hinted = attrs.get("target")
        if hinted and hinted in frame.columns:
            target = str(hinted)
    if target and str(target).lower() != "all":
        requested = [piece.strip() for piece in str(target).split(",") if piece.strip()]
        for name in requested:
            if name.lower() in empty_columns and not any(
                str(column).lower() == name.lower() for column in frame.columns
            ):
                raise DataError(f"target column {name!r} is empty")
    targets = _pick_target(frame, target)
    if not targets:
        raise DataError("no target columns selected")
    values = pd.DataFrame(index=range(len(frame)))
    for col in targets:
        numeric = _numeric(frame[col])
        if numeric.notna().mean() < 0.5:
            raise DataError(f"target column {col!r} is not numeric")
        values[col] = numeric.to_numpy()
    if time_series is not None:
        times = pd.DatetimeIndex(time_series)
        values.index = times
        time_col = selected_time
        if values.index.hasnans:
            values = values[~values.index.isna()]
            warnings.append("dropped rows with unparseable timestamps")
        if values.empty:
            raise DataError("no parseable timestamps left")
    else:
        values.index = pd.RangeIndex(len(values))
        time_col = None
        warnings.append("no timestamp column detected; using an integer index")

    values = values[~values.index.duplicated(keep="last")].sort_index()
    duplicates = len(frame) - len(values)
    if duplicates:
        warnings.append(f"removed {duplicates} duplicate timestamp(s), keeping the last")

    infinite = int(np.isinf(values.to_numpy(dtype=float)).sum())
    if infinite:
        values = values.replace([np.inf, -np.inf], np.nan)
        warnings.append(f"treated {infinite} infinite value(s) as missing")
    missing = int(values.isna().sum().sum())
    effective_fill = "ffill" if market_meta and fill == "interpolate" else fill
    if missing:
        if effective_fill == "drop":
            values = values.dropna()
        elif effective_fill == "zero":
            values = values.fillna(0.0)
        elif effective_fill == "ffill":
            values = values.ffill()
        elif effective_fill == "none":
            warnings.append(f"{missing} missing value(s) left in place")
        else:
            try:
                if isinstance(values.index, pd.DatetimeIndex):
                    values = values.interpolate(method="time", limit_direction="forward")
                else:
                    values = values.interpolate(method="linear", limit_direction="forward")
            except (ValueError, TypeError):
                values = values.ffill()
        remaining = int(values.isna().sum().sum())
        if effective_fill in {"ffill", "interpolate"}:
            leading = values.isna().any(axis=1)
            if leading.any():
                dropped = int(leading.sum())
                values = values.loc[~leading]
                warnings.append(
                    f"dropped {dropped} row(s) with missing values that cannot be "
                    "filled from the past"
                )
        if missing and effective_fill != "none":
            warnings.append(
                f"filled {missing - remaining} missing value(s) using '{effective_fill}'"
            )
    if values.empty:
        raise DataError("no rows left after cleaning missing values")

    if freq:
        normalized = normalize_freq(freq)
    elif isinstance(values.index, pd.DatetimeIndex):
        normalized = infer_freq(values.index)
    else:
        normalized = None

    if resample and isinstance(values.index, pd.DatetimeIndex) and normalized:
        try:
            resampled = values.resample(normalized).mean()
            if effective_fill == "drop":
                resampled = resampled.dropna()
            elif effective_fill == "zero":
                resampled = resampled.fillna(0.0)
            elif effective_fill == "ffill":
                resampled = resampled.ffill()
            elif effective_fill == "none":
                if resampled.isna().any().any():
                    warnings.append("resampled series keeps missing values (fill='none')")
            else:
                resampled = resampled.interpolate(method="time", limit_direction="forward")
            if effective_fill in {"ffill", "interpolate"}:
                empty_rows = resampled.isna().any(axis=1)
                if empty_rows.any():
                    dropped = int(empty_rows.sum())
                    resampled = resampled.loc[~empty_rows]
                    warnings.append(f"dropped {dropped} resampled row(s) with missing values")
            values = resampled
            warnings.append(f"resampled to {normalized}")
        except (ValueError, TypeError) as exc:
            warnings.append(f"resample failed: {exc}")

    if isinstance(values.index, pd.DatetimeIndex) and len(values) > 2:
        diffs = _deltas_seconds(values.index)
        if diffs.size and float(np.std(diffs)) > 0.25 * max(float(np.mean(diffs)), 1e-9):
            warnings.append("irregular sampling detected; forecasts use the median interval")
    if normalized and isinstance(values.index, pd.DatetimeIndex):
        values.index.freq = None  # inferred metadata only; avoids pandas surprises

    if any(values[col].nunique(dropna=True) <= 1 for col in values.columns):
        warnings.append("at least one target is constant")

    if market_meta:
        source_type = "market"
    elif "://" in source:
        source_type = "url"
    elif source in {"inline", "stdin", "dataframe", "series"}:
        source_type = source
    else:
        source_type = Path(source).suffix.lstrip(".") or "file"
    meta = {
        "rows": int(len(values)),
        "targets": targets,
        "time_column": time_col,
        "freq": normalized,
        "source_type": source_type,
        "fill": effective_fill,
    }
    if market_meta:
        meta["market"] = market_meta
        status = str(market_meta.get("status") or "").lower()
        title = str(market_meta.get("title") or "market")
        if status in {"closed", "resolved", "settled"}:
            warnings.append(f"market is closed/resolved: {title}")
        if targets and targets[0] == "price" and market_meta.get("market_type") != "perpetual":
            target_values = values[targets[0]].to_numpy(dtype=float)
            if target_values.size:
                low, high = float(np.nanmin(target_values)), float(np.nanmax(target_values))
                last = float(target_values[-1])
                if high - low < 0.002 or last <= 0.001 or last >= 0.999:
                    warnings.append(
                        "market price is effectively resolved (near 0 or 1); forecasts are "
                        "not informative"
                    )
                if "up or down" in title.lower() or (
                    normalized in {"1min", "5min", "15min"} and len(values) < 500
                ):
                    warnings.append(
                        "this is a short-horizon binary probability market, not the underlying "
                        "asset price"
                    )
        skipped = market_meta.get("skipped_candidates") or []
        if skipped:
            names = ", ".join(str(row.get("candidate") or row.get("ticker")) for row in skipped)
            warnings.append(f"skipped contracts without price history: {names}")
    return SeriesData(
        frame=values,
        targets=targets,
        time_col=time_col,
        freq=normalized,
        source=source,
        meta=meta,
        warnings=warnings,
    )


def load_data(
    source: Any = None,
    *,
    csv: str | None = None,
    values: Any = None,
    timestamps: Any = None,
    target: str | None = None,
    time_column: str | None = None,
    freq: str | None = None,
    fill: str | None = None,
    resample: bool = False,
    delimiter: str | None = None,
    market_series: str | None = None,
    market_limit: int | None = None,
    market_start: Any = None,
    market_end: Any = None,
    market_interval: str | int | None = None,
    market_outcome: str | None = None,
    market_candidates: int | str | None = None,
    market_timeout: float | None = None,
    market_retries: int | None = None,
) -> SeriesData:
    """Load and normalise a time series from almost anything.

    ``source`` may be a path, URL, inline CSV/JSON text, list of values, dict
    payload or pandas object.  ``csv``/``values``/``timestamps`` provide the same
    functionality for API callers.

    Kalshi and Polymarket URLs are detected automatically.  ``market_*``
    arguments tune those reads (``price``/``volume``/``open_interest`` target,
    point limit, date range, interval and Polymarket outcome); they are ignored
    for ordinary data sources.
    """
    if isinstance(source, SeriesData):
        return source
    if values is not None:
        source = {
            "values": values,
            "timestamps": timestamps,
            "target": target,
            "time_column": time_column,
        }
        target = None
    elif csv is not None:
        source = {"csv": csv}
        target = target
    if source is None:
        raise DataError("no data source supplied")
    if fill is not None and fill not in {"interpolate", "ffill", "drop", "zero", "none"}:
        raise DataError("fill must be one of: interpolate, ffill, drop, zero, none")

    market_options = {
        "series": market_series,
        "limit": market_limit,
        "start": market_start,
        "end": market_end,
        "interval": market_interval,
        "outcome": market_outcome,
        "candidates": market_candidates,
        "timeout": market_timeout,
        "retries": market_retries,
    }
    metadata_source: dict[str, Any] | None = None
    if _wrapper_like(source):
        for key, value in wrapper_options(source).items():
            if market_options.get(key) is None:
                market_options[key] = value
        metadata_source = wrapper_fields(source)
    elif isinstance(source, dict) and any(
        key in source for key in ("values", "csv", "records", "data")
    ):
        metadata_source = source
    effective_market_options = {
        key: value for key, value in market_options.items() if value is not None
    }
    frame, label, _suffix = _read_source(source, delimiter, effective_market_options)
    if not isinstance(frame, pd.DataFrame):
        frame = _payload_frame(frame)
    if metadata_source is not None:
        if target is None and isinstance(metadata_source.get("target"), str):
            target = metadata_source.get("target") or None
        if (not isinstance(time_column, str) or not time_column) and isinstance(
            metadata_source.get("time_column"), str
        ):
            time_column = metadata_source.get("time_column") or None
        if (not isinstance(freq, str) or not freq) and isinstance(metadata_source.get("freq"), str):
            freq = metadata_source.get("freq") or None
        if fill is None and isinstance(metadata_source.get("fill"), str):
            fill = metadata_source.get("fill")
    if fill is None:
        fill = "interpolate"
    if fill not in {"interpolate", "ffill", "drop", "zero", "none"}:
        raise DataError("fill must be one of: interpolate, ffill, drop, zero, none")
    series = _normalize(
        frame,
        time_column=time_column,
        target=target,
        freq=freq,
        fill=fill,
        resample=resample,
        source=label,
    )
    if effective_market_options and series.meta.get("market") is not None:
        series.meta["market_request"] = effective_market_options
    return series
