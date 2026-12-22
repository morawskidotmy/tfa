"""Live forecasting with a feedback loop.

Every time the source changes the runner:

1. scores the predictions it made previously against the newly arrived actuals,
2. absorbs the new observations into the current model and emits the next
   forecast immediately,
3. hands the full updated series to a background trainer, which fine-tunes or
   refits the model and hot-swaps it in for the following cycle.

That is the closed loop: predictions are graded, the model learns from the
graded data while the next forecast is already on screen.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import markets
from .data import DataError, SeriesData, load_data, unwrap_source
from .runtime import (
    MAX_EPOCHS,
    Runtime,
    RuntimeError_,
    Session,
    _clip_probability_forecast,
    _market_persist_options,
    _payload_target,
    _persisted_source,
    _round,
    _timestamp,
    _validate_horizon,
    now_iso,
)

Event = dict[str, Any]
Callback = Callable[[Event], None]


def _live_number(
    value: Any, name: str, *, positive: bool = False, minimum: float | None = None
) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum:g}")
    return number


def _live_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name} must be an integer")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return number


@dataclass
class LiveOptions:
    model: str
    source: Any
    target: str | None = None
    horizon: int | None = None
    interval: float = 2.0
    retrain: bool = True
    retrain_interval: float = 0.0
    epochs: int | None = None
    lr: float | None = None
    fill: str | None = None
    freq: str | None = None
    time_column: str | None = None
    save: bool = True
    fit_initial: bool = True
    emit: str = "change"
    max_updates: int = 0
    duration: float = 0.0
    history: int = 64
    train_timeout: float = 120.0
    market_candidates: int | str | None = None
    market_series: str | None = None
    market_limit: int | None = None
    market_start: Any = None
    market_end: Any = None
    market_interval: str | int | None = None
    market_outcome: str | None = None

    def __post_init__(self) -> None:
        self.interval = _live_number(self.interval, "interval", positive=True)
        self.retrain_interval = _live_number(self.retrain_interval, "retrain_interval", minimum=0.0)
        self.duration = _live_number(self.duration, "duration", minimum=0.0)
        self.train_timeout = _live_number(self.train_timeout, "train_timeout", positive=True)
        self.max_updates = _live_int(self.max_updates, "max_updates", minimum=0)
        if self.horizon is not None:
            self.horizon = _validate_horizon(self.horizon)
        if self.epochs is not None:
            self.epochs = _live_int(self.epochs, "epochs", minimum=1)
            if self.epochs > MAX_EPOCHS:
                raise ValueError(f"epochs must be <= {MAX_EPOCHS}")
        if self.lr is not None:
            self.lr = _live_number(self.lr, "lr", positive=True)
            if self.lr > 10:
                raise ValueError("lr must be <= 10")
        if self.fill is not None and self.fill not in {
            "interpolate",
            "ffill",
            "drop",
            "zero",
            "none",
        }:
            raise ValueError("fill must be one of: interpolate, ffill, drop, zero, none")
        if self.emit not in {"change", "always"}:
            raise ValueError("emit must be 'change' or 'always'")
        if self.target is not None and not isinstance(self.target, str):
            raise ValueError("target must be a string")
        if self.freq is not None:
            if not isinstance(self.freq, str):
                raise ValueError("freq must be a string")
            from .data import normalize_freq

            try:
                normalize_freq(self.freq)
            except DataError as exc:
                raise ValueError(str(exc)) from exc
        if self.time_column is not None and not isinstance(self.time_column, str):
            raise ValueError("time_column must be a string")
        if self.market_series is not None:
            series = str(self.market_series).lower()
            if series not in {"price", "volume", "open_interest"}:
                raise ValueError("market_series must be one of: price, volume, open_interest")
            self.market_series = series
        if self.market_limit is not None:
            self.market_limit = _live_int(self.market_limit, "market_limit", minimum=1)
            if self.market_limit > 5000:
                raise ValueError("market_limit must be <= 5000")
        if self.market_candidates is not None:
            value = self.market_candidates
            if isinstance(value, bool):
                raise ValueError("market_candidates must be an integer or 'all'")
            if isinstance(value, str):
                text = value.strip().lower()
                if text in {"all", "every", "*", "0"}:
                    self.market_candidates = "all"
                else:
                    try:
                        number = int(text)
                    except ValueError as exc:
                        raise ValueError("market_candidates must be an integer or 'all'") from exc
                    if number < 1:
                        raise ValueError("market_candidates must be >= 1")
                    self.market_candidates = number
            elif isinstance(value, int):
                if value < 1:
                    raise ValueError("market_candidates must be >= 1")
            else:
                raise ValueError("market_candidates must be an integer or 'all'")
        if self.market_interval is not None:
            if isinstance(self.market_interval, bool):
                raise ValueError("market_interval must be auto, 1m, 1h or 1d")
            if isinstance(self.market_interval, int):
                if self.market_interval <= 0:
                    raise ValueError("market_interval must be positive")
            elif str(self.market_interval).strip().lower() not in {"auto", "1m", "1h", "1d"}:
                raise ValueError("market_interval must be auto, 1m, 1h or 1d")
        if self.market_outcome is not None and not isinstance(self.market_outcome, str):
            raise ValueError("market_outcome must be a string")


class FeedbackTracker:
    """Scores earlier point forecasts against actuals as they arrive."""

    def __init__(self) -> None:
        self.pending: dict[Any, dict[str, Any]] = {}
        self.points: list[dict[str, Any]] = []
        self.n = 0
        self.abs_err = 0.0
        self.sq_err = 0.0
        self.bias = 0.0
        self.inside80 = 0
        self.inside95 = 0
        self.naive_sum = 0.0
        self.naive_n = 0
        self.per_step: dict[int, dict[str, float]] = {}
        self.last_key: Any = None
        self.last_value: float | None = None
        self.lock = threading.RLock()

    def initialize(self, frame: pd.DataFrame, target: str) -> None:
        values = frame[target].to_numpy(dtype=float)
        finite = np.isfinite(values)
        clean = values[finite]
        if clean.size > 1:
            self.naive_sum = float(np.sum(np.abs(np.diff(clean))))
            self.naive_n = int(clean.size - 1)
        if clean.size:
            last_pos = int(np.flatnonzero(finite)[-1])
            self.last_key = frame.index[last_pos]
            self.last_value = float(clean[-1])

    def register(
        self,
        future: pd.Index,
        forecast,
        records: list[dict[str, Any]],
    ) -> None:
        with self.lock:
            for i, record in enumerate(records):
                if i >= len(future):
                    break
                key = future[i]
                if key in self.pending:
                    continue
                self.pending[key] = {
                    "step": i + 1,
                    "value": record["value"],
                    "lower80": record.get("lower80"),
                    "upper80": record.get("upper80"),
                    "lower95": record.get("lower95"),
                    "upper95": record.get("upper95"),
                }
            if len(self.pending) > 5000:
                for key in list(self.pending)[: len(self.pending) - 4000]:
                    self.pending.pop(key, None)

    def score(self, frame: pd.DataFrame, target: str) -> Event | None:
        with self.lock:
            values = frame[target].to_numpy(dtype=float)
            if not len(values):
                return None
            new_rows: list[tuple[Any, float]] = []
            if self.last_key is not None:
                try:
                    mask = frame.index > self.last_key
                except TypeError:
                    mask = np.zeros(len(frame), dtype=bool)
                for key, value in zip(
                    frame.index[np.asarray(mask)], values[np.asarray(mask)], strict=False
                ):
                    if not math.isfinite(float(value)):
                        continue
                    new_rows.append((key, float(value)))
            previous = self.last_value
            for _key, value in new_rows:
                if previous is not None:
                    self.naive_sum += abs(value - previous)
                    self.naive_n += 1
                previous = value
            if new_rows:
                self.last_key, self.last_value = new_rows[-1]

            scored = 0
            newly: list[dict[str, Any]] = []
            for key in list(self.pending):
                try:
                    loc = frame.index.get_loc(key)
                except (KeyError, TypeError):
                    continue
                if isinstance(loc, slice):
                    loc = loc.start
                if not isinstance(loc, (int, np.integer)):
                    continue
                actual = float(values[loc])
                if not math.isfinite(actual):
                    continue
                info = self.pending.pop(key)
                pred = float(info["value"])
                error = pred - actual
                self.n += 1
                self.abs_err += abs(error)
                self.sq_err += error * error
                self.bias += error
                step = int(info["step"])
                bucket = self.per_step.setdefault(step, {"sum": 0.0, "n": 0.0})
                bucket["sum"] += abs(error)
                bucket["n"] += 1.0
                if (
                    info.get("lower80") is not None
                    and info.get("upper80") is not None
                    and float(info["lower80"]) <= actual <= float(info["upper80"])
                ):
                    self.inside80 += 1
                if (
                    info.get("lower95") is not None
                    and info.get("upper95") is not None
                    and float(info["lower95"]) <= actual <= float(info["upper95"])
                ):
                    self.inside95 += 1
                point = {
                    "timestamp": _timestamp(key),
                    "actual": _round(actual),
                    "predicted": _round(pred),
                    "error": _round(error),
                    "abs_error": _round(abs(error)),
                    "step": step,
                }
                newly.append(point)
                self.points.append(point)
                scored += 1
            if len(self.points) > 1000:
                self.points = self.points[-500:]
            if not scored and not new_rows:
                return None
            return {
                "event": "feedback",
                "scored": scored,
                "new_rows": len(new_rows),
                "metrics": self.metrics(),
                "points": newly[-12:],
                "timestamp": now_iso(),
            }

    def metrics(self) -> Event:
        with self.lock:
            if self.n:
                mae = self.abs_err / self.n
                rmse = float(np.sqrt(self.sq_err / self.n))
                bias = self.bias / self.n
                naive = self.naive_sum / self.naive_n if self.naive_n else None
                mase = mae / naive if naive and naive > 0 else None
                coverage80 = self.inside80 / self.n if self.n else None
                coverage95 = self.inside95 / self.n if self.n else None
            else:
                mae = rmse = bias = mase = coverage80 = coverage95 = None
            steps = {
                str(step): {
                    "n": int(bucket["n"]),
                    "mae": _round(bucket["sum"] / bucket["n"]),
                }
                for step, bucket in sorted(self.per_step.items())
                if bucket.get("n")
            }
            return {
                "n": self.n,
                "mae": _round(mae) if mae is not None else None,
                "rmse": _round(rmse) if rmse is not None else None,
                "mase": _round(mase) if mase is not None else None,
                "bias": _round(bias) if bias is not None else None,
                "coverage80": _round(coverage80) if coverage80 is not None else None,
                "coverage95": _round(coverage95) if coverage95 is not None else None,
                "per_step": steps,
                "last_points": self.points[-12:],
            }


def _signature(frame: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype=np.uint64)
    columns = "\x1f".join(str(column) for column in frame.columns).encode("utf-8")
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(columns)
    digest.update(b"\x1e")
    digest.update(hashed.tobytes())
    return digest.hexdigest()


def _is_market_source(source: Any) -> bool:
    leaf = unwrap_source(source)
    return isinstance(leaf, str) and markets.is_market_url(leaf)


def _market_url_kind(source: Any) -> str | None:
    if isinstance(source, dict):
        source = source.get("source")
    if not isinstance(source, str) or not markets.is_market_url(source):
        return None
    try:
        ref = markets.detect(source)
    except Exception:  # noqa: BLE001
        return None
    return ref.kind if ref is not None else None


class LiveRunner:
    def __init__(self, runtime: Runtime, options: LiveOptions, session: Session | None = None):
        self.runtime = runtime
        self.options = options
        self.session = session
        self.stop_event = threading.Event()
        self._emit_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._train_event = threading.Event()
        self._trainer_stop = threading.Event()
        self._trainer: threading.Thread | None = None
        self._training = False
        self._train_requested = 0
        self._train_completed = 0
        self._debouncing = False
        self._generation = 0
        self._updates = 0
        self._signature: str | None = None
        self._series: SeriesData | None = None
        self._engine = None
        self._manifest: dict[str, Any] = {}
        self._ref: str = ""
        self._target: str = ""
        self._horizon: int = 12
        self._is_adapter = False
        self._tracker = FeedbackTracker()
        self._last_train = 0.0
        self._last_saved = False
        self._callback: Callback | None = None
        self._events = 0
        self._file_stamp: tuple[float, int] | None = None
        self._market_targets: list[str] = []
        self._market_engine = None
        self._last_market_items: list[dict[str, Any]] = []

    # -- helpers -----------------------------------------------------------
    def _emit(self, event: Event) -> None:
        with self._emit_lock:
            event.setdefault("timestamp", now_iso())
            event.setdefault("generation", self._generation)
            event.setdefault("updates", self._updates)
            if self.session is not None:
                if event.get("event") == "forecast":
                    self.session.touch(
                        updates=self.session.updates + 1,
                        horizon=self._horizon,
                        message=str(event.get("reason", "")),
                    )
                elif event.get("event") == "error":
                    self.session.touch(errors=self.session.errors + 1)
            self._events += 1
            if self._callback is not None:
                self._callback(event)

    def _load(self) -> SeriesData:
        source = self.options.source
        stamp: tuple[int, int] | None = None
        if (
            isinstance(source, str)
            and not source.startswith(("http://", "https://"))
            and source != "-"
        ):
            try:
                path = Path(source).expanduser()
                stat = path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
                if self._file_stamp == stamp and self._series is not None:
                    return self._series
            except (OSError, TypeError, RuntimeError, ValueError):
                pass
        source = self.runtime._with_manifest_market_options(source, self.options.model)
        manifest_time_column = self.runtime._manifest_defaults(self.options.model).get(
            "time_column"
        )
        load_fill, load_freq, load_time_column = self.runtime._resolve_load_options(
            source,
            self.options.model,
            fill=self.options.fill,
            freq=self.options.freq,
            time_column=self.options.time_column,
        )
        time_column_hint = (
            self.options.time_column is None
            and self.runtime._input_meta(source, "time_column") is None
            and not (
                isinstance(source, dict)
                and any(key in source for key in ("timestamps", "time", "index"))
            )
            and manifest_time_column is not None
            and load_time_column == manifest_time_column
        )
        target = self.options.target
        if _is_market_source(source):
            # Market frames keep every numeric column; the explicit target is
            # selected after loading (candidate columns for event URLs).
            target = "all"
        load_kwargs = {
            "fill": load_fill,
            "freq": load_freq,
            "time_column": load_time_column,
            "market_series": self.options.market_series,
            "market_limit": self.options.market_limit,
            "market_start": self.options.market_start,
            "market_end": self.options.market_end,
            "market_interval": self.options.market_interval,
            "market_outcome": self.options.market_outcome,
            "market_candidates": self.options.market_candidates,
        }

        saved_freq = self.runtime._manifest_defaults(self.options.model).get("freq")
        saved_freq_eligible = (
            self.options.freq is None
            and self.runtime._input_meta(source, "freq") is None
            and saved_freq is not None
        )

        def finalize(series_data: SeriesData) -> SeriesData:
            if saved_freq_eligible and series_data.freq is None and series_data.time_col is None:
                series_data.freq = saved_freq
                series_data.meta["freq"] = saved_freq
            return series_data

        def load_with_retry(target_value: Any) -> SeriesData:
            try:
                return finalize(load_data(source, target=target_value, **load_kwargs))
            except DataError as exc:
                message = str(exc)
                if (
                    time_column_hint
                    and "time column" in message
                    and any(
                        token in message for token in ("not found", "not parseable", "is empty")
                    )
                ):
                    retry = {**load_kwargs, "time_column": None}
                    return finalize(load_data(source, target=target_value, **retry))
                raise

        payload_target = _payload_target(source)
        if target is None and payload_target is not None and not _is_market_source(source):
            target = payload_target
        series = None
        if target is None:
            hint = self.runtime._manifest_target_hint(self.options.model)
            if hint:
                try:
                    series = load_with_retry(hint)
                except DataError as exc:
                    message = str(exc)
                    if "target column" not in message or not any(
                        token in message for token in ("not found", "is empty")
                    ):
                        raise
        if series is None:
            series = load_with_retry(target)
        if stamp is not None:
            self._file_stamp = stamp
        return series

    def _market_forecasts(self) -> list[dict[str, Any]]:
        """Forecast every charted candidate so live mode never shows one person."""
        if not self._market_targets or self._series is None:
            return []
        series = self._series
        with self._state_lock:
            engine = self._market_engine
        if engine is None:
            engine = self.runtime._fresh_engine(self._manifest, None)
            if self._is_adapter:
                engine.params["horizon"] = max(
                    self._horizon, int(engine.params.get("horizon") or 0)
                )
                if series.freq:
                    engine.params["freq"] = series.freq
            with self._state_lock:
                self._market_engine = engine
        items: list[dict[str, Any]] = []
        for target in self._market_targets:
            try:
                values = series.values(target)
                engine.fit(values)
                forecast = engine.predict(self._horizon)
            except Exception:  # noqa: BLE001 - one bad column must not stop the chart
                continue
            mean = np.clip(np.asarray(forecast.mean, float), 0.0, 1.0)
            future = series.future_index(self._horizon)
            records = [
                {
                    "timestamp": _timestamp(future[i]) if i < len(future) else i + 1,
                    "value": _round(mean[i]),
                }
                for i in range(self._horizon)
            ]
            latest = float(values[-1])
            items.append(
                {
                    "target": target,
                    "history": self.runtime._history(series, target, limit=self.options.history),
                    "forecast": records,
                    "values": [record["value"] for record in records],
                    "latest": _round(latest),
                    "delta": _round(records[-1]["value"] - latest) if records else 0.0,
                }
            )
        return items

    def _make_forecast(
        self,
        reason: str,
        new_rows: int = 0,
        *,
        engine=None,
        generation: int | None = None,
        training: bool = False,
    ) -> Event:
        assert self._series is not None
        series = self._series
        with self._state_lock:
            if engine is None:
                engine = self._engine
            if generation is None:
                generation = self._generation
        forecast = engine.predict(self._horizon)
        market = (series.meta or {}).get("market") or {}
        forecast = _clip_probability_forecast(forecast, market, self._target)
        future = series.future_index(self._horizon)
        records: list[dict[str, Any]] = []
        for i in range(self._horizon):
            records.append(
                {
                    "timestamp": _timestamp(future[i]) if i < len(future) else i + 1,
                    "value": _round(forecast.mean[i]),
                    "lower80": _round(forecast.lower80[i])
                    if forecast.lower80 is not None
                    else None,
                    "upper80": _round(forecast.upper80[i])
                    if forecast.upper80 is not None
                    else None,
                    "lower95": _round(forecast.lower95[i])
                    if forecast.lower95 is not None
                    else None,
                    "upper95": _round(forecast.upper95[i])
                    if forecast.upper95 is not None
                    else None,
                }
            )
        self._tracker.register(future, forecast, records)
        history = self.runtime._history(series, self._target, limit=self.options.history)
        market_items: list[dict[str, Any]] = []
        if self._market_targets:
            if reason == "heartbeat" and self._last_market_items:
                market_items = self._last_market_items
            else:
                market_items = self._market_forecasts()
                self._last_market_items = market_items
        return {
            "event": "forecast",
            "model": self._ref,
            "engine": self._manifest.get("engine"),
            "backend": self._manifest.get("backend", "builtin"),
            "target": self._target,
            "horizon": self._horizon,
            "freq": series.freq,
            "source": series.source,
            "reason": reason,
            "new_rows": new_rows,
            "generation": generation,
            "weights": "previous" if training else "current",
            "training": training,
            "swapped": False,
            "forecast": records,
            "values": [record["value"] for record in records],
            "history": history,
            "metrics": self._tracker.metrics(),
            "data": series.summary(),
            "market": market if market else None,
            "market_items": market_items,
            "timestamp": now_iso(),
        }

    def _save(self, engine) -> None:
        if not self.options.save or self._series is None:
            return
        try:
            self._manifest = self.runtime.store.save_engine(
                self._ref,
                engine,
                save_state=not self._is_adapter,
                metadata={
                    "params": engine.params,
                    "horizon": self._horizon,
                    "target": self._target,
                    "freq": self._series.freq,
                    "data": {
                        "source": _persisted_source(self._series.source),
                        "rows": self._series.n,
                        "span": self._series.span,
                        "freq": self._series.freq,
                        "target": self._target,
                        "time_column": self.options.time_column or self._series.time_col,
                        "fill": (
                            self._series.meta.get("fill")
                            if isinstance(self._series.meta, dict)
                            else None
                        )
                        or self.options.fill
                        or "interpolate",
                        "market_options": _market_persist_options(self._series),
                    },
                    "metrics": self._tracker.metrics(),
                    "trained_at": now_iso(),
                },
                bump_runs=True,
            )
            self._last_saved = True
        except Exception as exc:  # noqa: BLE001 - persistence must not kill the stream
            self._emit({"event": "error", "stage": "save", "error": str(exc)})

    # -- background trainer ------------------------------------------------
    def _train_loop(self) -> None:
        while not self._trainer_stop.is_set():
            triggered = self._train_event.wait(0.25)
            if self._trainer_stop.is_set():
                break
            self._train_event.clear()
            if self._trainer_stop.is_set() or self.stop_event.is_set():
                break
            if not triggered:
                with self._state_lock:
                    has_pending = self._train_requested > self._train_completed
                if not has_pending:
                    continue
            else:
                with self._state_lock:
                    has_pending = self._train_requested > self._train_completed
                if not has_pending:
                    continue
            if self.options.retrain_interval > 0:
                remaining = self.options.retrain_interval - (time.monotonic() - self._last_train)
                if remaining > 0:
                    with self._state_lock:
                        self._debouncing = True
                    stopped = self.stop_event.wait(remaining)
                    with self._state_lock:
                        self._debouncing = False
                    if stopped:
                        break
            if self._trainer_stop.is_set() or self.stop_event.is_set():
                break
            with self._state_lock:
                requested = self._train_requested
                if requested <= self._train_completed:
                    continue
                engine = self._engine.clone() if self._engine is not None else None
                series = self._series
                generation = self._generation
                self._train_completed = requested
                if engine is None or series is None:
                    continue
                self._training = True
            started = time.perf_counter()
            self._last_train = time.monotonic()
            self._emit(
                {
                    "event": "training",
                    "model": self._ref,
                    "rows": series.n,
                    "generation": generation,
                    "epochs": self.options.epochs,
                }
            )
            try:
                y = series.values(self._target)
                if not np.all(np.isfinite(y)):
                    raise DataError(
                        f"target {self._target!r} contains missing or non-finite values; "
                        "choose a fill policy other than 'none'"
                    )
                if engine.is_fitted and engine.supports_finetune:
                    result = engine.finetune(y, epochs=self.options.epochs, lr=self.options.lr)
                else:
                    engine.fit(y)
                    result = {"engine": engine.name, "epochs": 0, "loss": None}
                check = engine.predict(self._horizon)
                if not np.all(np.isfinite(check.mean)):
                    raise RuntimeError_("trained model produced a non-finite forecast")
                if self._trainer_stop.is_set() or self.stop_event.is_set():
                    break
                with self._state_lock:
                    if self._trainer_stop.is_set() or self.stop_event.is_set():
                        break
                    if generation <= self._generation:
                        self._engine = engine
                        self._generation += 1
                        self._manifest["trained_at"] = now_iso()
                if self._trainer_stop.is_set() or self.stop_event.is_set():
                    break
                elapsed = time.perf_counter() - started
                self._save(engine)
                if self._trainer_stop.is_set() or self.stop_event.is_set():
                    break
                self._emit(
                    {
                        "event": "trained",
                        "model": self._ref,
                        "generation": self._generation,
                        "swapped": True,
                        "seconds": round(elapsed, 3),
                        "loss": result.get("loss"),
                        "epochs": result.get("epochs"),
                        "metrics": self._tracker.metrics(),
                        "rows": series.n,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - keep the live loop alive
                if not (self._trainer_stop.is_set() or self.stop_event.is_set()):
                    self._emit(
                        {
                            "event": "error",
                            "stage": "train",
                            "error": str(exc),
                            "model": self._ref,
                        }
                    )
            finally:
                self._training = False

    def _start_trainer(self) -> None:
        if not self.options.retrain:
            return
        if self._trainer is not None and self._trainer.is_alive():
            raise RuntimeError_("live runner trainer is still stopping")
        with self._state_lock:
            self._train_requested = 0
            self._train_completed = 0
            self._debouncing = False
        self._trainer_stop.clear()
        self._trainer = threading.Thread(target=self._train_loop, name="tfa-trainer", daemon=True)
        self._trainer.start()

    def _stop_trainer(self) -> None:
        self._trainer_stop.set()
        self._train_event.set()
        self.stop_event.set()
        if self._trainer is not None:
            timeout = min(float(self.options.train_timeout), 1.0)
            self._trainer.join(timeout=timeout)
            if not self._trainer.is_alive():
                self._trainer = None

    def stop(self) -> None:
        self.stop_event.set()
        self._train_event.set()

    # -- main loop ---------------------------------------------------------
    def run(self, on_event: Callback, stop_event: threading.Event | None = None) -> None:
        self._callback = on_event
        stop = stop_event or self.stop_event
        started = time.monotonic()
        failed = False
        try:
            series = self._load()
            self._series = series
            manifest, _pulled = self.runtime.resolve(self.options.model)
            self._manifest = manifest
            self._ref = manifest["name"]
            engine, manifest = self.runtime.store.load_engine(self._ref)
            self._manifest = manifest
            self._is_adapter = manifest.get("backend", "builtin") != "builtin"
            market_meta = (series.meta or {}).get("market", {})

            def match_column(name: str) -> str | None:
                if name in series.frame.columns:
                    return name
                matches = [col for col in series.frame.columns if str(col).lower() == name.lower()]
                return matches[0] if matches else None

            def leader() -> str:
                current = {
                    target: float(series.frame[target].dropna().iloc[-1])
                    for target in series.targets
                    if series.frame[target].notna().any()
                }
                return max(current, key=current.get) if current else series.targets[0]

            explicit_raw = self.options.target
            if explicit_raw is None:
                explicit_raw = _payload_target(self.options.source)
            explicit_all = explicit_raw is not None and str(explicit_raw).lower() == "all"
            explicit_target = bool(explicit_raw) and not explicit_all
            requested = ""
            if explicit_target:
                requested = str(explicit_raw)
                if "," in requested:
                    requested = requested.split(",")[0].strip()
                matched = match_column(requested)
                if matched is not None:
                    self._target = matched
                elif market_meta.get("multi_series") and requested.lower() in {
                    "price",
                    "volume",
                    "open_interest",
                }:
                    explicit_target = False
                    requested = ""
                else:
                    raise DataError(f"target {requested!r} not in {list(series.frame.columns)}")
            if not explicit_target:
                market_series = str(self.options.market_series or "").strip().lower()
                manifest_data = manifest.get("data") or {}
                manifest_target = manifest_data.get("target") or manifest.get("target")
                matched = None
                if manifest_target:
                    first = str(manifest_target).split(",")[0].strip()
                    matched = match_column(first)
                if market_series and market_meta:
                    matched_series = match_column(market_series)
                    self._target = matched_series or series.targets[0]
                elif matched is not None:
                    self._target = matched
                elif market_meta.get("multi_series"):
                    self._target = leader()
                else:
                    self._target = series.targets[0]
            self._horizon = _validate_horizon(self.options.horizon, manifest.get("horizon"))
            if self._is_adapter:
                if self.options.fit_initial or not engine.is_fitted:
                    engine.params["horizon"] = max(
                        self._horizon, int(engine.params.get("horizon") or 0)
                    )
                if series.freq:
                    engine.params["freq"] = series.freq
            y = series.values(self._target)
            if not np.all(np.isfinite(y)):
                raise DataError(
                    f"target {self._target!r} contains missing or non-finite values; "
                    "choose a fill policy other than 'none'"
                )
            if self.options.fit_initial or not engine.is_fitted:
                engine.fit(y)
            else:
                engine.absorb(y)
            self._engine = engine
            if market_meta.get("multi_series"):
                targets = list(series.targets)
                limit = self.options.market_candidates
                if isinstance(limit, int):
                    targets = targets[: max(1, limit)]
                self._market_targets = targets
            self._signature = _signature(series.frame)
            self._tracker.initialize(series.frame, self._target)
            if self.options.save and self.options.fit_initial:
                self._save(engine)
            self._emit(
                {
                    **self._make_forecast("initial"),
                    "fit_initial": self.options.fit_initial,
                }
            )
            self._start_trainer()
            self._emit({"event": "ready", "model": self._ref, "target": self._target})

            while not stop.is_set():
                remaining: float | None = None
                if self.options.duration:
                    remaining = self.options.duration - (time.monotonic() - started)
                    if remaining <= 0:
                        break
                if self.options.max_updates and self._updates >= self.options.max_updates:
                    break
                wait_time = max(0.05, float(self.options.interval))
                if remaining is not None:
                    wait_time = min(wait_time, remaining)
                if stop.wait(wait_time):
                    break
                try:
                    snapshot = self._load()
                    if self._target not in snapshot.frame.columns:
                        matches = [
                            col
                            for col in snapshot.frame.columns
                            if str(col).lower() == str(self._target).lower()
                        ]
                        if matches:
                            self._target = matches[0]
                        else:
                            raise DataError(
                                f"target {self._target!r} missing from source; "
                                f"available: {list(snapshot.frame.columns)}"
                            )
                    if self._market_targets:
                        by_lower = {str(col).lower(): col for col in snapshot.frame.columns}
                        updated_targets = []
                        for target_name in self._market_targets:
                            if target_name in snapshot.frame.columns:
                                updated_targets.append(target_name)
                            elif str(target_name).lower() in by_lower:
                                updated_targets.append(by_lower[str(target_name).lower()])
                        self._market_targets = updated_targets
                    if not np.all(np.isfinite(snapshot.values(self._target))):
                        raise DataError(
                            f"target {self._target!r} contains missing or non-finite values; "
                            "choose a fill policy other than 'none'"
                        )
                except Exception as exc:  # noqa: BLE001 - partial writes happen
                    self._file_stamp = None
                    self._emit(
                        {
                            "event": "error",
                            "stage": "load",
                            "error": str(exc),
                            "retrying_in": self.options.interval,
                        }
                    )
                    continue
                signature = _signature(snapshot.frame)
                if signature == self._signature:
                    if self.options.emit == "always":
                        self._emit(self._make_forecast("heartbeat"))
                    continue
                previous_n = self._series.n if self._series is not None else 0
                new_rows = max(0, snapshot.n - previous_n)
                self._series = snapshot
                self._signature = signature
                feedback = self._tracker.score(snapshot.frame, self._target)
                if feedback is not None:
                    self._emit(feedback)
                with self._state_lock:
                    engine = self._engine
                    generation = self._generation
                if self.options.retrain:
                    # Start the replacement fit on the new data *before* we
                    # compute, so prediction and training overlap. The captured
                    # engine is still the old one; the swap happens later.
                    with self._state_lock:
                        self._train_requested += 1
                        self._train_event.set()
                self._updates += 1
                self._emit(
                    self._make_forecast(
                        "update" if new_rows else "revision",
                        new_rows=new_rows,
                        engine=engine,
                        generation=generation,
                        training=self.options.retrain,
                    )
                )
            if self.options.retrain and self.options.max_updates:
                deadline = time.monotonic() + min(30.0, self.options.train_timeout)
                while not stop.is_set() and time.monotonic() < deadline:
                    with self._state_lock:
                        pending = self._training or (
                            self._train_requested > self._train_completed and not self._debouncing
                        )
                    if not pending:
                        break
                    if stop.wait(0.05):
                        break
        except Exception as exc:  # noqa: BLE001 - surface a final error event
            failed = True
            self._emit({"event": "error", "stage": "run", "error": str(exc)})
            raise
        finally:
            self._stop_trainer()
            status = "error" if failed else "stopped"
            try:
                self._emit(
                    {
                        "event": "stopped",
                        "model": self._ref or str(self.options.model),
                        "updates": self._updates,
                        "events": self._events,
                        "saved": self._last_saved,
                    }
                )
            finally:
                if self.session is not None:
                    self.runtime.finish_session(self.session, status=status)

    # -- convenience -------------------------------------------------------
    @property
    def engine(self):
        return self._engine

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def target(self) -> str:
        return self._target

    @property
    def series(self) -> SeriesData | None:
        return self._series
