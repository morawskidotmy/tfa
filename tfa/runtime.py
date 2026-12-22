"""High-level runtime shared by the CLI, TUI and HTTP server."""

from __future__ import annotations

import difflib
import importlib.util
import math
import os
import shutil
import tempfile
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import catalog, config, markets
from .data import (
    DataError,
    SeriesData,
    is_source_wrapper,
    load_data,
    resolve_source_path,
    unwrap_source,
    wrapper_fields,
    wrapper_options,
)
from .metrics import clean_metrics, evaluate
from .modelfile import Modelfile, ModelfileError
from .modelfile import parse as parse_modelfile
from .models import UnknownModelError, build_engine, resolve_engine_name
from .models.base import ModelError
from .models.utils import infer_seasonality
from .store import ModelExists, ModelNotFound, ModelStore, StoreError, normalize_ref, now_iso

Json = dict[str, Any]


class RuntimeError_(RuntimeError):
    pass


@dataclass
class Session:
    id: str
    model: str
    mode: str
    source: str = ""
    target: str | None = None
    horizon: int | None = None
    status: str = "running"
    started_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    updates: int = 0
    errors: int = 0
    message: str = ""
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def touch(self, **fields: Any) -> None:
        for key, value in fields.items():
            setattr(self, key, value)
        self.updated_at = now_iso()

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "mode": self.mode,
            "source": self.source,
            "target": self.target,
            "horizon": self.horizon,
            "status": self.status,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "updates": self.updates,
            "errors": self.errors,
            "message": self.message,
        }


def _timestamp(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _round(value: Any, digits: int = 6) -> float:
    return round(float(value), digits)


def _split_targets(value: str | None) -> list[str]:
    if not value:
        return []
    return [piece.strip() for piece in str(value).split(",") if piece.strip()]


def _persisted_source(source: Any) -> str:
    if not isinstance(source, str) or not source:
        return ""
    if source.startswith(("http://", "https://")):
        return source
    if source in {"inline", "stdin", "dataframe", "series"}:
        return ""
    try:
        path = Path(source).expanduser()
        if path.exists():
            return str(path.resolve())
    except (OSError, RuntimeError, ValueError):
        return ""
    return str(path) if path.is_absolute() else ""


def _market_persist_options(series: SeriesData) -> dict[str, Any] | None:
    meta = series.meta if isinstance(series.meta, dict) else {}
    market = meta.get("market")
    if not isinstance(market, dict):
        return None
    options = dict(meta.get("market_request") or {})
    if "series" not in options:
        if market.get("multi_series"):
            options["series"] = "price"
        elif market.get("series") in {"price", "volume", "open_interest"}:
            options["series"] = market["series"]
    if "outcome" not in options and market.get("outcome"):
        options["outcome"] = market["outcome"]
    if "candidates" not in options and market.get("multi_series"):
        count = market.get("candidate_count")
        if isinstance(count, int) and count > 0:
            options["candidates"] = count
    return options or None


def _market_series_requested(data: Any) -> bool:
    return is_source_wrapper(data) and "series" in wrapper_options(data)


def _payload_target(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    target = data.get("target")
    if isinstance(target, str) and target:
        return target
    target = wrapper_fields(data).get("target")
    if isinstance(target, str) and target:
        return target
    return None


def _canonical_targets(series: SeriesData, target: str | None) -> str | None:
    if target is None:
        return None
    text = str(target)
    if text.lower() == "all":
        return "all"
    resolved: list[str] = []
    for name in _split_targets(text):
        if name in series.frame.columns:
            resolved.append(name)
            continue
        matches = [col for col in series.frame.columns if str(col).lower() == name.lower()]
        if not matches:
            raise DataError(f"target column(s) {name} not in {list(series.frame.columns)}")
        resolved.append(matches[0])
    return ",".join(resolved)


MAX_HORIZON = 10000
MAX_EPOCHS = 100000
MAX_CHANGEPOINTS = 50
MAX_LAGS = 1024
MAX_HIDDEN_LAYERS = 4
MAX_HIDDEN_WIDTH = 512
MAX_BATCH_SIZE = 100000
MAX_FOURIER = 50
MAX_SEASONALITY = 10000


def _validate_params(value: Any, label: str = "params") -> None:
    if label == "params":
        if value is None:
            return
        if not isinstance(value, dict):
            raise RuntimeError_("params must be a JSON object")
    stack: list[tuple[Any, str]] = [(value, label)]
    while stack:
        current, current_label = stack.pop()
        if current is None or isinstance(current, bool):
            continue
        if isinstance(current, str):
            try:
                number = float(current)
            except ValueError:
                continue
            if not math.isfinite(number):
                raise RuntimeError_(f"{current_label} must be finite")
            continue
        if isinstance(current, (int, float, np.number)):
            if not math.isfinite(float(current)):
                raise RuntimeError_(f"{current_label} must be finite")
            continue
        if isinstance(current, dict):
            for key, item in current.items():
                stack.append((item, f"{current_label}.{key}"))
        elif isinstance(current, (list, tuple)):
            for index, item in enumerate(current):
                stack.append((item, f"{current_label}[{index}]"))


def _strict_int(value: Any, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise RuntimeError_(f"{label} must be an integer")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise RuntimeError_(f"{label} must be an integer")
        number = int(value)
    elif isinstance(value, int):
        number = value
    elif isinstance(value, str):
        try:
            number = int(value.strip())
        except ValueError as exc:
            raise RuntimeError_(f"{label} must be an integer") from exc
    else:
        raise RuntimeError_(f"{label} must be an integer")
    if number < minimum or number > maximum:
        raise RuntimeError_(f"{label} must be between {minimum} and {maximum}")
    return number


def _strict_number(value: Any, label: str) -> float:
    if value is None or isinstance(value, bool):
        raise RuntimeError_(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError_(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise RuntimeError_(f"{label} must be finite")
    return number


def _validate_limits(params: dict[str, Any] | None) -> None:
    if params is None:
        return
    if not isinstance(params, dict):
        raise RuntimeError_("params must be a JSON object")
    if not params:
        return
    if params.get("lags") is not None:
        _strict_int(params["lags"], "params.lags", minimum=0, maximum=MAX_LAGS)
    if params.get("hidden") is not None:
        raw_hidden = params["hidden"]
        if isinstance(raw_hidden, str):
            parts: list[Any] = [part.strip() for part in raw_hidden.split(",") if part.strip()]
        elif isinstance(raw_hidden, (list, tuple)):
            parts = list(raw_hidden)
        else:
            raise RuntimeError_("params.hidden must be a comma-separated list or array")
        if len(parts) > MAX_HIDDEN_LAYERS:
            raise RuntimeError_(f"params.hidden may have at most {MAX_HIDDEN_LAYERS} layers")
        for part in parts:
            _strict_int(part, "params.hidden width", minimum=1, maximum=MAX_HIDDEN_WIDTH)
    if params.get("batch_size") is not None:
        _strict_int(params["batch_size"], "params.batch_size", minimum=1, maximum=MAX_BATCH_SIZE)
    if params.get("fourier") is not None:
        _strict_int(params["fourier"], "params.fourier", minimum=0, maximum=MAX_FOURIER)
    if params.get("seasonality") is not None:
        _strict_int(params["seasonality"], "params.seasonality", minimum=0, maximum=MAX_SEASONALITY)
    if params.get("changepoints") is not None:
        _strict_int(
            params["changepoints"],
            "params.changepoints",
            minimum=0,
            maximum=MAX_CHANGEPOINTS,
        )
    if params.get("epochs") is not None:
        _strict_int(params["epochs"], "params.epochs", minimum=1, maximum=MAX_EPOCHS)
    if params.get("lr") is not None:
        lr = _strict_number(params["lr"], "params.lr")
        if lr <= 0 or lr > 10:
            raise RuntimeError_("params.lr must be a finite number in (0, 10]")
    if params.get("horizon") is not None:
        _strict_int(params["horizon"], "params.horizon", minimum=1, maximum=MAX_HORIZON)
    for key in ("p", "d", "q"):
        if params.get(key) is not None:
            _strict_int(params[key], f"params.{key}", minimum=-1, maximum=10)
    if params.get("seasonal_d") is not None:
        _strict_int(params["seasonal_d"], "params.seasonal_d", minimum=0, maximum=1)
    for key in ("alpha", "beta", "gamma", "theta"):
        if params.get(key) is not None:
            number = _strict_number(params[key], f"params.{key}")
            if number < 0 or number > 1e9:
                raise RuntimeError_(f"params.{key} must be between 0 and 1e9")
    if params.get("holdout") is not None:
        number = _strict_number(params["holdout"], "params.holdout")
        if number < 0 or number > 1e9:
            raise RuntimeError_("params.holdout must be between 0 and 1e9")
    for key, upper in (
        ("windows", 100),
        ("context", 100000),
        ("num_samples", 1000),
        ("input_size", 100000),
    ):
        if params.get(key) is not None:
            _strict_int(params[key], f"params.{key}", minimum=0, maximum=upper)


def _clip_probability_forecast(forecast, market_meta: dict[str, Any] | None, target: str):
    if not market_meta or market_meta.get("market_type") == "perpetual":
        return forecast
    if target != "price" and market_meta.get("series_kind") != "candidate_probability":
        return forecast
    forecast.mean = np.clip(forecast.mean, 0.0, 1.0)
    for attr in ("lower80", "upper80", "lower95", "upper95"):
        array = getattr(forecast, attr, None)
        if array is not None:
            setattr(forecast, attr, np.clip(array, 0.0, 1.0))
    return forecast


def _validate_horizon(value: Any, fallback: Any = None) -> int:
    raw = value if value is not None else fallback
    if raw is None:
        raw = config.DEFAULT_HORIZON
    if isinstance(raw, bool):
        raise RuntimeError_("horizon must be a positive integer")
    if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
        raise RuntimeError_("horizon must be a positive integer")
    try:
        horizon = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError_("horizon must be a positive integer") from exc
    if horizon <= 0:
        raise RuntimeError_("horizon must be positive")
    if horizon > MAX_HORIZON:
        raise RuntimeError_(f"horizon must be at most {MAX_HORIZON}")
    return horizon


class Runtime:
    def __init__(self, store: ModelStore | None = None):
        self.store = store if store is not None else ModelStore()
        self.sessions: dict[str, Session] = {}
        self._session_lock = threading.RLock()
        self._name_locks: dict[str, threading.RLock] = {}
        self._name_locks_guard = threading.Lock()

    def _name_lock(self, name: str) -> threading.RLock:
        with self._name_locks_guard:
            lock = self._name_locks.get(name)
            if lock is None:
                lock = threading.RLock()
                self._name_locks[name] = lock
            return lock

    # ------------------------------------------------------------------
    # Model resolution
    # ------------------------------------------------------------------
    def _lookup(self, ref: str) -> catalog.CatalogModel | None:
        if not isinstance(ref, str):
            return None
        entry = catalog.resolve(ref)
        if entry is None and ":" in ref:
            entry = catalog.resolve(ref.rsplit(":", 1)[0])
        return entry

    def suggestions(self, ref: str) -> list[str]:
        if not isinstance(ref, str):
            return []
        universe = [m.id for m in catalog.CATALOG] + list(catalog.ALIASES)
        return difflib.get_close_matches(ref, universe, n=4, cutoff=0.5)

    def _unknown(self, ref: str) -> UnknownModelError:
        hints = self.suggestions(ref)
        suffix = f" Did you mean: {', '.join(hints)}?" if hints else ""
        return UnknownModelError(f"unknown model {ref!r}.{suffix} Run `tfa catalog` to browse.")

    def resolve(
        self,
        ref: str,
        *,
        auto_pull: bool = True,
        params: dict[str, Any] | None = None,
        force: bool = False,
    ) -> tuple[Json, bool]:
        """Return ``(manifest, pulled)`` for a model reference."""
        _validate_params(params)
        _validate_limits(params)
        canonical = self.store.find(ref)
        if canonical is not None and not force:
            return self.store.read_manifest(canonical), False
        try:
            local = normalize_ref(ref)
        except StoreError:
            local = None
        if local is not None and (self.store.path_for(local) / "manifest.json").is_file():
            self.store.read_manifest(local)
        corrupt = self.store.find_corrupt(ref)
        if corrupt is not None:
            self.store.read_manifest(corrupt)
        entry = self._lookup(ref)
        if entry is None:
            raise self._unknown(ref)
        if not auto_pull:
            raise ModelNotFound(
                f"model {ref!r} is not in the local store; run `tfa pull {entry.id}` first"
            )
        try:
            name = normalize_ref(ref)
        except StoreError:
            name = normalize_ref(entry.id)
        merged = {**entry.params, **(params or {})}
        with self._name_lock(name):
            existing = self.store.find(ref) or self.store.find(name)
            if existing is not None and not force:
                return self.store.read_manifest(existing), False
            try:
                manifest = self.store.create(
                    name,
                    entry.id,
                    merged,
                    force=force,
                    backend=entry.backend,
                    catalog=entry.id,
                    family=entry.family,
                    display=entry.label,
                    source="catalog",
                )
            except ModelExists as exc:
                existing = self.store.find(ref) or self.store.find(name)
                if existing is not None and not force:
                    return self.store.read_manifest(existing), False
                if self.store.exists(name):
                    raise StoreError(f"corrupt manifest for {name}") from exc
                raise
        return manifest, True

    def load_model(
        self,
        ref: str,
        *,
        params: dict[str, Any] | None = None,
        auto_pull: bool = True,
    ):
        manifest, _ = self.resolve(ref, auto_pull=auto_pull, params=params)
        engine, manifest = self.store.load_engine(manifest["name"], params)
        return engine, manifest

    def _fresh_engine(self, manifest: Json, params: dict[str, Any] | None = None):
        merged = {**(manifest.get("params") or {}), **(params or {})}
        engine = build_engine(manifest.get("engine") or "auto", merged)
        return engine

    def _manifest_target_hint(self, model: str) -> str | None:
        canonical = self.store.find(model)
        if canonical is None:
            return None
        try:
            manifest = self.store.read_manifest(canonical)
        except StoreError:
            return None
        data = manifest.get("data") or {}
        target = data.get("target") or manifest.get("target")
        return str(target) if target else None

    def _manifest_defaults(self, model: str) -> dict[str, Any]:
        canonical = self.store.find(model)
        if canonical is None:
            return {}
        try:
            manifest = self.store.read_manifest(canonical)
        except StoreError:
            return {}
        data = manifest.get("data") or {}
        defaults = {
            "target": data.get("target") or manifest.get("target"),
            "fill": data.get("fill") or manifest.get("fill"),
            "freq": data.get("freq") or manifest.get("freq"),
            "time_column": data.get("time_column") or manifest.get("time_column"),
        }
        return {key: value for key, value in defaults.items() if value is not None}

    @staticmethod
    def _input_meta(data: Any, key: str) -> Any:
        if not isinstance(data, dict):
            return None
        value = wrapper_fields(data).get(key)
        if value is not None:
            return value
        if any(name in data for name in ("values", "csv", "records", "data")):
            return data.get(key)
        return None

    def _resolve_load_options(
        self,
        data: Any,
        model: str,
        *,
        fill: str | None,
        freq: str | None,
        time_column: str | None,
    ) -> tuple[str | None, str | None, str | None]:
        defaults = self._manifest_defaults(model)
        if fill is None and self._input_meta(data, "fill") is None:
            fill = defaults.get("fill")
        if (
            time_column is None
            and self._input_meta(data, "time_column") is None
            and not (
                isinstance(data, dict)
                and any(key in data for key in ("timestamps", "time", "index"))
            )
        ):
            time_column = defaults.get("time_column")
        return fill, freq, time_column

    def _manifest_market_options(self, model: str) -> dict[str, Any]:
        canonical = self.store.find(model)
        if canonical is None:
            return {}
        try:
            manifest = self.store.read_manifest(canonical)
        except StoreError:
            return {}
        data = manifest.get("data") or {}
        options = data.get("market_options")
        return dict(options) if isinstance(options, dict) else {}

    def _with_manifest_market_options(self, data: Any, model: str) -> Any:
        persisted = self._manifest_market_options(model)
        if not persisted:
            return data
        if isinstance(data, str) and markets.is_market_url(data):
            return {"source": data, **persisted}
        if is_source_wrapper(data):
            leaf = unwrap_source(data)
            if isinstance(leaf, str) and markets.is_market_url(leaf):
                options = dict(persisted)
                options.update(wrapper_options(data))
                fields = wrapper_fields(data)
                meta = {
                    key: fields[key]
                    for key in ("target", "time_column", "freq", "fill")
                    if key in fields
                }
                return {"source": leaf, **options, **meta}
        return data

    def _load_series(
        self,
        data: Any,
        *,
        target: str | None,
        model: str,
        fill: str | None,
        freq: str | None,
        time_column: str | None,
    ) -> SeriesData:
        if isinstance(data, SeriesData):
            return data
        defaults = self._manifest_defaults(model)
        time_column_hint = (
            time_column is None
            and self._input_meta(data, "time_column") is None
            and not (
                isinstance(data, dict)
                and any(key in data for key in ("timestamps", "time", "index"))
            )
            and defaults.get("time_column") is not None
        )
        fill, freq, time_column = self._resolve_load_options(
            data,
            model,
            fill=fill,
            freq=freq,
            time_column=time_column,
        )

        saved_freq = defaults.get("freq")
        saved_freq_eligible = (
            freq is None and self._input_meta(data, "freq") is None and saved_freq is not None
        )

        def finalize(series: SeriesData) -> SeriesData:
            if saved_freq_eligible and series.freq is None and series.time_col is None:
                series.freq = saved_freq
                series.meta["freq"] = saved_freq
            return series

        def load_with_retry(**kwargs: Any) -> SeriesData:
            try:
                return finalize(
                    load_data(data, fill=fill, freq=freq, time_column=time_column, **kwargs)
                )
            except DataError as exc:
                message = str(exc)
                if (
                    time_column_hint
                    and "time column" in message
                    and any(
                        token in message for token in ("not found", "not parseable", "is empty")
                    )
                ):
                    return finalize(
                        load_data(data, fill=fill, freq=freq, time_column=None, **kwargs)
                    )
                raise

        explicit_market_series = _market_series_requested(data)
        data = self._with_manifest_market_options(data, model)
        payload_target = _payload_target(data)
        if target is not None or payload_target is not None or explicit_market_series:
            effective_target = target if target is not None else payload_target
            return load_with_retry(target=effective_target)
        hint = self._manifest_target_hint(model)
        if hint:
            try:
                return load_with_retry(target=hint)
            except DataError as exc:
                message = str(exc)
                if "target column" not in message or not any(
                    token in message for token in ("not found", "is empty")
                ):
                    raise
        return load_with_retry(target=None)

    # ------------------------------------------------------------------
    # Pull / create / show / list / ps
    # ------------------------------------------------------------------
    def pull(self, ref: str, *, force: bool = False) -> Iterator[Json]:
        entry = self._lookup(ref)
        if entry is None:
            raise self._unknown(ref)
        if self.store.find(ref) and not force:
            yield {"status": "already present", "model": self.store.find(ref), "success": True}
            return
        try:
            name = normalize_ref(ref)
        except StoreError:
            name = normalize_ref(entry.id)
        with self._name_lock(name):
            existing = self.store.find(ref) or self.store.find(name)
            if existing is not None and not force:
                already = existing
            else:
                already = None
                self.store.create(
                    name,
                    entry.id,
                    entry.params,
                    force=force,
                    backend=entry.backend,
                    catalog=entry.id,
                    family=entry.family,
                    display=entry.label,
                    source="catalog",
                )
        if already is not None:
            yield {"status": "already present", "model": already, "success": True}
            return
        yield {"status": "pulling manifest", "model": name, "digest": entry.id}
        if entry.backend == "builtin":
            yield {"status": "success", "model": name, "engine": entry.id, "success": True}
            return
        if entry.backend == "hf":
            if entry.hf_id:
                yield {
                    "status": f"registered {entry.hf_id}",
                    "model": name,
                    "note": "the checkpoint downloads on the first `tfa run`",
                }
            else:
                yield {
                    "status": "catalog entry only",
                    "model": name,
                    "warning": (
                        "no public checkpoint is registered for this model; set one with "
                        "`PARAM hf_id <repo-id>` in a Modelfile or install a matching runtime"
                    ),
                }
            installed = importlib.util.find_spec("transformers") is not None
            if not installed:
                yield {
                    "status": "backend missing",
                    "model": name,
                    "warning": "install the foundation-model stack: uv pip install 'tfa[hf]'",
                }
        else:
            extra = entry.requires or entry.backend
            module = {"neural": "neuralforecast", "stats": "statsforecast", "darts": "darts"}.get(
                extra, extra
            )
            installed = importlib.util.find_spec(module) is not None
            yield {
                "status": f"registered {entry.backend} adapter",
                "model": name,
                "warning": None
                if installed
                else f"install the backend with: uv pip install 'tfa[{extra}]'",
            }
        yield {"status": "success", "model": name, "success": True}

    def create(
        self,
        name: str,
        modelfile_text: str,
        *,
        data: Any = None,
        target: str | None = None,
        horizon: int | None = None,
        params: dict[str, Any] | None = None,
        force: bool = False,
        train: bool = True,
        base_dir: str | None = None,
    ) -> Json:
        recipe = parse_modelfile(modelfile_text, base_dir=base_dir)
        entry = self._lookup(recipe.base)
        if entry is None:
            raise self._unknown(recipe.base)
        merged = {**entry.params, **recipe.params, **(params or {})}
        _validate_params(merged)
        _validate_limits(merged)
        effective_target = target if target is not None else recipe.target
        effective_horizon = horizon if horizon is not None else recipe.horizon
        if effective_horizon is not None:
            effective_horizon = _validate_horizon(effective_horizon)
        effective_data = resolve_source_path(data, base_dir)
        name = normalize_ref(name)
        with self._name_lock(name):
            return self._create_locked(
                name,
                entry,
                merged,
                recipe,
                data=effective_data,
                target=effective_target,
                horizon=effective_horizon,
                force=force,
                train=train,
            )

    def _create_locked(
        self,
        name: str,
        entry: catalog.CatalogModel,
        merged: dict[str, Any],
        recipe: Modelfile,
        *,
        data: Any,
        target: str | None,
        horizon: int | None,
        force: bool,
        train: bool,
    ) -> Json:
        model_path = self.store.path_for(name)
        backup_dir: Path | None = None
        backup_path: Path | None = None
        with self.store.lock():
            model_path = self.store.path_for(name)
            existed = model_path.exists()
            if existed and not force:
                raise ModelExists(f"model {name!r} already exists (use --force to overwrite)")
            created = False
            backup_moved = False
            try:
                if existed:
                    backup_dir = Path(
                        tempfile.mkdtemp(
                            prefix=f".{model_path.name}.backup-",
                            dir=model_path.parent,
                        )
                    )
                    backup_path = backup_dir / "model"
                    os.replace(model_path, backup_path)
                    backup_moved = True
                manifest = self.store.create(
                    name,
                    entry.id,
                    merged,
                    force=False,
                    backend=entry.backend,
                    catalog=entry.id,
                    family=entry.family,
                    display=entry.label,
                    source="modelfile",
                    modelfile=recipe.raw,
                    target=target,
                    horizon=horizon,
                    freq=recipe.freq,
                    fill=recipe.fill,
                )
                created = True
                model_path = self.store.path_for(name)
                (model_path / "Modelfile").write_text(recipe.raw, encoding="utf-8")
            except BaseException:
                if created and self.store.exists(name):
                    target_path = self.store.path_for(name)
                    if target_path.exists():
                        shutil.rmtree(target_path, ignore_errors=True)
                if backup_moved and backup_path is not None and backup_path.exists():
                    if model_path.exists():
                        shutil.rmtree(model_path, ignore_errors=True)
                    os.replace(backup_path, model_path)
                if backup_dir is not None and not (backup_dir / "model").exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
                raise
        succeeded = False
        try:
            source = data if data is not None else recipe.train
            result: Json = {"manifest": manifest}
            if train and source is not None:
                trained = self.train(
                    name,
                    source,
                    target=target,
                    horizon=horizon,
                    params=None,
                    fill=recipe.fill,
                    freq=recipe.freq,
                    save=True,
                    from_scratch=True,
                )
                result.update(trained)
            succeeded = True
            return result
        except BaseException:
            with self.store.lock():
                if self.store.exists(name):
                    target_path = self.store.path_for(name)
                    if target_path.exists():
                        shutil.rmtree(target_path, ignore_errors=True)
                if backup_path is not None and backup_path.exists():
                    if model_path.exists():
                        shutil.rmtree(model_path, ignore_errors=True)
                    os.replace(backup_path, model_path)
            raise
        finally:
            with self.store.lock():
                if backup_dir is not None and (succeeded or not (backup_dir / "model").exists()):
                    shutil.rmtree(backup_dir, ignore_errors=True)

    def show(self, ref: str) -> Json:
        manifest, _ = self.resolve(ref, auto_pull=False)
        manifest = {key: value for key, value in manifest.items() if key not in {"_path", "size"}}
        info: Json = {"manifest": manifest}
        try:
            engine, _ = self.store.load_engine(manifest["name"])
            info["engine"] = engine.describe()
        except Exception as exc:  # noqa: BLE001 - show should remain useful offline
            info["engine"] = {"error": str(exc)}
        modelfile = self.store.path_for(manifest["name"]) / "Modelfile"
        if modelfile.is_file():
            try:
                info["modelfile"] = modelfile.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                info["modelfile_error"] = str(exc)
        return info

    def list(self) -> list[Json]:
        return self.store.list()

    def delete(self, ref: str) -> str:
        resolved = self.store.find(ref)
        if resolved is None:
            resolved = self.store.find_corrupt(ref)
        if resolved is None:
            try:
                canonical = normalize_ref(ref)
            except StoreError as exc:
                raise ModelNotFound(f"model {ref!r} not found") from exc
            if not self.store.path_for(canonical).exists():
                raise ModelNotFound(f"model {ref!r} not found")
            resolved = canonical
        with self._name_lock(resolved):
            self.store.delete(resolved)
        return resolved

    def copy(self, source: str, destination: str) -> str:
        return self.store.copy(source, destination)

    def ps(self) -> list[Json]:
        with self._session_lock:
            sessions = sorted(self.sessions.values(), key=lambda s: s.started_at, reverse=True)
            return [session.as_dict() for session in sessions[:50]]

    def new_session(self, model: str, mode: str, **fields: Any) -> Session:
        session = Session(id=uuid.uuid4().hex[:12], model=model, mode=mode, **fields)
        with self._session_lock:
            self.sessions[session.id] = session
        return session

    def finish_session(self, session: Session, status: str = "done", message: str = "") -> None:
        session.touch(status=status, message=message)
        with self._session_lock:
            if len(self.sessions) > 100:
                finished = [s for s in self.sessions.values() if s.status != "running"]
                for stale in sorted(finished, key=lambda s: s.started_at)[: len(finished) - 50]:
                    self.sessions.pop(stale.id, None)

    @contextmanager
    def session(self, model: str, mode: str, **fields: Any) -> Iterator[Session]:
        session = self.new_session(model, mode, **fields)
        try:
            yield session
        except Exception:
            self.finish_session(session, status="error")
            raise
        else:
            self.finish_session(session, status="done")

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------
    def _targets(
        self, series: SeriesData, target: str | None, manifest: Json | None = None
    ) -> list[str]:
        explicit = bool(target)
        market_meta = (series.meta or {}).get("market", {})
        manifest_data = (manifest or {}).get("data") or {}
        requested = target or manifest_data.get("target") or (manifest or {}).get("target")
        if not explicit and not requested and market_meta.get("multi_series"):
            return list(series.targets)
        if requested in (None, ""):
            return [series.targets[0]]
        if str(requested).lower() == "all":
            return list(series.targets)
        names = _split_targets(str(requested))
        resolved: list[str] = []
        missing: list[str] = []
        for name in names:
            if name in series.frame.columns:
                resolved.append(name)
                continue
            matches = [col for col in series.frame.columns if str(col).lower() == name.lower()]
            if matches:
                resolved.append(matches[0])
            else:
                missing.append(name)
        if missing:
            if explicit:
                raise DataError(
                    f"target(s) {missing} not found; available: {list(series.frame.columns)}"
                )
            # The saved model may remember a target from another dataset. Only
            # fall back when the caller did not ask for a specific column.
            resolved = [name for name in resolved if name in series.frame.columns]
            if not resolved:
                return [series.targets[0]]
        return resolved

    def _history(self, series: SeriesData, target: str, limit: int = 64) -> Json:
        values = series.frame[target].to_numpy(dtype=float)
        index = series.frame.index
        take = min(limit, len(values))
        return {
            "timestamps": [_timestamp(v) for v in index[-take:]],
            "values": [_round(v) for v in values[-take:]],
            "freq": series.freq,
        }

    def forecast(
        self,
        model: str,
        data: Any,
        *,
        target: str | None = None,
        horizon: int | None = None,
        params: dict[str, Any] | None = None,
        fit: bool = True,
        evaluate_: bool = True,
        save: bool = False,
        fill: str | None = None,
        freq: str | None = None,
        time_column: str | None = None,
        include_history: bool = True,
        session: Session | None = None,
    ) -> Json:
        _validate_params(params)
        _validate_limits(params)
        if horizon is not None:
            horizon = _validate_horizon(horizon)
        series = self._load_series(
            data,
            target=target,
            model=model,
            fill=fill,
            freq=freq,
            time_column=time_column,
        )
        if target is None:
            payload_target = _payload_target(data)
            if payload_target:
                target = payload_target
        target = _canonical_targets(series, target)
        manifest, pulled = self.resolve(model, auto_pull=True, params=params)
        ref = manifest["name"]
        targets = self._targets(series, target, manifest)
        if not fit and len(targets) > 1:
            raise ModelError("forecast with fit=False requires a single target")
        horizon = _validate_horizon(horizon, manifest.get("horizon"))

        results: list[Json] = []
        saved = False
        shared: tuple[Any, Json] | None = None
        for column in targets:
            y = series.values(column)
            if not np.all(np.isfinite(y)):
                raise DataError(
                    f"target {column!r} contains missing or non-finite values; "
                    "choose a fill policy other than 'none'"
                )
            if shared is not None:
                engine, man = shared
            else:
                engine, man = self.store.load_engine(ref, params)
                if len(targets) > 1:
                    shared = (engine, man)
            catalog_entry = self._lookup(man.get("catalog") or man.get("engine") or ref)
            is_adapter_here = catalog_entry is not None and catalog_entry.backend != "builtin"
            if is_adapter_here:
                if fit:
                    engine.params["horizon"] = max(horizon, int(engine.params.get("horizon") or 0))
                if series.freq:
                    engine.params["freq"] = series.freq
            season = int(engine.params.get("seasonality") or 0) or infer_seasonality(y)
            eval_metrics: Json = {}
            if evaluate_ and len(y) >= 16:
                test_n = int(min(max(2, horizon), max(2, len(y) // 4)))
                if len(y) - test_n >= 8:
                    try:
                        probe = self._fresh_engine(man, params)
                        if catalog_entry is not None and catalog_entry.backend != "builtin":
                            probe.params["horizon"] = test_n
                        probe.fit(y[:-test_n])
                        pred = probe.predict(test_n).mean
                        eval_metrics = clean_metrics(
                            evaluate(y[:-test_n], y[-test_n:], pred, season)
                        )
                    except Exception:  # noqa: BLE001 - evaluation must not break inference
                        eval_metrics = {}
            if fit:
                engine.fit(y)
            elif not engine.is_fitted:
                raise ModelError(
                    f"{ref} has no stored weights; run `tfa train {ref}` or omit --no-fit"
                )
            forecast = engine.predict(horizon)
            market_meta = series.meta.get("market") if isinstance(series.meta, dict) else None
            forecast = _clip_probability_forecast(forecast, market_meta, column)
            future = series.future_index(horizon)
            records = []
            for i in range(horizon):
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
            result_market = market_meta
            if market_meta and market_meta.get("multi_series"):
                result_market = dict(market_meta)
                candidate = next(
                    (
                        row
                        for row in market_meta.get("candidate_markets", [])
                        if row.get("candidate") == column
                    ),
                    None,
                )
                if candidate:
                    result_market["title"] = candidate.get("candidate")
                    result_market["market_ticker"] = candidate.get("ticker")
                    result_market["active_candidate"] = candidate
            engine_info = engine.describe()
            result: Json = {
                "model": ref,
                "engine": man.get("engine"),
                "backend": man.get("backend", "builtin"),
                "catalog": man.get("catalog"),
                "target": column,
                "horizon": horizon,
                "freq": series.freq,
                "source": series.source,
                "pulled": pulled,
                "forecast": records,
                "values": [record["value"] for record in records],
                "metrics": eval_metrics,
                "data": series.summary(),
                "engine_info": engine_info,
                "warnings": series.warnings,
                "trained_at": man.get("trained_at"),
            }
            if result_market:
                result["market"] = result_market
            if include_history:
                result["history"] = self._history(series, column)
            latest = float(y[-1])
            result["latest"] = _round(latest)
            result["delta"] = _round(records[-1]["value"] - latest) if records else 0.0
            if save and len(targets) == 1:
                metadata: Json = {
                    "params": engine.params,
                    "horizon": horizon,
                    "target": column,
                    "freq": series.freq,
                    "data": {
                        "source": _persisted_source(series.source),
                        "rows": series.n,
                        "span": series.span,
                        "freq": series.freq,
                        "target": column,
                        "time_column": series.time_col,
                        "fill": (series.meta.get("fill") if isinstance(series.meta, dict) else None)
                        or fill
                        or "interpolate",
                        "market_options": _market_persist_options(series),
                    },
                    "metrics": eval_metrics,
                }
                if fit:
                    metadata["trained_at"] = now_iso()
                self.store.save_engine(
                    ref,
                    engine,
                    save_state=not is_adapter_here,
                    metadata=metadata,
                    bump_runs=True,
                )
                saved = True
            results.append(result)
            if session is not None:
                session.touch(
                    updates=session.updates + 1,
                    target=column,
                    horizon=horizon,
                    message=f"forecast {column} +{horizon}",
                )

        if len(results) == 1:
            result = results[0]
        else:
            result = {
                "model": ref,
                "engine": manifest.get("engine"),
                "backend": manifest.get("backend", "builtin"),
                "horizon": horizon,
                "freq": series.freq,
                "source": series.source,
                "results": results,
                "targets": targets,
                "data": series.summary(),
                "warnings": series.warnings,
            }
        result["saved"] = saved
        return result

    # ------------------------------------------------------------------
    # Training / fine-tuning
    # ------------------------------------------------------------------
    def train(
        self,
        model: str,
        data: Any,
        *,
        target: str | None = None,
        horizon: int | None = None,
        params: dict[str, Any] | None = None,
        holdout: float | int | None = None,
        epochs: int | None = None,
        lr: float | None = None,
        fill: str | None = None,
        freq: str | None = None,
        time_column: str | None = None,
        save: bool = True,
        from_scratch: bool = True,
        session: Session | None = None,
    ) -> Json:
        _validate_params(params)
        _validate_limits(params)
        if horizon is not None:
            horizon = _validate_horizon(horizon)
        if epochs is not None:
            epochs = _strict_int(epochs, "epochs", minimum=1, maximum=MAX_EPOCHS)
            params = {**(params or {}), "epochs": epochs}
        if lr is not None:
            lr = _strict_number(lr, "lr")
            params = {**(params or {}), "lr": lr}
        _validate_params(params)
        _validate_limits(params)
        if holdout is not None:
            if isinstance(holdout, bool) or not isinstance(holdout, (int, float)):
                raise RuntimeError_("holdout must be a non-negative number")
            if not math.isfinite(float(holdout)) or float(holdout) < 0:
                raise RuntimeError_("holdout must be a non-negative number")
        series = self._load_series(
            data,
            target=target,
            model=model,
            fill=fill,
            freq=freq,
            time_column=time_column,
        )
        if target is None:
            payload_target = _payload_target(data)
            if payload_target:
                target = payload_target
        target = _canonical_targets(series, target)
        manifest, pulled = self.resolve(model, auto_pull=True, params=params)
        ref = manifest["name"]
        targets = self._targets(series, target, manifest)
        if len(targets) != 1:
            raise DataError(
                "training one model state requires a single target; pass --target <column>"
            )
        column = targets[0]
        y = series.values(column)
        if not np.all(np.isfinite(y)):
            raise DataError(
                f"target {column!r} contains missing or non-finite values; "
                "choose a fill policy other than 'none'"
            )
        horizon = _validate_horizon(horizon, manifest.get("horizon"))

        catalog_entry = self._lookup(manifest.get("catalog") or manifest.get("engine") or ref)
        is_adapter = catalog_entry is not None and catalog_entry.backend != "builtin"
        season_params = {**(manifest.get("params") or {}), **(params or {})}
        season = int(season_params.get("seasonality") or 0) or infer_seasonality(y)

        n = len(y)
        if holdout is None:
            test_n = int(max(2, min(horizon, max(2, n // 3))))
        elif isinstance(holdout, float) and 0 < holdout < 1:
            test_n = int(round(n * holdout))
        else:
            test_n = int(holdout)
        test_n = max(1, min(test_n, max(1, n - 8)))
        metrics: Json = {}
        if n >= 16 and test_n >= 2 and n - test_n >= 8:
            probe = self._fresh_engine(manifest, params)
            if is_adapter:
                probe.params["horizon"] = test_n
                if series.freq:
                    probe.params["freq"] = series.freq
            try:
                probe.fit(y[:-test_n])
                pred = probe.predict(test_n).mean
                metrics = clean_metrics(evaluate(y[:-test_n], y[-test_n:], pred, season))
                metrics["holdout"] = float(test_n)
            except Exception as exc:  # noqa: BLE001 - keep training robust
                metrics = {"error": str(exc)[:300]}

        if from_scratch:
            engine = self._fresh_engine(manifest, params)
        else:
            engine, _ = self.store.load_engine(ref)
            if params:
                engine.params.update(params)
        if is_adapter:
            engine.params["horizon"] = max(horizon, int(engine.params.get("horizon") or 0))
            if series.freq:
                engine.params["freq"] = series.freq
        if from_scratch or not engine.is_fitted:
            if epochs is not None:
                engine.params["epochs"] = int(epochs)
            engine.fit(y)
        else:
            engine.finetune(y, epochs=epochs, lr=lr)
        forecast = engine.predict(horizon)
        future = series.future_index(horizon)
        preview = []
        for i in range(horizon):
            preview.append(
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

        trained_at = now_iso()
        data_summary = {
            "source": _persisted_source(series.source),
            "rows": series.n,
            "span": series.span,
            "freq": series.freq,
            "target": column,
            "time_column": series.time_col,
            "fill": (series.meta.get("fill") if isinstance(series.meta, dict) else None)
            or fill
            or "interpolate",
            "market_options": _market_persist_options(series),
        }
        if save:
            manifest = self.store.save_engine(
                ref,
                engine,
                save_state=not is_adapter,
                metadata={
                    "params": engine.params,
                    "horizon": horizon,
                    "target": column,
                    "freq": series.freq,
                    "data": data_summary,
                    "metrics": metrics,
                    "trained_at": trained_at,
                },
                bump_runs=True,
            )
        if session is not None:
            session.touch(
                updates=session.updates + 1,
                target=column,
                horizon=horizon,
                message=f"trained {column}",
            )
        return {
            "model": ref,
            "engine": manifest.get("engine"),
            "backend": manifest.get("backend", "builtin"),
            "catalog": manifest.get("catalog"),
            "target": column,
            "horizon": horizon,
            "freq": series.freq,
            "source": series.source,
            "pulled": pulled,
            "metrics": metrics,
            "data": series.summary(),
            "train_rows": n,
            "holdout": test_n,
            "forecast": preview,
            "params": engine.params,
            "trained_at": trained_at,
            "manifest": manifest,
            "warnings": series.warnings,
        }

    def inspect_data(self, source: Any, **kwargs: Any) -> Json:
        series = load_data(source, **kwargs)
        head = series.frame.head(5)
        return {
            **series.summary(),
            "columns": list(series.frame.columns),
            "targets": series.targets,
            "head": [
                {
                    "timestamp": _timestamp(idx),
                    **{col: _round(row[col]) for col in series.frame.columns},
                }
                for idx, row in head.iterrows()
            ],
            "missing": int(series.frame.isna().sum().sum()),
        }


__all__ = [
    "DataError",
    "Modelfile",
    "ModelfileError",
    "ModelError",
    "Runtime",
    "RuntimeError_",
    "Session",
    "resolve_engine_name",
]
