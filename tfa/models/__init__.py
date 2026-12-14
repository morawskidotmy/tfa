"""Native engines and adapters to optional forecasting libraries."""

from __future__ import annotations

import re
from typing import Any

from .. import catalog
from .arima import ARIMAEngine, SARIMAEngine
from .baselines import DriftEngine, MeanEngine, NaiveEngine, SeasonalNaiveEngine
from .ensemble import AutoEngine, EnsembleEngine
from .mlp import MLPEngine
from .regression import AREngine, ProphetEngine, RidgeEngine
from .smoothing import CrostonEngine, HoltEngine, HoltWintersEngine, SESEngine, ThetaEngine

BUILTIN_ENGINES = {
    engine.name: engine
    for engine in (
        NaiveEngine,
        MeanEngine,
        DriftEngine,
        SeasonalNaiveEngine,
        SESEngine,
        HoltEngine,
        HoltWintersEngine,
        ThetaEngine,
        CrostonEngine,
        ARIMAEngine,
        SARIMAEngine,
        ProphetEngine,
        AREngine,
        RidgeEngine,
        MLPEngine,
        EnsembleEngine,
        AutoEngine,
    )
}


class UnknownModelError(KeyError):
    pass


def _slug(name: str) -> str:
    name = name.strip().lower().replace(" ", "_")
    return re.sub(r"[^a-z0-9.+_-]+", "_", name)


def resolve_engine_name(name: str) -> str:
    key = _slug(name)
    if key in BUILTIN_ENGINES:
        return key
    entry = catalog.resolve(name)
    if entry is not None:
        return entry.id
    raise UnknownModelError(f"unknown model {name!r} — try `tfa catalog` to list models")


def build_engine(name: str, params: dict[str, Any] | None = None):
    """Instantiate a native engine or an optional adapter for a catalog model."""
    params = dict(params or {})
    key = _slug(name)
    if key in BUILTIN_ENGINES:
        return BUILTIN_ENGINES[key](**params)
    entry = catalog.resolve(name)
    if entry is None:
        raise UnknownModelError(
            f"unknown model {name!r}; run `tfa catalog --search {name}` to find candidates"
        )
    if entry.backend == "builtin":
        if entry.id not in BUILTIN_ENGINES:
            raise UnknownModelError(f"catalog entry {entry.id!r} has no native implementation")
        return BUILTIN_ENGINES[entry.id](**params)
    from .adapters import build_adapter

    return build_adapter(entry, params)


def native_names() -> list[str]:
    return sorted(BUILTIN_ENGINES)


__all__ = [
    "ARIMAEngine",
    "AREngine",
    "AutoEngine",
    "BUILTIN_ENGINES",
    "CrostonEngine",
    "DriftEngine",
    "EnsembleEngine",
    "HoltEngine",
    "HoltWintersEngine",
    "MLPEngine",
    "MeanEngine",
    "NaiveEngine",
    "ProphetEngine",
    "RidgeEngine",
    "SARIMAEngine",
    "SESEngine",
    "SeasonalNaiveEngine",
    "ThetaEngine",
    "UnknownModelError",
    "build_engine",
    "native_names",
    "resolve_engine_name",
]
