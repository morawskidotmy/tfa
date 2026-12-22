"""Engine protocol shared by native and adapter-backed models."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


class ModelError(RuntimeError):
    """Base error for engine problems."""


class NotFitted(ModelError):
    pass


@dataclass
class Forecast:
    mean: np.ndarray
    lower80: np.ndarray | None = None
    upper80: np.ndarray | None = None
    lower95: np.ndarray | None = None
    upper95: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=float).reshape(-1)

    def __len__(self) -> int:
        return int(self.mean.size)


def _as_series(y: Any) -> np.ndarray:
    if hasattr(y, "to_numpy"):
        y = y.to_numpy()
    arr = np.asarray(y, dtype=float).reshape(-1)
    if arr.size and not np.all(np.isfinite(arr)):
        raise ModelError(
            "series contains missing or non-finite values; fill gaps before fitting "
            "(for example fill='interpolate' or fill='ffill')"
        )
    return arr


class BaseEngine(ABC):
    name = "base"
    family = "statistical"
    #: whether ``finetune`` can continue from existing weights
    supports_finetune = True

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = {**self.default_params(), **params}
        self._fitted = False
        self.resid_ = np.zeros(0)
        self.fitted_ = np.zeros(0)
        self.n_obs_ = 0
        self.freq_: str | None = None
        self._nonnegative = False

    # -- parameters --------------------------------------------------------
    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {}

    # -- core API ----------------------------------------------------------
    def fit(self, y, timestamps=None) -> BaseEngine:
        values = _as_series(y)
        if values.size < 3:
            raise ModelError(f"{self.name}: need at least 3 observations, got {values.size}")
        if np.allclose(values, values[0]):
            values = values.copy()  # constant series: models must still return a flat line
        self.n_obs_ = int(values.size)
        self._nonnegative = bool(values.size and np.all(values >= 0))
        if timestamps is not None:
            self.freq_ = self.params.get("freq")
        self._fit(values)
        self._fitted = True
        if self.fitted_.size != values.size:
            self.fitted_ = np.full(values.size, np.nan)
        resid = values - self.fitted_
        self.resid_ = resid[np.isfinite(resid)]
        return self

    @abstractmethod
    def _fit(self, y: np.ndarray) -> None:
        """Fit the model; must set ``fitted_``."""

    @abstractmethod
    def _predict(self, horizon: int) -> np.ndarray:
        """Return the point forecast for the next ``horizon`` steps."""

    def predict(self, horizon: int) -> Forecast:
        if not self._fitted:
            raise NotFitted(f"{self.name}: model is not fitted")
        horizon = max(1, int(horizon))
        mean = np.asarray(self._predict(horizon), dtype=float).reshape(-1)
        if mean.size < horizon:
            mean = np.pad(mean, (0, horizon - mean.size), mode="edge")
        mean = mean[:horizon]
        if not np.all(np.isfinite(mean)):
            raise ModelError(f"{self.name}: produced a non-finite forecast")
        if self._nonnegative:
            # Counts, volumes and probabilities must not go below zero; several
            # smoothing fits otherwise extrapolate a negative trend off a spike.
            mean = np.maximum(mean, 0.0)
        sigma = self._sigma(horizon)
        lower80 = mean - 1.2816 * sigma
        lower95 = mean - 1.96 * sigma
        if self._nonnegative:
            lower80 = np.maximum(lower80, 0.0)
            lower95 = np.maximum(lower95, 0.0)
        return Forecast(
            mean=mean,
            lower80=lower80,
            upper80=mean + 1.2816 * sigma,
            lower95=lower95,
            upper95=mean + 1.96 * sigma,
        )

    def forecast(self, y, horizon: int) -> Forecast:
        return self.fit(y).predict(horizon)

    # -- intervals ---------------------------------------------------------
    def _sigma(self, horizon: int) -> np.ndarray:
        resid = np.asarray(self.resid_, float)
        if resid.size >= 3:
            sd = float(np.std(resid, ddof=1))
        elif self.fitted_.size:
            sd = float(np.std(self.fitted_)) * 0.05
        else:
            sd = 0.0
        if not np.isfinite(sd):
            sd = 0.0
        m = int(self.params.get("seasonality") or 0)
        steps = np.arange(1, horizon + 1, dtype=float)
        if m > 1:
            scale = np.sqrt(np.ceil(steps / m)) * np.sqrt(np.maximum(1.0, m / 4.0))
        else:
            scale = np.sqrt(steps)
        return sd * scale

    # -- fine-tuning -------------------------------------------------------
    def finetune(self, y, epochs: int | None = None, lr: float | None = None, **kwargs) -> dict:
        """Default fine-tune = refit on the new data."""
        self.fit(y, **kwargs)
        return {
            "engine": self.name,
            "epochs": 0,
            "loss": float(np.mean(np.square(self.resid_))) if self.resid_.size else 0.0,
        }

    def absorb(self, y) -> bool:
        """Incorporate new observations without re-estimating hyper-parameters.

        Returns ``True`` when the point forecast state was updated in place.
        The live loop uses this to predict immediately after a source update and
        leaves the heavier re-fit / fine-tune to a background thread.
        """
        return False

    def _refresh_nonnegative(self, values: Any) -> None:
        arr = np.asarray(values, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        self._nonnegative = bool(arr.size and np.all(arr >= 0))

    # -- persistence -------------------------------------------------------
    def to_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key == "params":
                continue
            if key == "_fitted":
                state["fitted"] = bool(value)
            elif isinstance(value, np.ndarray):
                state[key] = value.copy()
            elif isinstance(value, (str, int, float, bool, type(None))):
                state[key] = value
            elif isinstance(value, (list, tuple)):
                state[key] = [
                    item.copy() if isinstance(item, np.ndarray) else item for item in value
                ]
            else:
                state[key] = str(value)
        return state

    def _validate_state_key(self, key: Any) -> str:
        if (
            not isinstance(key, str)
            or not key.isidentifier()
            or key == "params"
            or key.startswith("__")
            or hasattr(type(self), key)
        ):
            raise ValueError(f"invalid engine state key {key!r}")
        return key

    def load_state(self, state: dict[str, Any]) -> BaseEngine:
        for key, value in state.items():
            self._validate_state_key(key)
            if key == "fitted":
                self._fitted = bool(value)
            elif isinstance(value, np.ndarray):
                setattr(self, key, value.copy())
            else:
                setattr(self, key, value)
        for key in ("resid_", "fitted_"):
            if key in state:
                setattr(self, key, np.asarray(state[key], dtype=float).copy())
        return self

    def clone(self) -> BaseEngine:
        engine = type(self)(**copy.deepcopy(self.params))
        engine.load_state(self.to_state())
        return engine

    @property
    def is_fitted(self) -> bool:
        return bool(self._fitted)

    # -- introspection -----------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "params": self.params,
            "fitted": self._fitted,
            "n_obs": self.n_obs_,
        }

    def summary_lines(self) -> list[str]:
        return [f"engine: {self.name}", f"observations: {self.n_obs_}"]
