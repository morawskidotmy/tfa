"""Naive-family baselines."""

from __future__ import annotations

import numpy as np

from .base import BaseEngine
from .utils import resolve_seasonality


class NaiveEngine(BaseEngine):
    name = "naive"
    family = "baseline"

    def _fit(self, y: np.ndarray) -> None:
        self.last_ = float(y[-1])
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        fitted[1:] = y[:-1]
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self.last_, dtype=float)

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if not values.size:
            return False
        self.last_ = float(values[-1])
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class MeanEngine(BaseEngine):
    name = "mean"
    family = "baseline"

    def _fit(self, y: np.ndarray) -> None:
        self.level_ = float(np.mean(y))
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        if y.size > 1:
            fitted[1:] = np.cumsum(y[:-1]) / np.arange(1, y.size)
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self.level_, dtype=float)

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if not values.size:
            return False
        self.level_ = float(np.mean(values))
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class DriftEngine(BaseEngine):
    name = "drift"
    family = "baseline"

    def _fit(self, y: np.ndarray) -> None:
        self.last_ = float(y[-1])
        self.slope_ = float((y[-1] - y[0]) / max(1, y.size - 1))
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        fitted[1:] = y[:-1] + self.slope_
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        return self.last_ + self.slope_ * np.arange(1, horizon + 1)

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if values.size < 2:
            return False
        self.last_ = float(values[-1])
        self.slope_ = float((values[-1] - values[0]) / max(1, values.size - 1))
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class SeasonalNaiveEngine(BaseEngine):
    name = "seasonal_naive"
    family = "baseline"

    def _fit(self, y: np.ndarray) -> None:
        self.seasonality_ = resolve_seasonality(y, self.params.get("seasonality"))
        m = self.seasonality_
        if m < 2 or y.size < m + 1:
            self.seasonality_ = 1
            self.last_ = float(y[-1])
            fitted = np.empty_like(y)
            fitted[0] = y[0]
            fitted[1:] = y[:-1]
            self.fitted_ = fitted
            return
        self.last_ = float(y[-1])
        self.last_season_ = y[-m:].copy()
        fitted = np.empty_like(y)
        fitted[:m] = np.mean(y[:m])
        fitted[m:] = y[:-m]
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        m = self.seasonality_
        if m < 2:
            return np.full(horizon, self.last_, dtype=float)
        return np.resize(np.asarray(self.last_season_, float), horizon)

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if not values.size:
            return False
        self.last_ = float(values[-1])
        if self.seasonality_ > 1 and values.size >= self.seasonality_:
            self.last_season_ = values[-self.seasonality_ :].copy()
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True
