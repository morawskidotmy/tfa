"""Exponential smoothing family, Croston and Theta."""

from __future__ import annotations

import numpy as np

from .base import BaseEngine
from .utils import (
    coordinate_minimize,
    damped_trend_forecast,
    golden_minimize,
    linear_trend,
    resolve_seasonality,
    seasonal_means,
)


def _bounded(name: str, params: dict, default: float) -> float:
    value = params.get(name)
    try:
        value = float(value) if value is not None else default
    except (TypeError, ValueError):
        value = default
    return float(np.clip(value, 0.001, 0.999))


def _optimize_partial(
    params: dict,
    names: list[str],
    values: list[float],
    fn,
    bounds: list[tuple[float, float]],
    *,
    passes: int,
) -> list[float]:
    free = [index for index, name in enumerate(names) if params.get(name) is None]
    if not free:
        return values

    def objective(free_values: list[float]) -> float:
        full = list(values)
        for index, value in zip(free, free_values, strict=True):
            full[index] = value
        return float(fn(full))

    optimized = coordinate_minimize(
        objective,
        [values[index] for index in free],
        [bounds[index] for index in free],
        passes=passes,
    )
    result = list(values)
    for index, value in zip(free, optimized, strict=True):
        result[index] = float(value)
    return result


class SESEngine(BaseEngine):
    name = "ses"
    family = "exponential-smoothing"

    @classmethod
    def default_params(cls) -> dict:
        return {"alpha": None}

    def _run(self, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray, float]:
        level = float(y[0])
        fitted = np.empty_like(y)
        fitted[0] = level
        sse = 0.0
        for t in range(1, y.size):
            fitted[t] = level
            err = y[t] - level
            sse += err * err
            level += alpha * err
        return sse, fitted, level

    def _fit(self, y: np.ndarray) -> None:
        if self.params.get("alpha") is not None:
            alpha = _bounded("alpha", self.params, 0.3)
        else:
            alpha = golden_minimize(lambda a: self._run(y, a)[0], 0.001, 0.999, iterations=28)
        self.alpha_ = float(alpha)
        _, self.fitted_, self.level_ = self._run(y, self.alpha_)

    def _predict(self, horizon: int) -> np.ndarray:
        return np.full(horizon, self.level_, dtype=float)

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if values.size <= self.n_obs_:
            return False
        level = self.level_
        for value in values[self.n_obs_ :]:
            level += self.alpha_ * (value - level)
        self.level_ = float(level)
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class HoltEngine(BaseEngine):
    name = "holt"
    family = "exponential-smoothing"

    @classmethod
    def default_params(cls) -> dict:
        return {"alpha": None, "beta": None, "damped": False}

    def _run(
        self, y: np.ndarray, alpha: float, beta: float
    ) -> tuple[float, np.ndarray, float, float]:
        n = y.size
        level = float(y[0])
        trend = float((y[-1] - y[0]) / max(1, n - 1))
        fitted = np.empty_like(y)
        fitted[0] = level
        sse = 0.0
        for t in range(1, n):
            forecast = level + trend
            fitted[t] = forecast
            err = y[t] - forecast
            sse += err * err
            level = level + trend + alpha * err
            trend = trend + alpha * beta * err
        return sse, fitted, level, trend

    def _fit(self, y: np.ndarray) -> None:
        start = [
            _bounded("alpha", self.params, 0.3),
            _bounded("beta", self.params, 0.1),
        ]
        alpha, beta = _optimize_partial(
            self.params,
            ["alpha", "beta"],
            start,
            lambda p: self._run(y, p[0], p[1])[0],
            [(0.001, 0.999), (0.001, 0.999)],
            passes=3,
        )
        self.alpha_, self.beta_ = float(alpha), float(beta)
        _, self.fitted_, self.level_, self.trend_ = self._run(y, self.alpha_, self.beta_)

    def _predict(self, horizon: int) -> np.ndarray:
        if self.params.get("damped"):
            return damped_trend_forecast(self.level_, self.trend_, horizon)
        return self.level_ + self.trend_ * np.arange(1, horizon + 1)

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if values.size <= self.n_obs_:
            return False
        level, trend = self.level_, self.trend_
        for value in values[self.n_obs_ :]:
            forecast = level + trend
            err = value - forecast
            level = level + trend + self.alpha_ * err
            trend = trend + self.alpha_ * self.beta_ * err
        self.level_, self.trend_ = float(level), float(trend)
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class HoltWintersEngine(BaseEngine):
    name = "holt_winters"
    family = "exponential-smoothing"

    @classmethod
    def default_params(cls) -> dict:
        return {
            "alpha": None,
            "beta": None,
            "gamma": None,
            "damped": False,
            "seasonality": 0,
            "seasonal": "add",
        }

    def _init(self, y: np.ndarray, m: int, mode: str) -> tuple[float, float, np.ndarray, str]:
        n = y.size
        level = float(np.mean(y[:m])) if m > 1 else float(y[0])
        if n >= 2 * m and m > 1:
            trend = float((np.mean(y[m : 2 * m]) - level) / m)
        else:
            trend = float((y[-1] - y[0]) / max(1, n - 1))
        if m <= 1:
            return level, trend, np.zeros(0), "add"
        if mode == "mul":
            if np.any(y[:m] <= 0) or level <= 0:
                return level, trend, y[:m] - level, "add"
            return level, trend, y[:m] / level, "mul"
        return level, trend, y[:m] - level, "add"

    def _run(self, y, alpha, beta, gamma, m, mode):
        n = y.size
        level, trend, seasons, mode = self._init(y, m, mode)
        fitted = np.empty_like(y)
        if m > 1:
            fitted[:m] = level + seasons if mode == "add" else level * seasons
        else:
            fitted[:m] = level
        sse = float(np.sum((y[:m] - fitted[:m]) ** 2))
        for t in range(m if m > 1 else 1, n):
            seasonal = seasons[t % m] if m > 1 else 0.0
            if mode == "add":
                forecast = level + trend + seasonal
            else:
                forecast = (level + trend) * seasonal
            fitted[t] = forecast
            err = y[t] - forecast
            sse += err * err
            if mode == "add":
                new_level = level + trend + alpha * err
                new_trend = trend + alpha * beta * err
                if m > 1:
                    seasons[t % m] += gamma * (1 - alpha) * err
            else:
                rel = err / forecast if abs(forecast) > 1e-12 else 0.0
                new_level = (level + trend) * (1 + alpha * rel)
                new_trend = trend + (level + trend) * alpha * beta * rel
                if m > 1:
                    seasons[t % m] *= 1 + gamma * rel
            level, trend = new_level, new_trend
        return sse, fitted, level, trend, seasons, mode

    def _fit(self, y: np.ndarray) -> None:
        m = resolve_seasonality(y, self.params.get("seasonality"))
        if m > 1 and y.size < 2 * m:
            m = 1
        self.seasonality_ = int(m)
        requested = str(self.params.get("seasonal", "add")).lower()
        mode = requested if requested in {"add", "mul"} else "add"
        if mode == "mul" and (np.any(y <= 0) or np.any(y[:m] <= 0)):
            mode = "add"
        self.seasonal_mode_ = mode

        sample = y
        if y.size > 4096:
            sample = y[-4096:]

        if m < 2:
            start = [
                _bounded("alpha", self.params, 0.3),
                _bounded("beta", self.params, 0.1),
            ]
            alpha, beta = _optimize_partial(
                self.params,
                ["alpha", "beta"],
                start,
                lambda p: self._run(sample, p[0], p[1], 0.0, 1, "add")[0],
                [(0.001, 0.999), (0.001, 0.999)],
                passes=2,
            )
            gamma = 0.0
        else:
            start = [
                _bounded("alpha", self.params, 0.3),
                _bounded("beta", self.params, 0.05),
                _bounded("gamma", self.params, 0.1),
            ]
            alpha, beta, gamma = _optimize_partial(
                self.params,
                ["alpha", "beta", "gamma"],
                start,
                lambda p: self._run(sample, p[0], p[1], p[2], m, mode)[0],
                [(0.001, 0.999), (0.001, 0.999), (0.001, 0.999)],
                passes=2,
            )
        self.alpha_, self.beta_, self.gamma_ = float(alpha), float(beta), float(gamma)
        _, self.fitted_, self.level_, self.trend_, self.seasons_, self.seasonal_mode_ = self._run(
            y, self.alpha_, self.beta_, self.gamma_, m, mode
        )

    def _predict(self, horizon: int) -> np.ndarray:
        m = self.seasonality_
        trend = self.trend_
        if self.params.get("damped"):
            base = damped_trend_forecast(self.level_, self.trend_, horizon)
        else:
            base = self.level_ + trend * np.arange(1, horizon + 1)
        if m < 2 or not len(self.seasons_):
            return base
        idx = (self.n_obs_ + np.arange(horizon)) % m
        if self.seasonal_mode_ == "mul":
            return base * self.seasons_[idx]
        return base + self.seasons_[idx]

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if values.size <= self.n_obs_:
            return False
        m = self.seasonality_
        level, trend = self.level_, self.trend_
        seasons = self.seasons_
        for offset, value in enumerate(values[self.n_obs_ :]):
            t = self.n_obs_ + offset
            seasonal = seasons[t % m] if m > 1 else 0.0
            if self.seasonal_mode_ == "mul":
                forecast = (level + trend) * seasonal
                rel = (value - forecast) / forecast if abs(forecast) > 1e-12 else 0.0
                new_level = (level + trend) * (1 + self.alpha_ * rel)
                new_trend = trend + (level + trend) * self.alpha_ * self.beta_ * rel
                if m > 1:
                    seasons[t % m] *= 1 + self.gamma_ * rel
            else:
                forecast = level + trend + seasonal
                err = value - forecast
                new_level = level + trend + self.alpha_ * err
                new_trend = trend + self.alpha_ * self.beta_ * err
                if m > 1:
                    seasons[t % m] += self.gamma_ * (1 - self.alpha_) * err
            level, trend = new_level, new_trend
        self.level_, self.trend_ = float(level), float(trend)
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class CrostonEngine(BaseEngine):
    name = "croston"
    family = "intermittent-demand"

    @classmethod
    def default_params(cls) -> dict:
        return {"alpha": None, "variant": "croston"}

    def _run(self, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray, float, float]:
        n = y.size
        nonzero = np.flatnonzero(y > 0)
        fitted = np.empty_like(y)
        if nonzero.size == 0:
            return 0.0, np.zeros_like(y), 0.0, 1.0
        z = float(np.mean(y[nonzero]))
        intervals = np.diff(nonzero)
        p = float(np.mean(intervals)) if intervals.size else 1.0
        rate = z / max(p, 1e-9)
        fitted[0] = rate
        sse = 0.0
        last = int(nonzero[0])
        for t in range(1, n):
            if y[t] > 0:
                if t != last:
                    gap = t - last
                    z += alpha * (y[t] - z)
                    p += alpha * (gap - p)
                    last = t
                rate = z / max(p, 1e-9)
            fitted[t] = rate
            sse += (y[t] - rate) ** 2
        return sse, fitted, z, p

    def _fit(self, y: np.ndarray) -> None:
        alpha = _bounded("alpha", self.params, 0.1)
        if self.params.get("alpha") is None:
            alpha = golden_minimize(lambda a: self._run(y, a)[0], 0.001, 0.999, iterations=28)
        self.alpha_ = float(alpha)
        _, self.fitted_, self.z_, self.p_ = self._run(y, self.alpha_)
        nonzero = np.flatnonzero(y > 0)
        self.last_idx_ = int(nonzero[-1]) if nonzero.size else None

    def _predict(self, horizon: int) -> np.ndarray:
        rate = self.z_ / max(self.p_, 1e-9)
        if str(self.params.get("variant", "croston")).lower() == "sba":
            rate *= 1 - self.alpha_ / 2
        return np.full(horizon, rate, dtype=float)

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if values.size <= self.n_obs_:
            return False
        z, p = self.z_, self.p_
        for offset, value in enumerate(values[self.n_obs_ :]):
            if value > 0:
                t = self.n_obs_ + offset
                z += self.alpha_ * (value - z)
                if self.last_idx_ is not None:
                    gap = t - self.last_idx_
                    p += self.alpha_ * (gap - p)
                self.last_idx_ = t
        self.z_, self.p_ = float(z), float(p)
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class ThetaEngine(BaseEngine):
    name = "theta"
    family = "theta"

    @classmethod
    def default_params(cls) -> dict:
        return {"seasonality": 0, "theta": 2.0, "alpha": None}

    def _fit(self, y: np.ndarray) -> None:
        m = resolve_seasonality(y, self.params.get("seasonality"))
        if m > 1 and y.size < 2 * m:
            m = 1
        self.seasonality_ = int(m)

        theta = float(self.params.get("theta", 2.0) or 2.0)
        self.theta_ = theta
        # theta = 2 -> half SES, half linear trend; theta -> 1 -> pure SES.
        self.blend_ = float(np.clip(1.0 / max(theta, 1.0), 0.05, 0.95))

        season_add = seasonal_means(y, m) if m > 1 else np.zeros(y.size)
        mode = "add"
        pattern = np.zeros(m)
        adjusted = np.asarray(y, float) - season_add
        if m > 1 and np.all(y > 0):
            denom = y - season_add
            if np.all(denom > 0):
                ratio = y / denom
                candidate = np.array([float(np.mean(ratio[i::m])) for i in range(m)])
                if np.all(np.isfinite(candidate)) and np.all(candidate > 0.05):
                    mode = "mul"
                    pattern = candidate
                    adjusted = y / pattern[np.arange(y.size) % m]
        self.seasonal_mode_ = mode
        self.seasonal_pattern_ = (
            pattern
            if mode == "mul"
            else (
                np.array([float(np.mean(season_add[i::m])) for i in range(m)])
                if m > 1
                else np.zeros(0)
            )
        )
        self.season_ = season_add

        alpha = _bounded("alpha", self.params, 0.3)
        if self.params.get("alpha") is None:
            alpha = golden_minimize(
                lambda a: SESEngine(alpha=a)._run(adjusted, a)[0], 0.001, 0.999, iterations=28
            )
        self.alpha_ = float(alpha)
        _, fitted_adj, level = SESEngine(alpha=alpha)._run(adjusted, alpha)
        self.level_ = float(level)

        intercept, slope = linear_trend(adjusted)
        self.intercept_, self.slope_ = intercept, slope
        fitted_linear = intercept + slope * np.arange(adjusted.size)
        fitted = self.blend_ * fitted_adj + (1 - self.blend_) * fitted_linear
        if m > 1:
            if mode == "mul":
                fitted = fitted * pattern[np.arange(y.size) % m]
            else:
                fitted = fitted + self.season_
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        steps = np.arange(1, horizon + 1)
        ses = np.full(horizon, self.level_)
        linear = self.intercept_ + self.slope_ * (self.n_obs_ + steps - 1)
        mean = self.blend_ * ses + (1 - self.blend_) * linear
        if self.seasonality_ > 1 and self.seasonal_pattern_.size:
            idx = (self.n_obs_ + np.arange(horizon)) % self.seasonality_
            if self.seasonal_mode_ == "mul":
                mean = mean * self.seasonal_pattern_[idx]
            else:
                mean = mean + self.seasonal_pattern_[idx]
        return mean
