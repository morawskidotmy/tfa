"""Linear autoregression and Prophet-style trend + Fourier regression."""

from __future__ import annotations

import numpy as np

from .base import BaseEngine
from .utils import infer_seasonality, resolve_seasonality


def auto_lags(y: np.ndarray) -> int:
    n = len(y)
    if n < 8:
        return max(1, n - 2)
    m = infer_seasonality(y)
    if m > 1:
        return int(min(max(2, 2 * m), 36, max(1, n // 3)))
    return int(min(12, max(2, n // 8)))


def _ar_radius(coef: np.ndarray) -> float:
    """Spectral radius of the companion matrix; >1 means explosive recursion."""
    p = int(coef.size)
    if p == 0:
        return 0.0
    companion = np.zeros((p, p))
    companion[0, :] = coef
    if p > 1:
        companion[1:, :-1] = np.eye(p - 1)
    try:
        return float(np.max(np.abs(np.linalg.eigvals(companion))))
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return float("inf")


class AREngine(BaseEngine):
    name = "ar"
    family = "regression"

    @classmethod
    def default_params(cls) -> dict:
        return {"lags": 0, "alpha": 0.0}

    def _resolve_lags(self, y: np.ndarray) -> int:
        lags = int(self.params.get("lags") or 0)
        if lags <= 0:
            lags = auto_lags(y)
        return max(1, min(lags, max(1, y.size - 3)))

    def _design(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.lags_
        rows = np.column_stack([y[p - i - 1 : y.size - i - 1] for i in range(p)])
        return rows, y[p:]

    @staticmethod
    def _solve(Xs: np.ndarray, ys: np.ndarray, alpha: float) -> np.ndarray:
        if alpha > 0:
            gram = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
            try:
                return np.linalg.solve(gram, Xs.T @ ys)
            except np.linalg.LinAlgError:  # pragma: no cover - defensive
                return np.asarray(np.linalg.lstsq(Xs, ys, rcond=None)[0], float)
        return np.asarray(np.linalg.lstsq(Xs, ys, rcond=None)[0], float)

    def _fit(self, y: np.ndarray) -> None:
        self.lags_ = self._resolve_lags(y)
        X, target = self._design(y)
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = X.std(axis=0)
        self.x_std_[self.x_std_ < 1e-12] = 1.0
        Xs = (X - self.x_mean_) / self.x_std_
        self.y_mean_ = float(target.mean())
        self.y_std_ = float(target.std()) or 1.0
        ys = (target - self.y_mean_) / self.y_std_
        alpha = float(self.params.get("alpha") or 0.0)
        coef = self._solve(Xs, ys, alpha)
        # Recursive multi-step AR forecasts explode when the fitted polynomial
        # sits outside the unit circle. Shrink the coefficients (ridge) until
        # the recursion is stable instead of emitting 1e9 forecasts.
        for _ in range(10):
            if _ar_radius(coef) <= 0.995:
                break
            alpha = max(1e-4, alpha * 4 if alpha > 0 else 1e-2)
            coef = self._solve(Xs, ys, alpha)
        self.alpha_ = float(alpha)
        self.coef_ = np.asarray(coef, float)
        fitted = np.empty_like(y)
        fitted[: self.lags_] = y[: self.lags_]
        fitted[self.lags_ :] = self.y_mean_ + self.y_std_ * (Xs @ self.coef_)
        self.fitted_ = fitted
        self.history_ = y[-self.lags_ :].copy()

    def _predict(self, horizon: int) -> np.ndarray:
        history = list(self.history_)
        p = self.lags_
        out = np.empty(horizon)
        for h in range(horizon):
            window = np.asarray(history[-p:][::-1], float)
            z = (window - self.x_mean_) / self.x_std_
            value = self.y_mean_ + self.y_std_ * float(np.dot(self.coef_, z))
            out[h] = value
            history.append(value)
        return out

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if values.size < self.lags_:
            return False
        self.history_ = values[-self.lags_ :].copy()
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True


class RidgeEngine(AREngine):
    name = "ridge"
    family = "regression"

    @classmethod
    def default_params(cls) -> dict:
        return {"lags": 0, "alpha": 1.0}


def _fourier(pos: np.ndarray, period: float, order: int) -> np.ndarray:
    cols = []
    for k in range(1, order + 1):
        angle = 2 * np.pi * k * pos / period
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))
    return np.column_stack(cols) if cols else np.zeros((pos.size, 0))


class ProphetEngine(BaseEngine):
    name = "prophet"
    family = "regression"

    @classmethod
    def default_params(cls) -> dict:
        return {
            "seasonality": 0,
            "fourier": 3,
            "changepoints": 0,
            "alpha": 1.0,
        }

    def _features(self, positions: np.ndarray, reference: float | None = None) -> np.ndarray:
        ref = reference if reference is not None else self.reference_
        t = positions / ref
        cols = [t]
        for cp in self.changepoints_:
            cols.append(np.maximum(0.0, t - cp))
        if self.seasonality_ > 1 and self.fourier_ > 0:
            fourier_pos = positions.astype(float)
            cols.append(_fourier(fourier_pos, float(self.seasonality_), self.fourier_))
        return np.column_stack(cols)

    def _fit(self, y: np.ndarray) -> None:
        n = y.size
        m = resolve_seasonality(y, self.params.get("seasonality"))
        if m >= max(4, n // 2):
            m = 1
        self.seasonality_ = int(m)
        self.fourier_ = int(self.params.get("fourier") or 0)
        if m > 1:
            self.fourier_ = max(1, min(self.fourier_, m // 2))
        else:
            self.fourier_ = 0
        self.reference_ = float(max(1, n - 1))
        k = int(self.params.get("changepoints") or 0)
        self.changepoints_ = np.linspace(0.0, 1.0, k + 2)[1:-1].tolist() if k > 0 else []

        positions = np.arange(n, dtype=float)
        X = self._features(positions)
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = X.std(axis=0)
        self.x_std_[self.x_std_ < 1e-12] = 1.0
        Xs = (X - self.x_mean_) / self.x_std_
        self.y_mean_ = float(y.mean())
        ys = y - self.y_mean_
        alpha = float(self.params.get("alpha") or 1.0)
        gram = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
        self.coef_ = np.linalg.solve(gram, Xs.T @ ys)
        self.fitted_ = self.y_mean_ + Xs @ self.coef_

    def _predict(self, horizon: int) -> np.ndarray:
        positions = self.n_obs_ + np.arange(horizon, dtype=float)
        X = self._features(positions)
        Xs = (X - self.x_mean_) / self.x_std_
        return self.y_mean_ + Xs @ self.coef_
