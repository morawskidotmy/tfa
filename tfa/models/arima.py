"""ARIMA / SARIMA with Hannan–Rissanen style CSS estimation."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from .base import BaseEngine, ModelError
from .utils import infer_seasonality

_PENALTY = 1e7


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0


def _auto_d(y: np.ndarray) -> int:
    n = y.size
    if n < 16:
        return 0
    acf1 = _corr(y[1:] - y.mean(), y[:-1] - y.mean())
    if acf1 > 0.9:
        return 1
    return 0


def _diff(y: np.ndarray, d: int) -> np.ndarray:
    for _ in range(d):
        y = np.diff(y)
    return np.asarray(y, float)


def _integrate_forecasts(diff_values: np.ndarray, tail: np.ndarray, d: int) -> np.ndarray:
    """Invert ``d``-th order differencing using the last ``d`` observations."""
    diff_values = np.asarray(diff_values, float).reshape(-1)
    if d <= 0:
        return diff_values
    hist = list(np.asarray(tail, float).reshape(-1))
    out = np.empty(diff_values.size)
    coeffs = [((-1) ** (j + 1)) * math.comb(d, j) for j in range(1, d + 1)]
    for i, value in enumerate(diff_values):
        nxt = value + sum(c * hist[-j] for j, c in enumerate(coeffs, start=1))
        out[i] = nxt
        hist.append(nxt)
    return out


def _integrate_in_sample(w: np.ndarray, fitted_diff: np.ndarray, d: int) -> np.ndarray:
    if d <= 0:
        return np.asarray(fitted_diff, float)
    hist = list(np.asarray(w[:d], float))
    out = np.empty(len(fitted_diff) + d)
    out[:d] = w[:d]
    coeffs = [((-1) ** (j + 1)) * math.comb(d, j) for j in range(1, d + 1)]
    for i, value in enumerate(fitted_diff):
        nxt = value + sum(c * hist[-j] for j, c in enumerate(coeffs, start=1))
        out[d + i] = nxt
        hist.append(nxt)
    return out


def _css(z: np.ndarray, c: float, phi: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, float]:
    n = z.size
    p = phi.size
    q = theta.size
    eps = np.zeros(n)
    sse = 0.0
    start = p
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for t in range(start, n):
            ar = float(np.dot(phi, z[t - p : t][::-1])) if p else 0.0
            ma = 0.0
            if q:
                lagged = eps[max(0, t - q) : t][::-1]
                if lagged.size < q:
                    lagged = np.r_[lagged, np.zeros(q - lagged.size)]
                ma = float(np.dot(theta, lagged))
            pred = c + ar + ma
            err = z[t] - pred
            eps[t] = err
            sse += err * err
            if not math.isfinite(sse):
                # Numerical escape hatch: tell the optimiser this region is bad
                # instead of letting inf/nan leak into SciPy and the console.
                return np.zeros(n), _PENALTY
    return eps, sse


def _stationarity_penalty(phi: np.ndarray, theta: np.ndarray) -> float:
    penalty = 0.0
    if phi.size:
        roots = np.roots(np.r_[-np.asarray(phi)[::-1], 1.0])
        penalty += float(np.sum(np.maximum(0.0, 1.01 - np.abs(roots)) ** 2))
    if theta.size:
        roots = np.roots(np.r_[np.asarray(theta)[::-1], 1.0])
        penalty += float(np.sum(np.maximum(0.0, 1.01 - np.abs(roots)) ** 2))
    return _PENALTY * penalty


def _initial_phi(z: np.ndarray, p: int) -> np.ndarray:
    if p <= 0:
        return np.zeros(0)
    n = z.size
    if n <= p + 2:
        return np.zeros(p)
    rows = np.column_stack([z[p - i - 1 : n - i - 1] for i in range(p)])
    target = z[p:]
    try:
        phi, *_ = np.linalg.lstsq(rows, target, rcond=None)
        return np.clip(np.asarray(phi, float), -1.4, 1.4)
    except np.linalg.LinAlgError:
        return np.zeros(p)


def _estimate_arma(z: np.ndarray, p: int, q: int, maxiter: int = 250) -> dict:
    """Estimate ARMA(p,q) by conditional sum of squares."""
    n = z.size
    p = max(0, int(p))
    q = max(0, int(q))
    if p + 2 > n:
        p = max(0, n - 2)
    if p + q + 2 > n:
        q = max(0, n - p - 2)
    c0 = 0.0
    phi0 = _initial_phi(z, p)
    theta0 = np.zeros(q)
    if q and n > q + 4:
        eps, _ = _css(z, c0, phi0, np.zeros(q))
        rows = np.column_stack([eps[q - j - 1 : n - j - 1] for j in range(q)])
        try:
            theta, *_ = np.linalg.lstsq(rows, eps[q:], rcond=None)
            theta0 = np.clip(np.asarray(theta, float), -1.0, 1.0)
        except np.linalg.LinAlgError:
            theta0 = np.zeros(q)

    def objective(params: np.ndarray) -> float:
        c = float(params[0])
        phi = params[1 : 1 + p]
        theta = params[1 + p :]
        _, sse = _css(z, c, phi, theta)
        value = sse / max(1, n - p) + _stationarity_penalty(phi, theta)
        return value if math.isfinite(value) else _PENALTY

    x0 = np.r_[c0, phi0, theta0]
    bounds = [(-5.0, 5.0)] + [(-1.45, 1.45)] * (p + q)
    try:
        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-12, "maxls": 40},
        )
        params = result.x if result.x.size == x0.size else x0
    except (ValueError, np.linalg.LinAlgError):
        params = x0
    c = float(params[0])
    phi = params[1 : 1 + p]
    theta = params[1 + p :]
    eps, sse = _css(z, c, phi, theta)
    dof = max(1, n - p - q - 1)
    sigma = math.sqrt(max(sse, 0.0) / dof)
    return {
        "c": c,
        "p": p,
        "q": q,
        "phi": np.asarray(phi, float),
        "theta": np.asarray(theta, float),
        "eps": eps,
        "sse": sse,
        "sigma": sigma,
        "aic": (n - p) * math.log(max(sse / max(1, n - p), 1e-12)) + 2 * (p + q + 2),
    }


class ARIMAEngine(BaseEngine):
    name = "arima"
    family = "arima"

    @classmethod
    def default_params(cls) -> dict:
        return {"p": -1, "d": -1, "q": -1}

    # -- estimation --------------------------------------------------------
    def _orders(self, y: np.ndarray) -> tuple[int, int, int]:
        def order(name: str) -> int:
            value = self.params.get(name, -1)
            if value is None:
                return -1
            try:
                return int(value)
            except (TypeError, ValueError):
                return -1

        p = order("p")
        d = order("d")
        q = order("q")
        n = y.size
        auto = p < 0 or d < 0 or q < 0
        if d < 0:
            d = _auto_d(y)
        d = max(0, min(d, 2, max(0, n - 4)))
        if p < 0 or q < 0:
            best = self._auto_order(y, d)
            p = best[0] if p < 0 else p
            q = best[1] if q < 0 else q
            _ = auto
        p = max(0, min(p, 5))
        q = max(0, min(q, 5))
        if p >= n - 2:
            p = max(0, n - 3)
        if q >= n - 2:
            q = max(0, n - 3)
        return p, d, q

    def _auto_order(self, y: np.ndarray, d: int) -> tuple[int, int]:
        w = _diff(y, d)
        if w.size < 8:
            return 0, 0
        sample = w[-1000:]
        mu = float(np.mean(sample))
        sd = float(np.std(sample)) or 1.0
        z = (sample - mu) / sd
        max_p = 2 if z.size >= 60 else 1
        max_q = 1 if z.size < 200 else 2
        best_aic = math.inf
        best = (0, 0)
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                if p + q > 3 or p + q + 2 >= z.size:
                    continue
                fit = _estimate_arma(z, p, q, maxiter=100)
                if fit["aic"] < best_aic:
                    best_aic = fit["aic"]
                    best = (p, q)
        return best

    def _fit_arma(self, w: np.ndarray, p: int, d: int, q: int) -> None:
        diffed = _diff(w, d)
        mu = float(np.mean(diffed))
        sd = float(np.std(diffed, ddof=1)) if diffed.size > 1 else 1.0
        if not np.isfinite(sd) or sd < 1e-12:
            sd = 1.0
        z = (diffed - mu) / sd
        fit_sample = z[-20000:]
        fit = _estimate_arma(fit_sample, p, q)
        p = int(fit.get("p", p))
        q = int(fit.get("q", q))
        self.p_, self.d_, self.q_ = p, int(d), q
        self.mu_, self.sd_ = mu, sd
        self.c_ = float(fit["c"])
        self.phi_ = np.asarray(fit["phi"], float)
        self.theta_ = np.asarray(fit["theta"], float)
        self.sigma_ = float(fit["sigma"]) * sd
        self.eps_ = np.asarray(fit["eps"], float)
        self.z_ = z
        self.w_tail_ = np.asarray(w[-d:], float) if d else np.zeros(0)
        self.z_tail_ = z[-p:] if p else np.zeros(0)
        self.eps_tail_ = self.eps_[-q:] if q else np.zeros(0)

    def _in_sample_w(self, w: np.ndarray) -> np.ndarray:
        diffed = _diff(w, self.d_)
        z = (diffed - self.mu_) / self.sd_
        eps, _ = _css(z, self.c_, self.phi_, self.theta_)
        fitted_diff = (z - eps) * self.sd_ + self.mu_
        return _integrate_in_sample(w, fitted_diff, self.d_)

    # -- forecasting -------------------------------------------------------
    def _forecast_arma(self, horizon: int) -> np.ndarray:
        p, q = self.p_, self.q_
        z_hist = list(self.z_tail_)
        eps_hist = list(self.eps_tail_)
        preds = np.empty(horizon)
        for h in range(horizon):
            ar = float(np.dot(self.phi_, z_hist[-p:][::-1])) if p else 0.0
            ma = float(np.dot(self.theta_, eps_hist[-q:][::-1])) if q else 0.0
            pred = self.c_ + ar + ma
            preds[h] = pred * self.sd_ + self.mu_
            z_hist.append(pred)
            eps_hist.append(0.0)
        return _integrate_forecasts(preds, self.w_tail_, self.d_)

    def _sigma(self, horizon: int) -> np.ndarray:
        p, q, d = self.p_, self.q_, self.d_
        psi = np.zeros(horizon)
        psi[0] = 1.0
        for j in range(1, horizon):
            value = sum(self.phi_[i - 1] * psi[j - i] for i in range(1, min(p, j) + 1))
            if j <= q:
                value += self.theta_[j - 1]
            psi[j] = value
        integrated = psi
        for _ in range(d):
            integrated = np.cumsum(integrated)
        sigma = np.sqrt(np.cumsum(integrated**2)) * self.sigma_
        if not np.all(np.isfinite(sigma)):
            return super()._sigma(horizon)
        return sigma

    # -- fit hooks ---------------------------------------------------------
    def _fit(self, y: np.ndarray) -> None:
        p, d, q = self._orders(y)
        self._fit_arma(y, p, d, q)
        self.fitted_ = self._in_sample_w(y)

    def _predict(self, horizon: int) -> np.ndarray:
        return self._forecast_arma(horizon)


class SARIMAEngine(ARIMAEngine):
    name = "sarima"
    family = "arima"

    @classmethod
    def default_params(cls) -> dict:
        return {"p": -1, "d": -1, "q": -1, "seasonality": 0, "seasonal_d": 1}

    def _fit(self, y: np.ndarray) -> None:
        m = int(self.params.get("seasonality") or 0)
        if m <= 0:
            m = infer_seasonality(y)
        if m > 1 and y.size < 2 * m:
            m = 1
        self.seasonality_ = int(m)
        raw_seasonal_d = self.params.get("seasonal_d", 1)
        D = 1 if raw_seasonal_d is None else int(raw_seasonal_d)
        if m > 1 and not D:
            raise ModelError("sarima: seasonal_d must be at least 1 when seasonality > 1")
        if m > 1 and D:
            if y.size <= m + 3:
                m = 1
            else:
                w = y[m:] - y[:-m]
                self.seasonal_tail_ = np.asarray(y[-m:], float)
                self.seasonal_sd_ = float(np.std(w, ddof=1)) if w.size > 1 else 0.0
                p, d, q = self._orders(w)
                self._fit_arma(w, p, d, q)
                fitted_w = self._in_sample_w(w)
                self.fitted_ = np.concatenate([y[:m], y[:-m] + fitted_w])
                return
        self.seasonality_ = 1
        self.seasonal_tail_ = np.zeros(0)
        self.seasonal_sd_ = 0.0
        p, d, q = self._orders(y)
        self._fit_arma(y, p, d, q)
        self.fitted_ = self._in_sample_w(y)

    def _predict(self, horizon: int) -> np.ndarray:
        out = self._forecast_arma(horizon)
        if self.seasonality_ > 1 and self.seasonal_tail_.size:
            m = int(self.seasonality_)
            tail = self.seasonal_tail_
            first = min(m, horizon)
            out[:first] += tail[:first]
            for h in range(m, horizon):
                out[h] += out[h - m]
        return out

    def _sigma(self, horizon: int) -> np.ndarray:
        base = super()._sigma(horizon)
        if self.seasonality_ > 1 and self.seasonal_tail_.size and self.seasonal_sd_ > 0:
            steps = np.arange(1, horizon + 1)
            seasonal = self.seasonal_sd_ * np.sqrt(
                np.maximum(0.0, np.ceil(steps / self.seasonality_) - 1)
            )
            return np.sqrt(base**2 + seasonal**2)
        return base
