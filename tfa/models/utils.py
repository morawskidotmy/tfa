"""Small numerical helpers shared by the native engines."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def infer_seasonality(y: np.ndarray, max_period: int | None = None) -> int:
    """Infer a dominant period from the autocorrelation of the detrended series.

    A raw ACF peak alone is not enough: a smooth trending series peaks at lag 2
    even when the real cycle is 24.  Each lag is therefore scored together with
    its harmonics (``lag``, ``2*lag``, ``3*lag``) so only persistent cycles win.
    Returns ``1`` when no credible period exists.
    """
    y = np.asarray(y, float).reshape(-1)
    n = y.size
    if n < 8:
        return 1
    limit = max_period or min(168, n // 2)
    limit = max(2, min(limit, n // 2))
    t = np.arange(n, dtype=float)
    detrended = y - np.polyval(np.polyfit(t, y, 1), t)
    var = float(np.dot(detrended, detrended))
    if var <= 1e-12:
        return 1
    acfs: dict[int, float] = {}
    for lag in range(2, limit + 1):
        a = detrended[:-lag]
        b = detrended[lag:]
        denom = np.sqrt(float(np.dot(a, a) * np.dot(b, b)))
        if denom <= 1e-12:
            continue
        acfs[lag] = float(np.dot(a, b) / denom)
    if not acfs:
        return 1
    scores: dict[int, float] = {}
    for lag, acf in acfs.items():
        if acf <= 0.05:
            continue
        # A lag whose second harmonic is out of range has no way to prove the
        # cycle is persistent, so it gets an unfairly high raw-ACF score. Keep
        # only cycles that repeat at least twice inside the search window.
        if lag * 2 > limit:
            continue
        harmonics = [acf] + [acfs[lag * k] for k in (2, 3) if lag * k in acfs]
        scores[lag] = sum(harmonics) / len(harmonics)
    if not scores:
        return 1
    best_lag = max(scores, key=scores.__getitem__)
    best_score = scores[best_lag]
    if best_score < 0.2:
        return 1
    # Prefer the smallest period that explains almost as much as the best one,
    # so a 12-month cycle is not reported as its 24-month harmonic.
    for lag in sorted(scores):
        if scores[lag] >= 0.92 * best_score and n >= 2 * lag:
            return int(lag)
    return int(best_lag)


def resolve_seasonality(y: np.ndarray, requested: int | None, max_period: int | None = None) -> int:
    n = len(y)
    if requested and int(requested) > 1:
        return max(2, min(int(requested), max(2, n // 2)))
    if requested == 0:
        return infer_seasonality(y, max_period=max_period)
    return 1


def seasonal_means(y: np.ndarray, m: int) -> np.ndarray:
    """Additive seasonal component via a centred moving average (classical)."""
    y = np.asarray(y, float)
    n = y.size
    if m < 2 or n < 2 * m:
        return np.zeros(n)
    if m % 2 == 0:
        half = m // 2
        kernel = np.ones(m) / m
        smooth = np.convolve(y, kernel, mode="valid")
        # 2xMA: average adjacent m-MAs so every value is centred on an integer t
        centred = (smooth[:-1] + smooth[1:]) / 2
        trend = np.full(n, np.nan)
        trend[half : half + centred.size] = centred
    else:
        half = m // 2
        trend = np.convolve(y, np.ones(m) / m, mode="valid")
        trend = np.pad(trend, (half, half), constant_values=np.nan)
    detached = y - trend
    means = np.array(
        [np.nanmean(detached[i::m]) if np.isfinite(detached[i::m]).any() else 0.0 for i in range(m)]
    )
    means -= np.nanmean(means)
    return means[np.arange(n) % m]


def deseasonalize(y: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    if m < 2 or len(y) < 2 * m:
        return np.asarray(y, float).copy(), np.zeros(len(y))
    season = seasonal_means(y, m)
    return np.asarray(y, float) - season, season


def golden_minimize(
    fn: Callable[[float], float],
    lo: float,
    hi: float,
    iterations: int = 32,
    tol: float = 1e-7,
) -> float:
    """Golden-section search for a unimodal minimum on ``[lo, hi]``."""
    phi = (np.sqrt(5) - 1) / 2
    a, b = float(lo), float(hi)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(iterations):
        if abs(b - a) < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = fn(d)
    return (a + b) / 2


def coordinate_minimize(
    fn: Callable[[np.ndarray], float],
    starts: list[float],
    bounds: list[tuple[float, float]],
    passes: int = 3,
) -> np.ndarray:
    """Crude coordinate descent on a low-dimensional SSE surface."""
    x = np.clip(np.asarray(starts, float), [b[0] for b in bounds], [b[1] for b in bounds])
    for _ in range(passes):
        before = float(fn(x))
        for i, (lo, hi) in enumerate(bounds):

            def step(value: float, i: int = i) -> float:
                trial = x.copy()
                trial[i] = value
                return float(fn(trial))

            x[i] = golden_minimize(step, lo, hi)
        after = float(fn(x))
        if abs(before - after) < 1e-9:
            break
    return x


def linear_trend(y: np.ndarray) -> tuple[float, float]:
    t = np.arange(len(y), dtype=float)
    if len(y) < 2:
        return float(y[-1]), 0.0
    slope, intercept = np.polyfit(t, y, 1)
    return float(intercept), float(slope)


def damped_trend_forecast(level: float, trend: float, horizon: int, phi: float = 0.9) -> np.ndarray:
    steps = np.arange(1, horizon + 1)
    factors = np.cumsum(phi**steps)
    return level + trend * factors
