"""Forecast accuracy metrics and rolling-origin backtesting."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .models.base import BaseEngine

_EPS = 1e-9


def as_float_array(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def mae(y_true, y_pred) -> float:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(yt - yp))) if yt.size else float("nan")


def rmse(y_true, y_pred) -> float:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if yt.size else float("nan")


def mape(y_true, y_pred) -> float:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.maximum(np.abs(yt), _EPS)
    return float(np.mean(np.abs((yt - yp) / denom)) * 100)


def smape(y_true, y_pred) -> float:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.maximum(np.abs(yt) + np.abs(yp), _EPS)
    return float(np.mean(2 * np.abs(yt - yp) / denom) * 100)


def wape(y_true, y_pred) -> float:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(yt))
    if denom < _EPS:
        return float("nan")
    return float(np.sum(np.abs(yt - yp)) / denom * 100)


def naive_scale(y: np.ndarray, seasonality: int = 1) -> float:
    """Mean absolute error of the seasonal-naive forecast on ``y``."""
    y = np.asarray(y, float).reshape(-1)
    m = max(1, int(seasonality or 1))
    if y.size <= m:
        return float("nan")
    scale = float(np.mean(np.abs(y[m:] - y[:-m])))
    if scale < _EPS:
        scale = float(np.mean(np.abs(np.diff(y))))
    return scale if scale >= _EPS else float("nan")


def mase(y_true, y_pred, y_scale, seasonality: int = 1) -> float:
    scale = naive_scale(np.asarray(y_scale, float), seasonality)
    if not np.isfinite(scale) or scale < _EPS:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))) / scale)


def pinball(y_true, y_pred, quantile: float) -> float:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    diff = yt - yp
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def evaluate(y_train, y_true, y_pred, seasonality: int = 1) -> dict[str, float]:
    y_train = np.asarray(y_train, float)
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    n = min(y_true.size, y_pred.size)
    if n == 0:
        return {}
    y_true, y_pred = y_true[:n], y_pred[:n]
    scale_source = np.concatenate([y_train, y_true]) if y_train.size else y_true
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "mase": mase(y_true, y_pred, scale_source, seasonality),
        "n": float(n),
    }


def clean_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 6) for k, v in metrics.items() if np.isfinite(v)}


def backtest(
    factory: Callable[[], BaseEngine],
    y,
    horizon: int = 12,
    windows: int = 3,
    seasonality: int = 1,
    step: int | None = None,
    min_train: int | None = None,
) -> dict[str, float]:
    """Rolling-origin evaluation of a *fresh* engine per window.

    ``factory`` must return an unfitted engine.  Windows walk backwards from the
    end of the series; the last ``horizon`` observations are always used as the
    final holdout.
    """
    y = np.asarray(y, float).reshape(-1)
    n = y.size
    horizon = max(1, int(horizon))
    m = max(1, int(seasonality or 1))
    step = max(1, int(step or horizon))
    if min_train is None:
        min_train = max(8, 2 * m + 2)
    if n < min_train + horizon:
        return {}

    cuts: list[int] = []
    for k in range(max(1, windows)):
        cut = n - horizon - k * step
        if cut < min_train:
            break
        cuts.append(cut)

    if not cuts:
        return {}

    truths: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    for cut in cuts:
        train = y[:cut]
        truth = y[cut : cut + horizon]
        if truth.size < horizon:
            continue
        engine = factory()
        try:
            engine.fit(train)
            mean = engine.predict(horizon).mean
        except Exception:  # noqa: BLE001 - a candidate model must not break the loop
            continue
        truths.append(truth)
        preds.append(np.asarray(mean, float)[: truth.size])

    if not truths:
        return {}
    metrics = evaluate(y[: cuts[-1]], np.concatenate(truths), np.concatenate(preds), m)
    metrics["windows"] = float(len(truths))
    metrics["horizon"] = float(horizon)
    return clean_metrics(metrics)
