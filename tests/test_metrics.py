from __future__ import annotations

import math

import numpy as np
import pytest

from tfa.metrics import (
    backtest,
    clean_metrics,
    evaluate,
    mae,
    mape,
    mase,
    naive_scale,
    pinball,
    rmse,
    smape,
    wape,
)
from tfa.models import build_engine


def test_basic_errors():
    assert mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)
    assert rmse([1, 2], [1, 4]) == pytest.approx(math.sqrt(2))
    assert mape([100, 50], [110, 45]) == pytest.approx(10.0)
    assert smape([100, 50], [110, 45]) == pytest.approx((2 * 10 / 210 + 2 * 5 / 95) / 2 * 100)
    assert wape([100, 50], [110, 45]) == pytest.approx(15 / 150 * 100)


def test_naive_scale_and_mase():
    y = np.array([1.0, 2.0, 4.0, 7.0])
    assert naive_scale(y, 1) == pytest.approx(2.0)
    assert mase([8.0, 9.0], [7.0, 9.0], y, 1) == pytest.approx(0.25)
    seasonal = np.array([1.0, 10.0, 2.0, 11.0, 3.0, 12.0])
    assert naive_scale(seasonal, 2) == pytest.approx(1.0)
    assert math.isnan(naive_scale([5.0, 5.0], 1))
    assert math.isnan(mase([1.0], [2.0], [5.0, 5.0], 1))


def test_pinball():
    assert pinball([1.0], [0.0], 0.9) == pytest.approx(0.9)
    assert pinball([0.0], [1.0], 0.9) == pytest.approx(0.1)
    assert pinball([1.0], [1.0], 0.5) == pytest.approx(0.0)


def test_evaluate_contains_expected_keys():
    metrics = evaluate([1, 2, 3, 4], [4, 6], [5, 5], seasonality=1)
    assert metrics["n"] == 2
    assert metrics["mae"] == pytest.approx(1.0)
    assert 0 <= metrics["mase"] < 10
    assert metrics["wape"] > 0
    assert all(math.isfinite(value) for value in metrics.values())


def test_evaluate_mase_uses_training_scale_only():
    y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([12.0, 18.0])
    metrics = evaluate(y_train, y_true, y_pred, seasonality=1)
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["mase"] == pytest.approx(2.0)
    # Changing holdout actuals must not change the denominator for the same error.
    bigger = evaluate(y_train, np.array([1000.0, 2000.0]), np.array([1002.0, 1998.0]), 1)
    assert bigger["mase"] == pytest.approx(2.0)


def test_clean_metrics_drops_non_finite():
    cleaned = clean_metrics({"a": 1.23456789, "b": float("nan"), "c": float("inf")})
    assert cleaned == {"a": 1.234568}


def test_backtest_linear_series_is_accurate():
    y = np.arange(60, dtype=float) * 2 + 5
    metrics = backtest(lambda: build_engine("drift"), y, horizon=6, windows=3, seasonality=1)
    assert metrics["windows"] == 3
    assert metrics["mase"] == pytest.approx(0.0, abs=1e-8)
    assert metrics["mae"] == pytest.approx(0.0, abs=1e-8)


def test_backtest_too_short_returns_empty():
    assert backtest(lambda: build_engine("naive"), [1.0, 2.0, 3.0], horizon=5) == {}


def test_backtest_survives_failing_candidate():
    class Broken:
        def fit(self, y):
            raise RuntimeError("nope")

        def predict(self, horizon):
            raise RuntimeError("nope")

    assert backtest(Broken, np.arange(30.0), horizon=3, windows=2) == {}


def test_evaluate_short_inputs():
    assert evaluate([], [], []) == {}
