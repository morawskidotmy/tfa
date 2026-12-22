from __future__ import annotations

import numpy as np
import pytest

from tfa.models import UnknownModelError, build_engine
from tfa.models.base import BaseEngine, ModelError, NotFitted
from tfa.models.utils import (
    infer_seasonality,
    resolve_seasonality,
    seasonal_means,
)

SEASON = 12


def _params(name: str) -> dict:
    base = {"seasonality": SEASON}
    if name == "mlp":
        base.update({"epochs": 25, "hidden": "16,8", "lags": 12, "seed": 3})
    elif name == "arima" or name == "sarima":
        base.update({"p": 1, "d": 0, "q": 0})
    elif name == "auto":
        base.update({"mode": "best", "candidates": "theta,holt_winters,seasonal_naive"})
    elif name == "ensemble":
        base.update({"candidates": "theta,holt_winters,seasonal_naive"})
    return base


ALL_ENGINES = [
    "naive",
    "mean",
    "drift",
    "seasonal_naive",
    "ses",
    "holt",
    "holt_winters",
    "theta",
    "croston",
    "arima",
    "sarima",
    "prophet",
    "ar",
    "ridge",
    "mlp",
    "ensemble",
    "auto",
]


@pytest.mark.parametrize("name", ALL_ENGINES)
def test_every_engine_fits_and_forecasts(name: str, seasonal_y: np.ndarray):
    engine = build_engine(name, _params(name))
    engine.fit(seasonal_y)
    assert engine.is_fitted
    assert engine.n_obs_ == len(seasonal_y)
    assert engine.fitted_.size == len(seasonal_y)
    assert engine.resid_.size > 0
    assert np.all(np.isfinite(engine.resid_))

    forecast = engine.predict(8)
    assert len(forecast) == 8
    assert np.all(np.isfinite(forecast.mean))
    for low, high in ((forecast.lower80, forecast.upper80), (forecast.lower95, forecast.upper95)):
        assert low is not None and high is not None
        assert np.all(low <= forecast.mean + 1e-9)
        assert np.all(high >= forecast.mean - 1e-9)
        assert np.all(np.isfinite(low)) and np.all(np.isfinite(high))


@pytest.mark.parametrize("name", ALL_ENGINES)
def test_every_engine_state_roundtrip(name: str, seasonal_y: np.ndarray):
    engine = build_engine(name, _params(name))
    engine.fit(seasonal_y[:72])
    expected = engine.predict(5).mean
    clone = type(engine)(**engine.params)
    clone.load_state(engine.to_state())
    assert clone.is_fitted
    np.testing.assert_allclose(clone.predict(5).mean, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(
    "name", ["naive", "mean", "drift", "seasonal_naive", "theta", "arima", "mlp"]
)
def test_predict_requires_fit(name: str):
    engine = build_engine(name, _params(name))
    with pytest.raises(NotFitted):
        engine.predict(3)


def test_engine_rejects_unfilled_missing_values():
    with pytest.raises(ModelError, match="missing or non-finite"):
        build_engine("theta").fit([1.0, np.nan, 3.0, 4.0, 5.0])
    with pytest.raises(ModelError, match="missing or non-finite"):
        build_engine("naive").fit([1.0, 2.0, np.inf, 4.0])


def test_engine_predict_raises_on_non_finite_forecast():
    class Bad(BaseEngine):
        name = "bad"

        def _fit(self, y):
            self.fitted_ = y.copy()

        def _predict(self, horizon):
            return np.full(horizon, np.nan)

    with pytest.raises(ModelError, match="non-finite"):
        Bad().fit([1.0, 2.0, 3.0]).predict(2)


def test_hf_adapter_normalizes_non_finite_and_short_samples():
    from tfa.models.adapters import HFEngine
    from tfa.models.base import Forecast

    class FakeHF(HFEngine):
        def _fit(self, y):
            self.fitted_ = y.copy()

        def _samples(self, horizon):
            return np.array([[1.0, np.nan, np.inf, -2.0]])

    engine = FakeHF()
    engine.fit([1.0, 2.0, 3.0, 4.0])
    forecast = engine.predict(6)
    assert isinstance(forecast, Forecast)
    assert len(forecast.mean) == 6
    for array in (
        forecast.mean,
        forecast.lower80,
        forecast.upper80,
        forecast.lower95,
        forecast.upper95,
    ):
        assert np.all(np.isfinite(array))
    assert np.all(forecast.mean >= 0.0)
    assert np.all(forecast.lower95 >= 0.0)


def test_hf_adapter_empty_samples_handled_once():
    from tfa.models.adapters import HFEngine

    calls = {"count": 0}

    class EmptyHF(HFEngine):
        def _fit(self, y):
            self.fitted_ = y.copy()
            self.context_ = y[-4:].copy()

        def _samples(self, horizon):
            calls["count"] += 1
            return None

    engine = EmptyHF()
    engine.fit([1.0, 2.0, 3.0, 4.0])
    forecast = engine.predict(5)
    assert calls["count"] == 1
    assert len(forecast.mean) == 5
    assert np.all(forecast.mean == 4.0)

    calls["count"] = 0

    class NoContextHF(HFEngine):
        def _fit(self, y):
            self.fitted_ = y.copy()

        def _samples(self, horizon):
            calls["count"] += 1
            return np.array([])

    no_context = NoContextHF()
    no_context.fit([1.0, 2.0, 3.0])
    with pytest.raises(ModelError, match="no samples"):
        no_context.predict(3)
    assert calls["count"] == 1


def test_ar_and_mlp_use_reversed_history_window():
    y = np.array([1.0, 2.0, 4.0, 7.0, 11.0, 13.0, 18.0, 24.0, 29.0, 37.0])
    ar = build_engine("ar", {"lags": 2, "alpha": 0.1}).fit(y)
    window = np.array([y[-1], y[-2]])
    z = (window - ar.x_mean_) / ar.x_std_
    expected = ar.y_mean_ + ar.y_std_ * float(np.dot(ar.coef_, z))
    assert ar.predict(1).mean[0] == pytest.approx(expected)
    reversed_z = (window[::-1] - ar.x_mean_) / ar.x_std_
    wrong = ar.y_mean_ + ar.y_std_ * float(np.dot(ar.coef_, reversed_z))
    assert abs(wrong - expected) > 1e-6

    mlp = build_engine("mlp", {"lags": 2, "hidden": "4", "epochs": 8, "seed": 3}).fit(y)
    ws, bs = mlp._unpack()
    window = np.array([y[-1], y[-2]])
    z = (window - mlp.x_mean_) / mlp.x_std_
    pred, _, _ = mlp._forward(z.reshape(1, -1), ws, bs)
    expected_mlp = float(pred[0]) * mlp.y_std_ + mlp.y_mean_
    assert mlp._predict(1)[0] == pytest.approx(expected_mlp)
    assert mlp.predict(1).mean[0] == pytest.approx(max(expected_mlp, 0.0))


def test_arima_accepts_null_order_params(seasonal_y: np.ndarray):
    engine = build_engine("arima", {"p": None, "d": None, "q": None}).fit(seasonal_y)
    assert np.all(np.isfinite(engine.predict(4).mean))
    sarima = build_engine(
        "sarima",
        {"p": 1, "d": 0, "q": 0, "seasonality": 12, "seasonal_d": None},
    ).fit(seasonal_y)
    assert np.all(np.isfinite(sarima.predict(4).mean))


def test_mlp_epochs_zero_does_not_expand_to_default():
    engine = build_engine("mlp", {"lags": 4, "hidden": "4", "epochs": 0, "seed": 1}).fit(
        np.arange(20, dtype=float)
    )
    assert engine.epochs_done_ == 1


def test_clone_does_not_share_mutable_weights():
    y = np.sin(np.arange(40, dtype=float) / 3) + np.arange(40) * 0.05
    mlp = build_engine("mlp", {"lags": 4, "hidden": "6", "epochs": 10, "seed": 2}).fit(y)
    original_weights = mlp.weights_.copy()
    original_forecast = mlp.predict(3).mean.copy()
    clone = mlp.clone()
    clone.finetune(y + 10.0, epochs=5)
    np.testing.assert_array_equal(mlp.weights_, original_weights)
    np.testing.assert_allclose(mlp.predict(3).mean, original_forecast)

    ensemble = build_engine("ensemble", {"candidates": "theta,naive", "seasonality": 12}).fit(
        y[:72]
    )
    ensemble_clone = ensemble.clone()
    ensemble_clone.engines_[0].params["mutated"] = True
    assert "mutated" not in ensemble.engines_[0].params
    ensemble_clone.fitted_[0] = 9999.0
    assert ensemble.fitted_[0] != 9999.0


def test_all_engines_refresh_nonnegative_on_absorb():
    positive = np.arange(40, dtype=float) + 10.0
    params = {
        "seasonality": 1,
        "lags": 4,
        "hidden": "4",
        "epochs": 3,
        "candidates": "naive,mean",
    }
    names = [
        "naive",
        "mean",
        "drift",
        "seasonal_naive",
        "ses",
        "holt",
        "holt_winters",
        "croston",
        "ar",
        "mlp",
        "ensemble",
    ]
    for name in names:
        engine = build_engine(name, params).fit(positive)
        assert engine._nonnegative is True
        negative_tail = np.concatenate([positive, [-1.0, -2.0]])
        assert engine.absorb(negative_tail)
        assert engine._nonnegative is False, name
        positive_tail = np.concatenate([positive, [1.0, 2.0, 3.0, 4.0]])
        assert engine.absorb(positive_tail)
        assert engine._nonnegative is True, name


def test_mlp_finetune_and_absorb_update_nonnegative_flag():
    positive = np.arange(30, dtype=float) + 5.0
    negative = -np.arange(30, dtype=float) - 5.0
    engine = build_engine("mlp", {"lags": 4, "hidden": "4", "epochs": 4, "seed": 1}).fit(positive)
    assert engine._nonnegative is True
    engine.finetune(negative, epochs=2)
    assert engine._nonnegative is False
    assert engine.absorb(np.concatenate([negative, [-100.0, -110.0]]))
    assert engine._nonnegative is False
    assert engine.absorb(np.concatenate([positive, [100.0, 110.0]]))
    assert engine._nonnegative is True


def test_mlp_finetune_rejects_nan():
    engine = build_engine("mlp", {"epochs": 2, "hidden": "4", "lags": 4}).fit(
        np.arange(20, dtype=float)
    )
    with pytest.raises(ModelError, match="missing or non-finite"):
        engine.finetune([1.0, 2.0, np.nan, 4.0, 5.0], epochs=1)


def test_too_short_series_rejected():
    for name in ("naive", "theta", "holt_winters"):
        with pytest.raises(ModelError):
            build_engine(name).fit([1.0, 2.0])


def test_naive_mean_drift_formulas(seasonal_y: np.ndarray):
    y = seasonal_y
    naive = build_engine("naive").fit(y)
    assert np.allclose(naive.predict(4).mean, y[-1])
    mean = build_engine("mean").fit(y)
    assert np.allclose(mean.predict(4).mean, y.mean())
    drift = build_engine("drift").fit(y)
    expected = y[-1] + (y[-1] - y[0]) / (len(y) - 1) * np.arange(1, 5)
    np.testing.assert_allclose(drift.predict(4).mean, expected)


def test_seasonal_naive_repeats_last_season(seasonal_y: np.ndarray):
    engine = build_engine("seasonal_naive", {"seasonality": SEASON}).fit(seasonal_y)
    expected = np.resize(seasonal_y[-SEASON:], 5)
    np.testing.assert_allclose(engine.predict(5).mean, expected)


def test_ses_holt_and_hw_update_level():
    y = np.arange(1, 61, dtype=float) + 10
    ses = build_engine("ses").fit(y)
    assert ses.alpha_ > 0
    assert ses.predict(1).mean[0] > y[-1] - 1
    holt = build_engine("holt").fit(y)
    assert holt.trend_ == pytest.approx(1.0, abs=0.05)
    seasonal = y + 5 * np.sin(2 * np.pi * np.arange(60) / 12)
    hw = build_engine("holt_winters", {"seasonality": 12}).fit(seasonal)
    assert hw.seasonality_ == 12
    assert np.all(np.isfinite(hw.predict(12).mean))


def test_multiplicative_hw_on_positive_series(seasonal_y: np.ndarray):
    engine = build_engine("holt_winters", {"seasonality": SEASON, "seasonal": "mul"}).fit(
        np.abs(seasonal_y) + 10
    )
    assert engine.seasonal_mode_ == "mul"
    assert np.all(engine.predict(12).mean > 0)


def test_theta_multiplicative_decomposition(seasonal_y: np.ndarray):
    engine = build_engine("theta", {"seasonality": SEASON}).fit(seasonal_y)
    assert engine.seasonal_mode_ in {"add", "mul"}
    assert 0 < engine.blend_ <= 0.5
    fc = engine.predict(12).mean
    assert np.isfinite(fc).all()
    assert fc.max() > fc.min()


def test_croston_does_not_let_first_demand_corrupt_interval():
    y = np.array([0, 0, 5, 0, 0, 0, 7, 0], dtype=float)
    engine = build_engine("croston", {"alpha": 0.5}).fit(y)
    assert engine.p_ == pytest.approx(4.0)
    assert engine.last_idx_ == 6


def test_croston_shift_invariance_and_z_update():
    first = build_engine("croston", {"alpha": 0.5}).fit(
        np.array([0, 0, 5, 0, 0, 0, 7, 0], dtype=float)
    )
    shifted = build_engine("croston", {"alpha": 0.5}).fit(
        np.array([0, 5, 0, 0, 0, 7, 0], dtype=float)
    )
    assert first.z_ == pytest.approx(shifted.z_)
    assert first.p_ == pytest.approx(shifted.p_)
    np.testing.assert_allclose(first.fitted_[1:], shifted.fitted_)


def test_smoothing_respects_partial_parameter_overrides():
    y = 10 + np.arange(60, dtype=float) * 0.5 + 3 * np.sin(2 * np.pi * np.arange(60) / 12)
    holt = build_engine("holt", {"alpha": 0.5}).fit(y)
    assert holt.alpha_ == pytest.approx(0.5)
    assert 0.001 <= holt.beta_ <= 0.999
    hw = build_engine("holt_winters", {"seasonality": 12, "alpha": 0.5, "beta": 0.2}).fit(y)
    assert hw.alpha_ == pytest.approx(0.5)
    assert hw.beta_ == pytest.approx(0.2)
    assert hw.gamma_ > 0


def test_croston_handles_zeros_and_all_zero():
    intermittent = np.array([0, 0, 5, 0, 0, 0, 3, 0, 0, 7, 0, 0, 0, 0] * 2, dtype=float)
    engine = build_engine("croston").fit(intermittent)
    assert engine.predict(3).mean[0] > 0
    zero = np.zeros(20)
    engine = build_engine("croston").fit(zero)
    assert np.allclose(engine.predict(3).mean, 0.0)


def test_arima_estimates_ar1():
    rng = np.random.default_rng(3)
    y = np.zeros(160)
    for i in range(1, len(y)):
        y[i] = 0.72 * y[i - 1] + rng.normal(0, 0.15)
    engine = build_engine("arima", {"p": 1, "d": 0, "q": 0}).fit(y)
    assert engine.p_ == 1
    assert engine.phi_[0] == pytest.approx(0.72, abs=0.18)
    forecast = engine.predict(10)
    assert np.all(np.isfinite(forecast.mean))
    width = forecast.upper95 - forecast.lower95
    assert np.all(np.diff(width) >= -1e-9)


def test_arima_short_series_explicit_orders():
    for p, q, n in ((5, 5, 10), (2, 2, 5)):
        y = np.arange(n, dtype=float)
        engine = build_engine("arima", {"p": p, "q": q, "d": 0}).fit(y)
        forecast = engine.predict(3)
        assert np.all(np.isfinite(forecast.mean))
        assert engine.theta_.size == engine.q_
        assert engine.phi_.size == engine.p_
        clone = type(engine)(**engine.params)
        clone.load_state(engine.to_state())
        np.testing.assert_allclose(clone.predict(3).mean, forecast.mean, rtol=1e-8)


def test_arima_auto_orders_on_trend():
    y = np.arange(40, dtype=float) + np.sin(np.arange(40))
    engine = build_engine("arima").fit(y)
    assert engine.p_ >= 0 and engine.d_ in (0, 1) and engine.q_ >= 0
    assert np.all(np.isfinite(engine.predict(4).mean))


def test_sarima_captures_seasonality(seasonal_y: np.ndarray):
    engine = build_engine("sarima", {"seasonality": 12, "p": 1, "d": 0, "q": 0}).fit(seasonal_y)
    assert engine.seasonality_ == 12
    fc = engine.predict(12).mean
    assert np.isfinite(fc).all()
    assert fc.std() > 1.0


def test_sarima_recursive_seasonal_forecast_beyond_one_season():
    m = 4
    seasonal = np.tile([0.0, 10.0, 0.0, 10.0], 20)
    y = np.arange(seasonal.size, dtype=float) + seasonal
    engine = build_engine(
        "sarima",
        {"seasonality": m, "p": 0, "d": 0, "q": 0, "seasonal_d": 1},
    ).fit(y)
    fc = engine.predict(2 * m).mean
    # Every step continues the linear trend; the second season must build on
    # the first season's forecast, not repeat the observed tail.
    assert fc[m] - fc[0] == pytest.approx(m, abs=0.5)
    assert fc[-1] > fc[m - 1] + 2.0


def test_sarima_seasonal_sigma_waits_for_second_season():
    from tfa.models.arima import ARIMAEngine

    m = 4
    rng = np.random.default_rng(4)
    y = np.array([0.0, 10.0, 0.0, 10.0] * 10, dtype=float) + rng.normal(0, 1.0, 40)
    engine = build_engine(
        "sarima", {"seasonality": m, "p": 0, "d": 0, "q": 0, "seasonal_d": 1}
    ).fit(y)
    assert engine.seasonal_sd_ > 0
    base = ARIMAEngine._sigma(engine, 2 * m)
    sigma = engine._sigma(2 * m)
    np.testing.assert_allclose(sigma[:m], base[:m])
    assert sigma[m] > base[m]


def test_sarima_rejects_disabled_seasonal_difference(seasonal_y: np.ndarray):
    engine = build_engine("sarima", {"seasonality": 12, "seasonal_d": 0})
    with pytest.raises(ModelError, match="seasonal_d"):
        engine.fit(seasonal_y)


def test_prophet_tracks_trend(seasonal_y: np.ndarray):
    engine = build_engine("prophet", {"seasonality": 12}).fit(seasonal_y)
    fc = engine.predict(24).mean
    assert np.all(np.isfinite(fc))
    assert fc[-1] > seasonal_y.mean()


def test_ar_and_ridge_multistep(seasonal_y: np.ndarray):
    for name in ("ar", "ridge"):
        engine = build_engine(name, {"lags": 12}).fit(seasonal_y)
        assert engine.lags_ == 12
        assert engine.predict(6).mean.shape == (6,)
        assert np.all(np.isfinite(engine.predict(6).mean))


def test_mlp_training_and_finetune(seasonal_y: np.ndarray):
    params = {"lags": 12, "hidden": "16", "epochs": 40, "lr": 0.02, "seed": 4}
    engine = build_engine("mlp", params).fit(seasonal_y)
    assert engine.loss_ > 0
    assert np.isfinite(engine.loss_)
    first = engine.predict(4).mean
    result = engine.finetune(seasonal_y + 2, epochs=5)
    assert result["engine"] == "mlp"
    assert result["epochs"] == 5
    second = engine.predict(4).mean
    assert not np.allclose(first, second)


def test_mlp_seed_is_deterministic(seasonal_y: np.ndarray):
    params = {"lags": 12, "hidden": "8", "epochs": 15, "seed": 11}
    a = build_engine("mlp", params).fit(seasonal_y)
    b = build_engine("mlp", params).fit(seasonal_y)
    np.testing.assert_allclose(a.predict(6).mean, b.predict(6).mean, rtol=1e-10)


def test_ensemble_absorb_is_atomic():
    y = np.arange(40, dtype=float) + 10.0
    extended = np.concatenate([y, [-1.0, -2.0]])
    mixed = build_engine("ensemble", {"candidates": "naive,theta", "seasonality": 1}).fit(y)
    naive_before = mixed.engines_[0].last_
    prediction_before = mixed.predict(2).mean.copy()
    assert mixed.absorb(extended) is False
    assert mixed.engines_[0].last_ == naive_before
    assert mixed.n_obs_ == 40
    np.testing.assert_allclose(mixed.predict(2).mean, prediction_before)

    supported = build_engine("ensemble", {"candidates": "naive,mean", "seasonality": 1}).fit(y)
    assert supported.absorb(extended) is True
    assert supported.n_obs_ == 42
    assert supported.engines_[0].last_ == pytest.approx(-2.0)
    assert supported._nonnegative is False


def test_ensemble_raises_when_all_candidates_fail():
    class Failing(BaseEngine):
        name = "failing"

        def _fit(self, y):
            self.fitted_ = y.copy()

        def _predict(self, horizon):
            raise ModelError("boom")

    class NaNs(BaseEngine):
        name = "nans"

        def _fit(self, y):
            self.fitted_ = y.copy()

        def _predict(self, horizon):
            return np.full(horizon, np.nan)

    for candidate in (Failing(), NaNs()):
        ensemble = build_engine("ensemble", {"candidates": "naive"})
        ensemble._fitted = True
        ensemble.engines_ = [candidate]
        ensemble.weights_ = np.array([1.0])
        with pytest.raises(ModelError):
            ensemble.predict(3)


def test_ensemble_weights_and_best_mode(seasonal_y: np.ndarray):
    ensemble = build_engine(
        "ensemble", {"seasonality": 12, "candidates": "theta,holt_winters,seasonal_naive"}
    ).fit(seasonal_y)
    assert len(ensemble.engines_) >= 1
    assert np.isclose(np.sum(ensemble.weights_), 1.0)
    assert ensemble.mode_ == "ensemble"
    assert np.all(np.isfinite(ensemble.predict(6).mean))

    best = build_engine(
        "auto", {"seasonality": 12, "candidates": "theta,holt_winters,seasonal_naive"}
    ).fit(seasonal_y)
    assert best.mode_ == "best"
    assert len(best.engines_) == 1
    assert np.isclose(best.weights_[0], 1.0)


def test_ensemble_nested_state_roundtrip(seasonal_y: np.ndarray):
    engine = build_engine(
        "ensemble", {"seasonality": 12, "candidates": "theta,seasonal_naive"}
    ).fit(seasonal_y[:72])
    expected = engine.predict(6).mean
    clone = build_engine("ensemble", engine.params)
    clone.load_state(engine.to_state())
    assert len(clone.engines_) == len(engine.engines_)
    np.testing.assert_allclose(clone.predict(6).mean, expected, rtol=1e-8)


@pytest.mark.parametrize(
    "name", ["naive", "mean", "drift", "seasonal_naive", "ses", "holt", "holt_winters"]
)
def test_absorb_updates_state(name: str, seasonal_y: np.ndarray):
    engine = build_engine(name, {"seasonality": 12}).fit(seasonal_y[:72])
    before = engine.predict(3).mean
    updated = np.concatenate([seasonal_y[:72], np.full(4, seasonal_y[-1] + 50)])
    assert engine.absorb(updated)
    after = engine.predict(3).mean
    assert engine.n_obs_ == len(updated)
    assert np.all(np.isfinite(after))
    if name in {"naive", "seasonal_naive", "mean", "drift"}:
        assert not np.allclose(before, after)


def test_absorb_ar_and_mlp_history(seasonal_y: np.ndarray):
    ar = build_engine("ar", {"lags": 12}).fit(seasonal_y[:72])
    updated = np.concatenate([seasonal_y[:72], seasonal_y[72:76]])
    assert ar.absorb(updated)
    np.testing.assert_allclose(ar.history_, updated[-12:])
    mlp = build_engine("mlp", {"lags": 12, "epochs": 5, "hidden": "8"}).fit(seasonal_y[:72])
    assert mlp.absorb(updated)
    np.testing.assert_allclose(mlp.history_, updated[-12:])


def test_unknown_model_and_adapter_errors():
    with pytest.raises(UnknownModelError):
        build_engine("definitely-not-real")

    # Chronos-2 and Chronos-3 now load and run on CPU in the suite environment.
    chronos2 = build_engine("chronos-2").fit(np.arange(20.0))
    assert np.all(np.isfinite(chronos2.predict(3).mean))

    chronos3 = build_engine("chronos-3-large").fit(np.arange(20.0))
    assert np.all(np.isfinite(chronos3.predict(3).mean))


def test_infer_seasonality_helpers(seasonal_y: np.ndarray):
    assert infer_seasonality(seasonal_y) == 12
    assert infer_seasonality(np.ones(30)) == 1
    assert infer_seasonality(np.arange(5.0)) == 1
    assert resolve_seasonality(seasonal_y, 0) == 12
    assert resolve_seasonality(seasonal_y, 6) == 6
    assert resolve_seasonality(seasonal_y, 500) <= len(seasonal_y) // 2
    season = seasonal_means(seasonal_y, 12)
    assert season.size == len(seasonal_y)
    assert abs(season.mean()) < 1e-7


def test_constant_series_is_supported():
    for name in ("naive", "mean", "drift", "ses", "theta", "holt_winters"):
        engine = build_engine(name, {"seasonality": 1}).fit(np.full(20, 5.0))
        forecast = engine.predict(3)
        assert np.all(np.isfinite(forecast.mean))
        assert np.allclose(forecast.mean, 5.0, atol=1e-6)


def test_base_engine_abstract():
    with pytest.raises(TypeError):
        BaseEngine()


def _wave(period: int, cycles: int, amplitude: float = 10.0, base: float = 100.0):
    t = np.arange(period * cycles)
    return base + amplitude * np.sin(2 * np.pi * t / period) + 0.01 * t


def test_infer_seasonality_survives_smooth_trends():
    hourly = _wave(24, 45)
    assert infer_seasonality(hourly) == 24
    weekly = _wave(7, 60)
    assert infer_seasonality(weekly) == 7
    # a long lag must not win just because its second harmonic is unavailable
    noisy = hourly + np.random.default_rng(0).normal(0, 0.2, hourly.size)
    assert infer_seasonality(noisy) == 24


def test_nonnegative_series_never_forecasts_below_zero():
    y = np.array([5.0] * 40 + [1000.0, 700.0, 300.0, 80.0, 20.0])
    engine = build_engine("holt", {"alpha": 0.95, "beta": 0.6}).fit(y)
    forecast = engine.predict(8)
    assert np.all(forecast.mean >= 0)
    assert np.all(forecast.lower80 >= 0)
    assert np.all(forecast.lower95 >= 0)


def test_negative_series_can_forecast_below_zero():
    y = np.linspace(10.0, -10.0, 20)
    forecast = build_engine("drift").fit(y).predict(5)
    assert np.all(forecast.mean < 0)


def test_ar_shrinks_explosive_coefficients():
    from tfa.models.regression import _ar_radius

    rng = np.random.default_rng(7)
    y = np.zeros(200)
    y[0] = 1.0
    for t in range(1, y.size):
        y[t] = 1.3 * y[t - 1] + rng.normal(0, 0.1)
    engine = build_engine("ar").fit(y / np.abs(y).max())
    assert _ar_radius(np.asarray(engine.coef_)) <= 0.995
    forecast = engine.predict(24).mean
    assert np.all(np.isfinite(forecast))
    assert np.max(np.abs(forecast)) < 1e6


def test_auto_scores_candidates_on_rolling_windows(seasonal_y: np.ndarray):
    auto = build_engine(
        "auto", {"seasonality": 12, "candidates": "theta,holt_winters,seasonal_naive"}
    ).fit(seasonal_y)
    assert auto.mode_ == "best"
    assert auto.candidate_names_
    assert np.all(np.isfinite(auto.predict(6).mean))
