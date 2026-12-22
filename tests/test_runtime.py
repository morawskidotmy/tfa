from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfa.data import DataError, SeriesData, load_data
from tfa.models import UnknownModelError
from tfa.runtime import Runtime
from tfa.store import ModelNotFound


def test_forecast_auto_pulls_and_returns_payload(runtime: Runtime, csv_path: Path):
    result = runtime.forecast("theta", csv_path, horizon=6)
    assert result["model"] == "theta:latest"
    assert result["engine"] == "theta"
    assert result["target"] == "sales"
    assert result["horizon"] == 6
    assert len(result["forecast"]) == 6 == len(result["values"])
    assert result["pulled"] is True
    assert result["metrics"]["mase"] >= 0
    assert result["history"]["values"]
    assert result["freq"] == "MS"
    assert "forecast" in result
    assert runtime.store.exists("theta")


def test_forecast_saved_model_without_data(runtime: Runtime, csv_path: Path):
    trained = runtime.train("theta", csv_path, horizon=6)
    manifest = trained["manifest"]
    assert manifest["data"]["source"] == str(csv_path)
    source = manifest["data"]["source"]
    result = runtime.forecast("theta", source, horizon=3)
    assert len(result["values"]) == 3


def test_forecast_params_override_and_no_eval(runtime: Runtime, csv_path: Path):
    result = runtime.forecast(
        "holt_winters",
        csv_path,
        horizon=4,
        params={"seasonality": 12, "seasonal": "mul"},
        evaluate_=False,
        include_history=False,
    )
    assert result["metrics"] == {}
    assert "history" not in result
    assert result["engine_info"]["params"]["seasonal"] == "mul"


def test_forecast_multiple_targets(runtime: Runtime, tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=48, freq="MS"),
            "sales": np.linspace(10, 30, 48),
            "orders": np.linspace(5, 20, 48),
        }
    )
    path = tmp_path / "two.csv"
    frame.to_csv(path, index=False)
    result = runtime.forecast("theta", path, target="all", horizon=3, evaluate_=False)
    assert result["targets"] == ["sales", "orders"]
    assert len(result["results"]) == 2
    assert all(len(item["values"]) == 3 for item in result["results"])


def test_stale_manifest_target_falls_back_to_data_columns(
    runtime: Runtime, csv_path: Path, tmp_path: Path
):
    runtime.train("theta", csv_path, target="sales", horizon=3)
    market = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=40, freq="h"),
            "price": np.linspace(0.2, 0.8, 40),
        }
    )
    path = tmp_path / "market.csv"
    market.to_csv(path, index=False)
    result = runtime.forecast("theta", path, horizon=3, evaluate_=False)
    assert result["target"] == "price"
    assert len(result["values"]) == 3

    with pytest.raises(DataError):
        runtime.forecast("theta", path, target="passengers", horizon=3)


def test_forecast_from_values_payload(runtime: Runtime):
    result = runtime.forecast(
        "naive",
        {"values": [1, 2, 3, 4, 5, 6, 7, 8], "timestamps": list(range(8))},
        horizon=2,
        evaluate_=False,
    )
    assert result["values"] == [8.0, 8.0]
    assert result["freq"] is None


def test_market_multi_series_forecasts_each_candidate(runtime: Runtime):
    index = pd.date_range("2026-01-01", periods=40, freq="D")
    frame = pd.DataFrame(
        {
            "Alexandria Ocasio-Cortez": np.linspace(0.1, 0.3, 40),
            "Jon Ossoff": np.linspace(0.3, 0.2, 40),
            "Gavin Newsom": np.linspace(0.2, 0.15, 40),
        },
        index=index,
    )
    series = SeriesData(
        frame=frame,
        targets=list(frame.columns),
        freq="D",
        source="kalshi-event",
        meta={
            "market": {
                "provider": "kalshi",
                "multi_series": True,
                "series_kind": "candidate_probability",
                "candidate_count": 3,
            }
        },
    )
    result = runtime.forecast("naive", series, horizon=3, evaluate_=False)
    assert result["targets"] == list(frame.columns)
    assert [row["target"] for row in result["results"]] == list(frame.columns)
    assert all(len(row["history"]["values"]) == 40 for row in result["results"])
    assert all(len(row["forecast"]) == 3 for row in result["results"])
    assert all(row["market"]["multi_series"] for row in result["results"])


def test_train_persists_weights_and_metrics(runtime: Runtime, csv_path: Path):
    result = runtime.train(
        "holt_winters",
        csv_path,
        target="sales",
        horizon=12,
        holdout=0.25,
        save=True,
    )
    assert result["target"] == "sales"
    assert result["holdout"] == 24
    assert result["metrics"]["mase"] >= 0
    assert result["metrics"]["holdout"] == 24
    manifest = runtime.store.read_manifest("holt_winters")
    assert manifest["trained_at"]
    assert manifest["state_file"] == "weights.npz"
    assert manifest["horizon"] == 12
    assert manifest["data"]["rows"] == 96
    engine, _ = runtime.store.load_engine("holt_winters")
    assert engine.is_fitted
    assert np.all(np.isfinite(engine.predict(3).mean))


def test_train_holdout_integer_and_finetune(runtime: Runtime, csv_path: Path):
    runtime.train(
        "mlp", csv_path, horizon=6, holdout=6, epochs=4, params={"lags": 12, "hidden": "8"}
    )
    first = runtime.forecast("mlp", csv_path, horizon=3, evaluate_=False)
    result = runtime.train(
        "mlp",
        csv_path,
        horizon=3,
        holdout=3,
        epochs=3,
        params={"lags": 12, "hidden": "8"},
        from_scratch=False,
    )
    assert result["metrics"]["holdout"] == 3
    second = runtime.forecast("mlp", csv_path, horizon=3, evaluate_=False)
    assert first["values"] != second["values"]


def test_train_requires_single_target(runtime: Runtime, tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=24, freq="MS"),
            "a": np.arange(24.0),
            "b": np.arange(24.0),
        }
    )
    path = tmp_path / "two.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(DataError, match="single target"):
        runtime.train("theta", path, target="all")


def test_pull_builtin_and_adapter(runtime: Runtime):
    events = list(runtime.pull("holt_winters"))
    assert any(event.get("success") for event in events)
    assert runtime.store.exists("holt_winters")
    again = list(runtime.pull("holt_winters"))
    assert again[0]["status"] == "already present"

    adapter_events = list(runtime.pull("patchtst"))
    assert runtime.store.exists("patchtst")
    assert any(
        "neural" in str(event.get("warning", ""))
        or "neuralforecast" in str(event.get("status", ""))
        for event in adapter_events
    )


def test_pull_unknown(runtime: Runtime):
    with pytest.raises(UnknownModelError):
        list(runtime.pull("nope-not-real"))


def test_create_from_modelfile(runtime: Runtime, csv_path: Path, tmp_path: Path):
    modelfile = tmp_path / "recipe.Modelfile"
    modelfile.write_text(
        f"""
        FROM theta
        PARAM seasonality 12
        TARGET sales
        HORIZON 6
        FREQ MS
        TRAIN {csv_path.name}
        """,
        encoding="utf-8",
    )
    # recreate the data next to the Modelfile so the relative TRAIN resolves
    csv_path.replace(tmp_path / csv_path.name)
    result = runtime.create(
        "recipe",
        modelfile.read_text(),
        force=True,
        base_dir=str(tmp_path),
    )
    manifest = result["manifest"]
    assert manifest["name"] == "recipe:latest"
    assert manifest["engine"] == "theta"
    assert runtime.store.exists("recipe")
    assert runtime.store.read_manifest("recipe")["state_file"] == "weights.npz"
    assert (runtime.store.path_for("recipe") / "Modelfile").is_file()
    forecast = runtime.forecast("recipe", tmp_path / csv_path.name, horizon=3)
    assert len(forecast["values"]) == 3


def test_create_without_training_and_force(runtime: Runtime, tmp_path: Path):
    text = "FROM holt_winters\nPARAM seasonality 12\n"
    result = runtime.create("recipe2", text, train=False)
    assert result["manifest"]["engine"] == "holt_winters"
    assert runtime.store.read_manifest("recipe2")["state_file"] is None
    runtime.create("recipe2", text, train=False, force=True)
    assert runtime.store.read_manifest("recipe2")["state_file"] is None


def test_create_without_training_preserves_recipe_defaults(runtime: Runtime, csv_path: Path):
    text = "FROM theta\nTARGET sales\nHORIZON 7\nFREQ MS\nPARAM seasonality 12\n"
    runtime.create("recipe3", text, train=False)
    manifest = runtime.store.read_manifest("recipe3")
    assert manifest["target"] == "sales"
    assert manifest["horizon"] == 7
    assert manifest["freq"] == "MS"
    forecast = runtime.forecast("recipe3", csv_path, evaluate_=False)
    assert forecast["target"] == "sales"
    assert forecast["horizon"] == 7
    assert len(forecast["values"]) == 7
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.create("bad-horizon", "FROM theta\nHORIZON 100000\n", train=False)
    assert not runtime.store.exists("bad-horizon")


def test_create_unknown_base(runtime: Runtime):
    with pytest.raises(UnknownModelError):
        runtime.create("x", "FROM nope-not-real\n", train=False)


def test_create_failure_is_atomic_and_force_preserves_old(
    runtime: Runtime, csv_path: Path, tmp_path: Path
):
    with pytest.raises(DataError):
        runtime.create("bad", "FROM theta\nTRAIN /definitely/missing.csv\n")
    assert not runtime.store.exists("bad")

    runtime.train("theta", csv_path, horizon=3)
    before = runtime.store.read_manifest("theta")
    weights = runtime.store.path_for("theta") / "weights.npz"
    original = weights.read_bytes()
    with pytest.raises(DataError):
        runtime.create(
            "theta",
            "FROM theta\nTRAIN /definitely/missing.csv\n",
            force=True,
        )
    after = runtime.store.read_manifest("theta")
    assert after["trained_at"] == before["trained_at"]
    assert weights.read_bytes() == original


def test_create_rejects_non_finite_params(runtime: Runtime):
    for bad in (float("nan"), "nan", float("inf"), "inf", "Infinity"):
        with pytest.raises(RuntimeError, match="finite"):
            runtime.create("bad", "FROM theta\n", params={"alpha": bad}, train=False)
        assert not runtime.store.exists("bad")


def test_create_rejects_traversal_name_without_touching_store(runtime: Runtime, csv_path: Path):
    runtime.train("theta", csv_path, horizon=3)
    with pytest.raises(RuntimeError):
        runtime.create("theta:..", "FROM theta\n", force=True, train=False)
    with pytest.raises(RuntimeError):
        runtime.create("theta:.", "FROM theta\n", force=True, train=False)
    assert runtime.store.exists("theta")


def test_horizon_and_param_limits(runtime: Runtime, csv_path: Path):
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.forecast("theta", csv_path, horizon=0)
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.forecast("theta", csv_path, horizon=-2)
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.forecast("theta", csv_path, horizon=10001)
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.train("theta", csv_path, horizon=-3, save=False)
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.train("theta", csv_path, horizon=0, save=False)
    with pytest.raises(RuntimeError, match="changepoints"):
        runtime.forecast("prophet", csv_path, horizon=2, params={"changepoints": 500})
    with pytest.raises(RuntimeError, match="epochs"):
        runtime.train("mlp", csv_path, horizon=2, epochs=200000, save=False)
    with pytest.raises(RuntimeError, match="lr"):
        runtime.train("mlp", csv_path, horizon=2, lr=0.0, save=False)
    with pytest.raises(RuntimeError, match="epochs"):
        runtime.train("mlp", csv_path, horizon=2, epochs=0, save=False)
    for bad_params in ("x", [1], {"lags": 5000}, {"hidden": "2048"}, {"batch_size": 0}):
        with pytest.raises(RuntimeError):
            runtime.forecast("theta", csv_path, horizon=2, params=bad_params)


def test_forecast_rejects_non_finite_params(runtime: Runtime, csv_path: Path):
    with pytest.raises(RuntimeError, match="finite"):
        runtime.forecast("theta", csv_path, horizon=2, params={"alpha": float("inf")})


def test_forecast_adapter_save_does_not_persist_state(runtime: Runtime, csv_path: Path):
    runtime.forecast("chronos-2", csv_path, horizon=3, save=True)
    manifest = runtime.store.read_manifest("chronos-2")
    assert manifest["state_file"] is None
    assert not (runtime.store.path_for("chronos-2") / "weights.npz").exists()


def test_concurrent_create_rollback_does_not_delete_success(
    runtime: Runtime, csv_path: Path, monkeypatch
):
    import threading

    started = threading.Event()
    release = threading.Event()
    real_train = runtime.train
    calls = 0

    def controlled_train(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            release.wait(timeout=3)
            raise DataError("first create failed")
        return real_train(*args, **kwargs)

    monkeypatch.setattr(runtime, "train", controlled_train)
    recipe = f"FROM theta\nTARGET sales\nHORIZON 3\nTRAIN {csv_path}\n"
    errors: list[Exception] = []

    def first():
        try:
            runtime.create("race", recipe, force=True)
        except DataError:
            pass
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def second():
        try:
            runtime.create("race", recipe, force=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=first)
    t1.start()
    assert started.wait(timeout=2)
    t2 = threading.Thread(target=second)
    t2.start()
    time.sleep(0.1)
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert not errors
    assert runtime.store.exists("race")
    assert runtime.store.read_manifest("race")["state_file"] == "weights.npz"
    assert runtime.forecast("race", csv_path, horizon=2, evaluate_=False)["values"]


def test_validation_runs_before_auto_pull(runtime: Runtime, csv_path: Path):
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.forecast("theta", csv_path, horizon=0)
    assert not runtime.store.exists("theta")
    with pytest.raises(DataError):
        runtime.forecast("theta", csv_path, target="missing")
    assert not runtime.store.exists("theta")
    with pytest.raises(RuntimeError, match="epochs"):
        runtime.train("mlp", csv_path, horizon=2, epochs=200000, save=False)
    assert not runtime.store.exists("mlp")
    with pytest.raises(RuntimeError, match="holdout"):
        runtime.train("theta", csv_path, horizon=2, holdout=True, save=False)
    assert not runtime.store.exists("theta")


def test_strict_param_types_and_ranges(runtime: Runtime, csv_path: Path):
    for params in (
        {"lags": 2.5},
        {"lags": True},
        {"epochs": True},
        {"hidden": [4.5]},
        {"hidden": "8,8,8,8,8"},
        {"hidden": "1024"},
        {"seasonal_d": 2},
        {"horizon": 1e9},
        {"alpha": -1},
        {"p": 2.5},
        {"windows": 2.5},
        {"batch_size": True},
    ):
        with pytest.raises(RuntimeError):
            runtime.forecast("theta", csv_path, horizon=2, params=params)
    assert not runtime.store.exists("theta")


def test_create_does_not_hold_store_lock_while_training(
    runtime: Runtime, csv_path: Path, monkeypatch
):
    import threading

    runtime.train("theta", csv_path, horizon=2, save=True)
    entered = threading.Event()
    release = threading.Event()
    real_train = runtime.train

    def slow_train(*args, **kwargs):
        entered.set()
        release.wait(timeout=3)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(runtime, "train", slow_train)
    errors: list[Exception] = []

    def create_worker():
        try:
            runtime.create(
                "slow",
                f"FROM theta\nTARGET sales\nTRAIN {csv_path}\n",
                train=True,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=create_worker)
    thread.start()
    try:
        assert entered.wait(timeout=2)
        started = time.monotonic()
        loaded, _ = runtime.store.load_engine("theta")
        assert loaded.is_fitted
        assert time.monotonic() - started < 0.5
    finally:
        release.set()
        thread.join(timeout=5)
    assert not errors
    assert runtime.store.exists("slow")


def test_mixed_case_targets_resolve_canonically(runtime: Runtime, csv_path: Path):
    result = runtime.forecast("theta", csv_path, target="SALES", horizon=2)
    assert result["target"] == "sales"
    trained = runtime.train("theta", csv_path, target="SALES", horizon=2, save=False)
    assert trained["target"] == "sales"


def test_saved_target_used_when_data_is_supplied(runtime: Runtime, tmp_path: Path):
    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    runtime.train("theta", str(path), target="orders", horizon=3, save=True)
    result = runtime.forecast("theta", str(path), horizon=3, evaluate_=False)
    assert result["target"] == "orders"
    result = runtime.forecast("theta", str(path), target="SALES", horizon=3, evaluate_=False)
    assert result["target"] == "sales"


def test_persisted_market_series_does_not_bypass_saved_target(runtime: Runtime, monkeypatch):
    from types import SimpleNamespace

    from tfa import markets

    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=12, freq="D"), name="timestamp")

    def fake_fetch(source, **kwargs):
        frame = pd.DataFrame(
            {
                "price": np.linspace(0.4, 0.5, 12),
                "volume": np.linspace(1000, 2200, 12),
            },
            index=index,
        )
        meta = {"provider": "kalshi", "title": "Test", "series": kwargs.get("series", "price")}
        return SimpleNamespace(frame=frame, meta=meta, target=kwargs.get("series", "price"))

    monkeypatch.setattr(markets, "fetch", fake_fetch)
    source = "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-24dec31-t71"
    runtime.train("theta", source, target="volume", horizon=2, save=True)
    result = runtime.forecast("theta", source, horizon=2, evaluate_=False)
    assert result["target"] == "volume"
    assert all(value > 2000.0 for value in result["values"])


def test_multi_target_no_fit_rejected(runtime: Runtime, tmp_path: Path):
    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    runtime.train("theta", str(path), target="sales", horizon=2, save=True)
    with pytest.raises(RuntimeError, match="single target"):
        runtime.forecast(
            "theta",
            str(path),
            target="sales,orders",
            horizon=2,
            fit=False,
            evaluate_=False,
        )


def test_corrupt_custom_manifest_reported_by_resolve_and_show(runtime: Runtime):
    runtime.store.create("custom", "naive")
    manifest = runtime.store.path_for("custom") / "manifest.json"
    manifest.write_text("{broken", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt manifest"):
        runtime.resolve("custom")
    with pytest.raises(RuntimeError, match="corrupt manifest"):
        runtime.show("custom")
    assert runtime.delete("custom") == "custom:latest"


def test_nested_wrapper_target_precedence(runtime: Runtime):
    values = {
        "values": {
            "sales": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "orders": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
    }
    payload = {"source": {"source": values, "target": "sales,orders"}}
    result = runtime.forecast("theta", payload, horizon=2, evaluate_=False)
    assert result["targets"] == ["sales", "orders"]
    with pytest.raises(DataError, match="single target"):
        runtime.train("theta", payload, horizon=2, save=False)
    all_payload = {"source": {"source": values, "target": "all"}}
    all_result = runtime.forecast("theta", all_payload, horizon=2, evaluate_=False)
    assert all_result["targets"] == ["sales", "orders"]


def test_alias_market_override_beats_persisted(runtime: Runtime, monkeypatch):
    from types import SimpleNamespace

    from tfa import markets

    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=12, freq="D"), name="timestamp")
    calls: list[dict] = []

    def fake_fetch(source, **kwargs):
        calls.append(dict(kwargs))
        frame = pd.DataFrame({"price": np.linspace(0.2, 0.4, 12)}, index=index)
        meta = {"provider": "kalshi", "title": "Test", "series": kwargs.get("series", "price")}
        return SimpleNamespace(frame=frame, meta=meta, target=kwargs.get("series", "price"))

    monkeypatch.setattr(markets, "fetch", fake_fetch)
    source = "https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28"
    runtime.train(
        "theta",
        {"source": source, "market_candidates": "all"},
        target="price",
        horizon=2,
        save=True,
    )
    calls.clear()
    runtime.forecast(
        "theta",
        {"source": source, "market_candidates": 1},
        horizon=2,
        evaluate_=False,
    )
    assert calls and calls[-1]["candidates"] == 1


def test_records_payload_target_and_manifest_retry_fallbacks(
    runtime: Runtime, csv_path: Path, tmp_path: Path
):
    payload = {
        "records": [
            {"timestamp": f"2024-02-{i:02d}", "sales": float(i), "orders": float(i * 10)}
            for i in range(1, 13)
        ],
        "target": "orders",
    }
    result = runtime.forecast("theta", payload, horizon=2, evaluate_=False)
    assert result["target"] == "orders"

    runtime.train("theta", csv_path, horizon=2, target="sales", save=True)
    bad_time = tmp_path / "bad_time.csv"
    hourly_stamps = pd.date_range("2024-03-01", periods=24, freq="h")
    bad_time.write_text(
        "date,timestamp,sales\n"
        + "".join(
            f"not-a-date,{stamp:%Y-%m-%d %H:%M:%S},{100 + i}\n"
            for i, stamp in enumerate(hourly_stamps, start=1)
        ),
        encoding="utf-8",
    )
    recovered = runtime.forecast("theta", str(bad_time), horizon=2, evaluate_=False)
    assert recovered["target"] == "sales"
    assert recovered["freq"] == "h"

    empty_target = tmp_path / "empty_target.csv"
    empty_target.write_text(
        "date,sales,orders\n" + "".join(f"2024-04-{i:02d},,{100 + i}\n" for i in range(1, 25)),
        encoding="utf-8",
    )
    fallback = runtime.forecast("theta", str(empty_target), horizon=2, evaluate_=False)
    assert fallback["target"] == "orders"


def test_saved_freq_does_not_override_real_timestamps(runtime: Runtime, daily_csv: Path):
    runtime.train("theta", daily_csv, horizon=2, save=True)
    hourly = {
        "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "timestamps": [
            "2024-05-01T00:00:00",
            "2024-05-01T01:00:00",
            "2024-05-01T02:00:00",
            "2024-05-01T03:00:00",
            "2024-05-01T04:00:00",
            "2024-05-01T05:00:00",
        ],
    }
    result = runtime.forecast("theta", hourly, horizon=2, evaluate_=False)
    assert result["freq"] == "h"
    assert "2024-05-01T06:00:00" in str(result["forecast"][0]["timestamp"])
    plain = runtime.forecast(
        "theta", {"values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, horizon=2, evaluate_=False
    )
    assert plain["freq"] == "D"


def test_retrain_uses_manifest_seasonality(runtime: Runtime, csv_path: Path, monkeypatch):
    import tfa.runtime as runtime_module

    runtime.train("theta", csv_path, horizon=2, params={"seasonality": 12}, save=True)
    seasons: list[int] = []
    real_evaluate = runtime_module.evaluate

    def spy(y_train, y_true, y_pred, seasonality=1):
        seasons.append(int(seasonality))
        return real_evaluate(y_train, y_true, y_pred, seasonality)

    monkeypatch.setattr(runtime_module, "evaluate", spy)
    runtime.train("theta", csv_path, horizon=2, holdout=12, save=False)
    assert seasons and seasons[0] == 12


def test_forecast_and_train_validate_before_loading_data(runtime: Runtime, monkeypatch):
    import tfa.runtime as runtime_module

    calls: list[object] = []

    def fail_load(*args, **kwargs):
        calls.append(args)
        raise AssertionError("load_data should not be called")

    monkeypatch.setattr(runtime_module, "load_data", fail_load)
    with pytest.raises(RuntimeError, match="horizon"):
        runtime.forecast("theta", "anything", horizon=0)
    with pytest.raises(RuntimeError, match="params"):
        runtime.forecast("theta", "anything", params=["x"])
    with pytest.raises(RuntimeError, match="epochs"):
        runtime.train("theta", "anything", epochs=0)
    with pytest.raises(RuntimeError, match="holdout"):
        runtime.train("theta", "anything", holdout=-1)
    assert calls == []


def test_forecast_save_preserves_trained_at_when_not_fitting(
    runtime: Runtime, csv_path: Path, monkeypatch
):
    import tfa.runtime as runtime_module

    runtime.train("theta", csv_path, horizon=2, save=True)
    before = runtime.store.read_manifest("theta")["trained_at"]
    monkeypatch.setattr(runtime_module, "now_iso", lambda: "2099-01-01T00:00:00+00:00")
    runtime.forecast("theta", csv_path, horizon=2, fit=False, save=True, evaluate_=False)
    assert runtime.store.read_manifest("theta")["trained_at"] == before
    runtime.forecast("theta", csv_path, horizon=2, fit=True, save=True, evaluate_=False)
    assert runtime.store.read_manifest("theta")["trained_at"] == "2099-01-01T00:00:00+00:00"


def test_multi_series_saved_target_and_untrained_candidates(runtime: Runtime):
    index = pd.date_range("2026-01-01", periods=12, freq="D")
    frame = pd.DataFrame(
        {
            "Alexandria Ocasio-Cortez": np.linspace(0.18, 0.008, 12),
            "Jon Ossoff": np.linspace(0.15, 0.23, 12),
            "Gavin Newsom": np.linspace(0.2, 0.12, 12),
        },
        index=index,
    )
    series = SeriesData(
        frame=frame,
        targets=list(frame.columns),
        freq="D",
        source="kalshi-event",
        meta={
            "market": {
                "provider": "kalshi",
                "multi_series": True,
                "series_kind": "candidate_probability",
            }
        },
    )
    runtime.train("theta", series, target="Jon Ossoff", horizon=2, save=True)
    trained = runtime.forecast("theta", series, horizon=2, evaluate_=False)
    assert trained["target"] == "Jon Ossoff"
    runtime.store.create("fresh", "naive")
    untrained = runtime.forecast("fresh", series, horizon=2, evaluate_=False)
    assert untrained["targets"] == list(frame.columns)


def test_dict_payload_target_series_columns_are_data(runtime: Runtime):
    payload = {
        "date": [f"2024-02-{i:02d}" for i in range(1, 13)],
        "series": [float(i) for i in range(1, 13)],
        "target": [float(100 + i) for i in range(1, 13)],
    }
    result = runtime.forecast("theta", payload, horizon=2, evaluate_=False)
    assert result["target"] == "target"


def test_adapter_inference_does_not_overwrite_trained_horizon(runtime: Runtime, csv_path: Path):
    import pandas as pd

    from tfa.models.adapters import NeuralForecastEngine, OptionalBackendError

    class FakeNF:
        def predict(self):
            return pd.DataFrame(
                {"unique_id": [0] * 4, "ds": list(range(4)), "y": [1.0, 2.0, 3.0, 4.0]}
            )

    class FakeEngine(NeuralForecastEngine):
        def _fit(self, y):
            self.trained_horizon_ = int(self.params.get("horizon") or 24)
            self._fitted = True
            self.fitted_ = y.copy()
            self._nf = FakeNF()

    engine = FakeEngine(klass="PatchTST", horizon=4)
    engine._fit(np.arange(10, dtype=float))
    with pytest.raises(OptionalBackendError, match="trained for horizon 4"):
        engine.predict(5)

    runtime.store.create(
        "adapter",
        "patchtst",
        {"klass": "PatchTST", "horizon": 4},
        catalog="patchtst",
        backend="neuralforecast",
    )
    manifest = runtime.store.read_manifest("adapter")
    original_load = runtime.store.load_engine
    runtime.store.load_engine = lambda ref, params=None: (engine, manifest)
    try:
        with pytest.raises(OptionalBackendError, match="trained for horizon 4"):
            runtime.forecast("adapter", csv_path, horizon=5, fit=False, evaluate_=False)
        assert engine.params["horizon"] == 4
        result = runtime.forecast("adapter", csv_path, horizon=5, fit=True, evaluate_=False)
        assert len(result["values"]) == 5
        assert engine.params["horizon"] == 5
    finally:
        runtime.store.load_engine = original_load


def test_corrupt_manifest_case_insensitive_and_display_refs(runtime: Runtime):
    runtime.store.create("Custom", "naive")
    manifest = runtime.store.path_for("Custom") / "manifest.json"
    manifest.write_text("{broken", encoding="utf-8")
    for ref in ("custom", "CUSTOM"):
        with pytest.raises(RuntimeError, match="corrupt manifest"):
            runtime.resolve(ref)
        with pytest.raises(RuntimeError, match="corrupt manifest"):
            runtime.show(ref)
        with pytest.raises(RuntimeError, match="corrupt manifest"):
            runtime.store.load_engine(ref)
    assert runtime.delete("custom") == "Custom:latest"

    runtime.store.create("Custom2", "naive", display="My Model")
    manifest = runtime.store.path_for("Custom2") / "manifest.json"
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    raw["data"] = ["x"]
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt manifest"):
        runtime.resolve("My Model")
    assert runtime.delete("My Model") == "Custom2:latest"


def test_dict_payload_multi_and_all_targets(runtime: Runtime):
    payload = {
        "values": {
            "sales": [100, 101, 102, 103, 104, 105, 106, 107],
            "orders": [10, 12, 14, 16, 18, 20, 22, 24],
        },
        "timestamps": [f"2024-02-{i:02d}" for i in range(1, 9)],
        "target": "sales,orders",
    }
    result = runtime.forecast("theta", payload, horizon=2, evaluate_=False)
    assert result["targets"] == ["sales", "orders"]
    all_payload = {**payload, "target": "all"}
    all_result = runtime.forecast("theta", all_payload, horizon=2, evaluate_=False)
    assert all_result["targets"] == ["sales", "orders"]


def test_dict_payload_target_overrides_saved_manifest_target(runtime: Runtime, tmp_path: Path):
    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    runtime.train("theta", str(path), target="sales", horizon=2, save=True)
    payload = {
        "values": {
            "sales": [100, 101, 102, 103, 104, 105, 106, 107],
            "orders": [10, 12, 14, 16, 18, 20, 22, 24],
        },
        "timestamps": [f"2024-02-{i:02d}" for i in range(1, 9)],
        "target": "orders",
    }
    result = runtime.forecast("theta", payload, horizon=2, evaluate_=False)
    assert result["target"] == "orders"


def test_force_create_backup_failure_preserves_old_model(
    runtime: Runtime, csv_path: Path, tmp_path: Path, monkeypatch
):
    import tfa.runtime as runtime_module

    runtime.train("theta", csv_path, horizon=3)
    before = runtime.store.read_manifest("theta")
    weights = runtime.store.path_for("theta") / "weights.npz"
    original = weights.read_bytes()
    recipe = f"FROM theta\nTARGET sales\nTRAIN {csv_path}\n"
    with monkeypatch.context() as patch:
        patch.setattr(
            runtime_module.tempfile,
            "mkdtemp",
            lambda *a, **k: (_ for _ in ()).throw(OSError("no backup")),
        )
        with pytest.raises(OSError, match="no backup"):
            runtime.create("theta", recipe, force=True)
    assert runtime.store.read_manifest("theta")["trained_at"] == before["trained_at"]
    assert weights.read_bytes() == original

    real_replace = runtime_module.os.replace
    model_path = runtime.store.path_for("theta")

    def fail_backup(src, dst):
        if str(src) == str(model_path):
            raise OSError("move failed")
        return real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(runtime_module.os, "replace", fail_backup)
        with pytest.raises(OSError, match="move failed"):
            runtime.create("theta", recipe, force=True)
    assert runtime.store.read_manifest("theta")["trained_at"] == before["trained_at"]
    assert weights.read_bytes() == original


def test_market_training_persists_effective_ffill(runtime: Runtime):
    index = pd.date_range("2026-01-01", periods=12, freq="D")
    frame = pd.DataFrame({"price": np.linspace(0.2, 0.4, 12)}, index=index)
    frame.attrs["market"] = {"provider": "kalshi", "title": "Test", "series_kind": "price"}
    frame.attrs["target"] = "price"
    runtime.train("theta", frame, horizon=2, save=True)
    manifest = runtime.store.read_manifest("theta")
    assert manifest["data"]["fill"] == "ffill"


def test_perpetual_market_prices_are_not_clipped(runtime: Runtime):
    index = pd.date_range("2026-01-01", periods=12, freq="D")
    values = np.linspace(3.60, 3.75, 12)
    meta = {
        "provider": "kalshi",
        "market_type": "perpetual",
        "price_unit": "USD per contract",
        "series_kind": "price",
        "title": "Gold",
    }
    frame = pd.DataFrame({"price": values}, index=index)
    frame.attrs["market"] = meta
    frame.attrs["target"] = "price"
    series = load_data(frame)
    assert not any("effectively resolved" in warning for warning in series.warnings)
    result = runtime.forecast("naive", series, horizon=2, evaluate_=False)
    assert result["values"] == pytest.approx([values[-1], values[-1]])
    assert not any("effectively resolved" in warning for warning in result["warnings"])


def test_saved_target_hint_fallback_only_for_missing_column(runtime: Runtime, csv_path: Path):
    runtime.train("theta", csv_path, target="sales", horizon=2, save=True)
    non_numeric = runtime.store.root.parent / "non_numeric.csv"
    non_numeric.write_text(
        "date,sales,orders\n" + "".join(f"2024-02-{i:02d},abc,{100 + i}\n" for i in range(1, 13)),
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="not numeric"):
        runtime.forecast("theta", str(non_numeric), horizon=2, evaluate_=False)

    empty = runtime.store.root.parent / "empty_target.csv"
    empty.write_text(
        "date,sales,orders\n" + "".join(f"2024-02-{i:02d},,{100 + i}\n" for i in range(1, 13)),
        encoding="utf-8",
    )
    empty_result = runtime.forecast("theta", str(empty), horizon=2, evaluate_=False)
    assert empty_result["target"] == "orders"

    missing = runtime.store.root.parent / "missing_target.csv"
    missing.write_text(
        "date,orders\n" + "".join(f"2024-02-{i:02d},{100 + i}\n" for i in range(1, 13)),
        encoding="utf-8",
    )
    result = runtime.forecast("theta", str(missing), horizon=2, evaluate_=False)
    assert result["target"] == "orders"


def test_unselected_missing_column_does_not_block_target(runtime: Runtime):
    index = pd.date_range("2024-01-01", periods=12, freq="D")
    frame = pd.DataFrame(
        {
            "sales": np.arange(12, dtype=float) + 10.0,
            "other": [1.0] * 10 + [np.nan, np.nan],
        },
        index=index,
    )
    series = SeriesData(
        frame=frame,
        targets=["sales", "other"],
        freq="D",
        source="memory",
    )
    result = runtime.forecast("theta", series, target="sales", horizon=2, evaluate_=False)
    assert result["target"] == "sales"
    with pytest.raises(DataError, match="missing or non-finite"):
        runtime.forecast("theta", series, target="other", horizon=2, evaluate_=False)
    trained = runtime.train("theta", series, target="sales", horizon=2, save=False)
    assert trained["target"] == "sales"


def test_forecast_fill_none_rejects_missing_values(runtime: Runtime, tmp_path: Path):
    path = tmp_path / "missing.csv"
    path.write_text("date,sales\n2024-01-01,1\n2024-01-02,\n2024-01-03,3\n", encoding="utf-8")
    with pytest.raises(DataError, match="missing or non-finite"):
        runtime.forecast("naive", path, horizon=2, fill="none", evaluate_=False)


def test_show_and_inspect(runtime: Runtime, csv_path: Path):
    runtime.train("theta", csv_path, horizon=3)
    info = runtime.show("theta")
    assert info["manifest"]["name"] == "theta:latest"
    assert "_path" not in info["manifest"]
    assert "size" not in info["manifest"]
    assert info["engine"]["name"] == "theta"
    assert "modelfile" not in info
    inspected = runtime.inspect_data(csv_path)
    assert inspected["rows"] == 96
    assert inspected["targets"] == ["sales"]
    assert inspected["head"]


def test_copy_and_delete(runtime: Runtime, csv_path: Path):
    runtime.train("theta", csv_path, horizon=3)
    assert runtime.copy("theta", "copy") == "copy:latest"
    assert runtime.store.exists("copy")
    assert runtime.delete("theta") == "theta:latest"
    assert not runtime.store.exists("theta")
    with pytest.raises(ModelNotFound):
        runtime.delete("theta")


def test_sessions_lifecycle(runtime: Runtime):
    session = runtime.new_session("theta", "forecast", source="x.csv", horizon=3)
    assert len(runtime.ps()) == 1
    runtime.finish_session(session, status="done")
    assert runtime.ps()[0]["status"] == "done"
    with runtime.session("theta", "train") as context:
        context.touch(message="working")
    assert runtime.ps()[0]["status"] == "done"


def test_unknown_model_suggestions(runtime: Runtime):
    with pytest.raises(UnknownModelError, match="Did you mean"):
        runtime.forecast("theata", [1, 2, 3, 4, 5, 6, 7, 8])


def test_forecast_adapter_backend_error(runtime: Runtime, csv_path: Path):
    result = runtime.forecast("chronos-2", csv_path, horizon=3)
    assert result["backend"] == "hf"
    assert len(result["values"]) == 3
    assert all(np.isfinite(value) for value in result["values"])


def test_concurrent_auto_pull_resolve_and_pull(runtime: Runtime):
    import threading

    results: list[tuple[str, bool]] = []
    errors: list[Exception] = []

    def resolve_worker():
        try:
            manifest, pulled = runtime.resolve("theta")
            results.append((manifest["name"], pulled))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=resolve_worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors
    assert len(results) == 4
    assert all(name == "theta:latest" for name, _ in results)

    runtime.store.delete("theta")
    pull_errors: list[Exception] = []

    def pull_worker():
        try:
            list(runtime.pull("theta"))
        except Exception as exc:  # noqa: BLE001
            pull_errors.append(exc)

    threads = [threading.Thread(target=pull_worker) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not pull_errors
    assert runtime.store.exists("theta")


def test_non_string_resolve_and_corrupt_modelfile_show(runtime: Runtime, csv_path: Path):
    with pytest.raises(UnknownModelError):
        runtime.resolve(123)
    with pytest.raises(UnknownModelError):
        runtime.resolve(["theta"])
    runtime.train("theta", csv_path, horizon=2, save=True)
    (runtime.store.path_for("theta") / "Modelfile").write_bytes(b"\xff\xfe")
    info = runtime.show("theta")
    assert info["manifest"]["name"] == "theta:latest"
    assert info["engine"]["name"] == "theta"
    assert "modelfile" in info


def test_corrupt_manifest_can_be_deleted_and_resolve_reports_corruption(
    runtime: Runtime, csv_path: Path
):
    runtime.train("theta", csv_path, horizon=2, save=True)
    manifest = runtime.store.path_for("theta") / "manifest.json"
    manifest.write_bytes(b"\xff\xfe")
    with pytest.raises(RuntimeError, match="corrupt manifest"):
        runtime.resolve("theta")
    assert runtime.delete("theta") == "theta:latest"
    assert not runtime.store.exists("theta")

    runtime.train("theta", csv_path, horizon=2, save=True)
    manifest.write_text("{broken", encoding="utf-8")
    assert runtime.delete("theta") == "theta:latest"


def test_resolve_without_auto_pull(runtime: Runtime):
    with pytest.raises(ModelNotFound):
        runtime.resolve("theta", auto_pull=False)
    list(runtime.pull("theta"))
    manifest, pulled = runtime.resolve("theta", auto_pull=False)
    assert manifest["name"] == "theta:latest"
    assert pulled is False
