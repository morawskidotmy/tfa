from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfa.data import DataError, SeriesData
from tfa.live import FeedbackTracker, LiveOptions, LiveRunner
from tfa.models.base import Forecast


def _frame(values, start="2026-01-01") -> pd.DataFrame:
    index = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({"sales": np.asarray(values, float)}, index=index)


def test_feedback_tracker_scores_and_accumulates():
    tracker = FeedbackTracker()
    history = _frame(np.arange(24, dtype=float))
    tracker.initialize(history, "sales")
    future = pd.date_range("2026-01-02", periods=3, freq="h")
    records = [
        {"value": 24.5, "lower80": 23.0, "upper80": 26.0, "lower95": 22.0, "upper95": 27.0},
        {"value": 25.5, "lower80": 24.0, "upper80": 27.0, "lower95": 23.0, "upper95": 28.0},
        {"value": 26.0, "lower80": 25.0, "upper80": 27.0, "lower95": 24.0, "upper95": 28.0},
    ]
    forecast = Forecast(mean=np.array([24.5, 25.5, 26.0]))
    tracker.register(future, forecast, records)
    assert len(tracker.pending) == 3

    extended = pd.concat([history, _frame([25.0, 26.0, 26.5], start="2026-01-02")], axis=0)
    event = tracker.score(extended, "sales")
    assert event is not None
    assert event["scored"] == 3
    assert event["new_rows"] == 3
    metrics = tracker.metrics()
    assert metrics["n"] == 3
    assert metrics["mae"] == pytest.approx((0.5 + 0.5 + 0.5) / 3, rel=1e-4)
    assert metrics["bias"] == pytest.approx(-0.5, rel=1e-4)
    assert metrics["coverage80"] == 1.0
    assert metrics["coverage95"] == 1.0


def test_feedback_tracker_partial_and_duplicate_scoring():
    tracker = FeedbackTracker()
    history = _frame(np.arange(10, dtype=float))
    tracker.initialize(history, "sales")
    future = pd.date_range("2026-01-01 10:00", periods=4, freq="h")
    records = [{"value": 10.0 + i} for i in range(4)]
    tracker.register(future, Forecast(mean=np.arange(10, 14, dtype=float)), records)

    partial = pd.concat([history, _frame([10.5, 11.5], start="2026-01-01 10:00")], axis=0)
    event = tracker.score(partial, "sales")
    assert event["scored"] == 2
    assert len(tracker.pending) == 2

    extended = pd.concat([partial, _frame([12.5, 13.5], start="2026-01-01 12:00")], axis=0)
    event = tracker.score(extended, "sales")
    assert event["scored"] == 2
    assert tracker.metrics()["n"] == 4
    assert tracker.score(extended, "sales") is None


def _write_live_csv(path: Path, rows: int = 48) -> None:
    index = pd.date_range("2026-01-01", periods=rows, freq="h")
    values = 100 + 0.4 * np.arange(rows) + 5 * np.sin(2 * np.pi * np.arange(rows) / 24)
    frame = pd.DataFrame({"timestamp": index, "sales": np.round(values, 3)})
    frame.to_csv(path, index=False)


def _append_rows(path: Path, count: int, delay: float = 0.25) -> threading.Thread:
    def worker():
        time.sleep(delay)
        for i in range(count):
            with path.open("a", encoding="utf-8") as handle:
                ts = pd.Timestamp("2026-01-04") + pd.Timedelta(hours=i)
                handle.write(f"{ts:%Y-%m-%d %H:%M:%S},{135 + i * 0.7:.3f}\n")
            time.sleep(delay)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread


def test_live_market_selects_highest_current_probability(runtime, tmp_path: Path):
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
                "candidate_count": 3,
            }
        },
    )
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source=series,
        interval=0.05,
        horizon=2,
        retrain=False,
        save=False,
        duration=0.15,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "Jon Ossoff"
    assert initial["history"]["values"][-1] == pytest.approx(0.23)


def test_live_explicit_target_overrides_market_leader(runtime):
    index = pd.date_range("2026-01-01", periods=8, freq="D")
    frame = pd.DataFrame(
        {
            "Alexandria Ocasio-Cortez": np.linspace(0.2, 0.01, 8),
            "Jon Ossoff": np.linspace(0.1, 0.25, 8),
        },
        index=index,
    )
    series = SeriesData(
        frame=frame,
        targets=list(frame.columns),
        freq="D",
        source="kalshi-event",
        meta={"market": {"multi_series": True, "series_kind": "candidate_probability"}},
    )
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source=series,
        target="Alexandria Ocasio-Cortez",
        interval=0.05,
        horizon=2,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "Alexandria Ocasio-Cortez"
    # every candidate is charted, not just the target the engine scores
    items = initial["market_items"]
    assert [item["target"] for item in items] == list(frame.columns)
    assert all(item["forecast"] for item in items)
    assert all(0.0 <= item["values"][-1] <= 1.0 for item in items)


def test_live_runner_feedback_training_and_persistence(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path, 72)
    _append_rows(path, 4, delay=0.2)
    options = LiveOptions(
        model="theta",
        source=str(path),
        target="sales",
        horizon=4,
        interval=0.1,
        retrain=True,
        save=True,
        max_updates=2,
        train_timeout=20,
    )
    events: list[dict] = []
    runner = LiveRunner(runtime, options)
    runner.run(events.append)

    kinds = [event["event"] for event in events]
    assert kinds[0] == "forecast"
    assert "feedback" in kinds
    forecast_events = [event for event in events if event["event"] == "forecast"]
    assert forecast_events[0]["reason"] == "initial"
    assert any(event.get("reason") == "update" for event in forecast_events)
    update = next(event for event in forecast_events if event.get("reason") == "update")
    assert update["training"] is True
    assert update["values"] == forecast_events[0]["values"]
    assert "training" in kinds
    assert "trained" in kinds
    feedback = next(event for event in events if event["event"] == "feedback")
    assert feedback["scored"] >= 1
    assert feedback["metrics"]["n"] >= 1
    trained = next(event for event in events if event["event"] == "trained")
    assert trained["generation"] >= 1
    assert trained["seconds"] >= 0
    assert kinds[-1] == "stopped"
    manifest = runtime.store.read_manifest("theta")
    assert manifest["state_file"] == "weights.npz"
    assert manifest["data"]["rows"] >= 72
    assert manifest["metrics"]["n"] >= 1


def test_live_runner_old_weights_then_swap(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path, 60)
    _append_rows(path, 2, delay=0.15)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.1,
        retrain=False,
        save=False,
        max_updates=1,
    )
    events: list[dict] = []
    LiveRunner(runtime, options).run(events.append)
    assert not any(event["event"] == "training" for event in events)
    updates = [event for event in events if event.get("reason") == "update"]
    assert updates
    # The old weights serve the first forecast: no in-place absorption.
    assert updates[0]["training"] is False
    assert updates[0]["values"] == events[0]["values"]


def test_live_runner_trains_replacement_and_swaps(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path, 48)
    latest_value = 135.0
    append_thread = _append_rows(path, 1, delay=0.2)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.1,
        retrain=True,
        save=False,
        train_timeout=20,
    )
    events: list[dict] = []
    runner = LiveRunner(runtime, options)

    def callback(event: dict) -> None:
        events.append(event)
        if event.get("event") == "trained":
            runner.stop()

    runner.run(callback)
    append_thread.join(timeout=2)
    initial = next(event for event in events if event.get("reason") == "initial")
    update = next(event for event in events if event.get("reason") == "update")
    trained = next(event for event in events if event.get("event") == "trained")
    assert update["training"] is True
    assert update["generation"] == initial["generation"]
    assert update["values"] == initial["values"]
    assert trained["swapped"] is True
    assert trained["generation"] >= 1
    # The hot-swapped naive engine has seen the newly appended row.
    assert runner.engine.last_ == pytest.approx(latest_value)


def test_live_runner_initial_only_duration(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path)
    options = LiveOptions(
        model="mean",
        source=str(path),
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.4,
    )
    events: list[dict] = []
    LiveRunner(runtime, options).run(events.append)
    kinds = [event["event"] for event in events]
    assert kinds[0] == "forecast"
    assert "ready" in kinds
    assert kinds[-1] == "stopped"
    assert not any(event["event"] == "feedback" for event in events)


def test_live_runner_stop_cancels_debounced_training(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path, 48)
    append_thread = _append_rows(path, 2, delay=0.25)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.05,
        retrain=True,
        retrain_interval=5.0,
        save=False,
        max_updates=2,
        train_timeout=2.0,
    )
    events: list[dict] = []
    started = time.monotonic()
    LiveRunner(runtime, options).run(events.append)
    elapsed = time.monotonic() - started
    append_thread.join(timeout=2)
    assert elapsed < 1.5
    kinds = [event["event"] for event in events]
    assert kinds[-1] == "stopped"
    # The first update trains immediately; the second is still debouncing when
    # the run stops and must not train after ``stopped``.
    assert kinds.count("trained") == 1
    stopped_index = kinds.index("stopped")
    assert "training" not in kinds[stopped_index:]
    last_forecast = max(i for i, kind in enumerate(kinds) if kind == "forecast")
    assert "training" not in kinds[last_forecast + 1 : stopped_index]
    assert "trained" not in kinds[last_forecast + 1 : stopped_index]


def test_live_runner_retries_failed_load(runtime, tmp_path: Path, monkeypatch):
    import tfa.live as live_module

    path = tmp_path / "live.csv"
    _write_live_csv(path, 48)
    append_thread = _append_rows(path, 1, delay=0.1)
    real_load = live_module.load_data
    calls = 0

    def flaky_load(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise DataError("partial write")
        return real_load(*args, **kwargs)

    monkeypatch.setattr(live_module, "load_data", flaky_load)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.7,
    )
    events: list[dict] = []
    LiveRunner(runtime, options).run(events.append)
    append_thread.join(timeout=2)
    assert calls >= 3
    assert any(event.get("event") == "error" and event.get("stage") == "load" for event in events)
    assert any(event.get("reason") == "update" for event in events)


def test_live_runner_finishes_session_when_stopped_callback_raises(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    session = runtime.new_session("naive", "live", source=str(path))
    events: list[dict] = []

    def callback(event: dict) -> None:
        events.append(event)
        if event.get("event") == "stopped":
            raise RuntimeError("callback closed")

    runner = LiveRunner(runtime, options, session=session)
    with pytest.raises(RuntimeError, match="callback closed"):
        runner.run(callback)
    assert events[-1]["event"] == "stopped"
    assert runtime.ps()[0]["status"] == "stopped"


def test_live_runner_stop_during_fit_skips_trained(runtime, tmp_path: Path, monkeypatch):
    from tfa.models.baselines import NaiveEngine

    started = threading.Event()
    release = threading.Event()
    original = NaiveEngine.finetune

    def slow_finetune(self, y, **kwargs):
        started.set()
        release.wait(timeout=2)
        return original(self, y, **kwargs)

    monkeypatch.setattr(NaiveEngine, "finetune", slow_finetune)
    path = tmp_path / "live.csv"
    _write_live_csv(path, 48)
    append_thread = _append_rows(path, 1, delay=0.1)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.05,
        retrain=True,
        save=False,
        duration=2.0,
        train_timeout=5.0,
    )
    events: list[dict] = []
    runner = LiveRunner(runtime, options)

    def callback(event: dict) -> None:
        events.append(event)
        if event.get("event") == "training":
            runner.stop()

    def release_later():
        started.wait(timeout=2)
        time.sleep(0.2)
        release.set()

    helper = threading.Thread(target=release_later, daemon=True)
    helper.start()
    started_at = time.monotonic()
    runner.run(callback)
    elapsed = time.monotonic() - started_at
    release.set()
    append_thread.join(timeout=2)
    helper.join(timeout=2)
    assert elapsed < 1.5
    kinds = [event["event"] for event in events]
    assert kinds[-1] == "stopped"
    assert "trained" not in kinds


def test_live_runner_market_forecast_is_clipped_to_probability(runtime):
    index = pd.date_range("2026-01-01", periods=12, freq="D")
    values = np.linspace(0.1, 0.95, 12)
    frame = pd.DataFrame({"price": values}, index=index)
    series = SeriesData(
        frame=frame,
        targets=["price"],
        freq="D",
        source="kalshi-market",
        meta={"market": {"provider": "kalshi", "series_kind": "price"}},
    )
    events: list[dict] = []
    options = LiveOptions(
        model="drift",
        source=series,
        target="price",
        horizon=4,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.12,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(event for event in events if event.get("reason") == "initial")
    for record in initial["forecast"]:
        assert 0.0 <= record["value"] <= 1.0
        assert 0.0 <= record["lower95"] <= record["upper95"] <= 1.0


def test_live_tracker_ignores_non_finite_values():
    tracker = FeedbackTracker()
    history = _frame([1.0, 2.0, 3.0])
    tracker.initialize(history, "sales")
    future = pd.date_range("2026-01-01 03:00", periods=2, freq="h")
    records = [
        {"value": 3.5, "lower80": 3.0, "upper80": 4.0, "lower95": 2.5, "upper95": 4.5},
        {"value": 4.5, "lower80": 4.0, "upper80": 5.0, "lower95": 3.5, "upper95": 5.5},
    ]
    tracker.register(future, Forecast(mean=np.array([3.5, 4.5])), records)
    extended = pd.concat([history, _frame([np.nan, 4.0], start="2026-01-01 03:00")])
    event = tracker.score(extended, "sales")
    assert event is not None
    metrics = tracker.metrics()
    assert metrics["mae"] is not None and np.isfinite(metrics["mae"])
    assert np.isfinite(metrics["mase"])
    assert event["new_rows"] == 1


def test_live_options_reject_bad_values():
    for kwargs in (
        {"lr": "nan"},
        {"lr": 0.0},
        {"lr": 20.0},
        {"epochs": 200000},
        {"epochs": 0},
        {"epochs": "nan"},
        {"interval": "inf"},
        {"interval": 0},
        {"duration": "nan"},
        {"retrain_interval": -1},
        {"max_updates": -1},
        {"horizon": 0},
        {"freq": ["D"]},
        {"time_column": 5},
        {"market_limit": "abc"},
        {"market_candidates": "bad"},
        {"market_interval": "2h"},
        {"market_outcome": 5},
        {"target": ["x"]},
    ):
        with pytest.raises((ValueError, RuntimeError)):
            LiveOptions(model="naive", source="x.csv", **kwargs)


def test_live_market_explicit_target_keeps_all_candidates(runtime, monkeypatch):
    import tfa.live as live_module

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
                "candidate_count": 3,
            }
        },
    )
    seen_targets: list[object] = []

    def fake_load(source, **kwargs):
        seen_targets.append(kwargs.get("target"))
        return series

    monkeypatch.setattr(live_module, "load_data", fake_load)
    for requested, expected in (("Jon Ossoff", "Jon Ossoff"), ("price", "Jon Ossoff")):
        seen_targets.clear()
        events: list[dict] = []
        options = LiveOptions(
            model="naive",
            source="https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28",
            target=requested,
            interval=0.05,
            horizon=2,
            retrain=False,
            save=False,
            duration=0.12,
        )
        LiveRunner(runtime, options).run(events.append)
        assert seen_targets and all(target == "all" for target in seen_targets)
        initial = next(event for event in events if event.get("reason") == "initial")
        assert initial["target"] == expected
        assert len(initial["market_items"]) == 3


def test_live_single_market_explicit_series_target(runtime, monkeypatch):
    import tfa.live as live_module

    index = pd.date_range("2026-01-01", periods=12, freq="D")
    frame = pd.DataFrame(
        {
            "price": np.linspace(0.4, 0.5, 12),
            "volume": np.linspace(1000, 2200, 12),
        },
        index=index,
    )
    series = SeriesData(
        frame=frame,
        targets=["price", "volume"],
        freq="D",
        source="kalshi-market",
        meta={"market": {"provider": "kalshi", "series_kind": "price"}},
    )
    seen_targets: list[object] = []

    def fake_load(source, **kwargs):
        seen_targets.append(kwargs.get("target"))
        return series

    monkeypatch.setattr(live_module, "load_data", fake_load)
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source="https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-24dec31-t71",
        target="volume",
        interval=0.05,
        horizon=2,
        retrain=False,
        save=False,
        duration=0.12,
    )
    LiveRunner(runtime, options).run(events.append)
    assert seen_targets and all(target == "all" for target in seen_targets)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "volume"
    assert initial["values"] == pytest.approx([2200.0, 2200.0])


def test_live_runner_duration_does_not_overshoot_interval(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=5.0,
        retrain=False,
        save=False,
        duration=0.1,
    )
    events: list[dict] = []
    started = time.monotonic()
    LiveRunner(runtime, options).run(events.append)
    assert time.monotonic() - started < 1.0
    assert events[-1]["event"] == "stopped"


def test_live_perpetual_market_not_clipped(runtime):
    index = pd.date_range("2026-01-01", periods=12, freq="D")
    values = np.linspace(3.60, 3.75, 12)
    series = SeriesData(
        frame=pd.DataFrame({"price": values}, index=index),
        targets=["price"],
        freq="D",
        source="kalshi-perps",
        meta={
            "market": {
                "provider": "kalshi",
                "market_type": "perpetual",
                "price_unit": "USD per contract",
                "series_kind": "price",
            }
        },
    )
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source=series,
        target="price",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["values"] == pytest.approx([values[-1], values[-1]])


def test_live_trainer_sequence_dedupes_debounced_requests(runtime, monkeypatch):
    from tfa.models import build_engine

    index = pd.date_range("2026-01-01", periods=48, freq="h")
    frame = pd.DataFrame({"sales": np.linspace(100, 130, 48)}, index=index)
    series = SeriesData(frame=frame, targets=["sales"], freq="h", source="memory")
    options = LiveOptions(
        model="naive",
        source=series,
        target="sales",
        horizon=2,
        interval=0.05,
        retrain=True,
        retrain_interval=0.2,
        save=False,
    )
    engine = build_engine("naive").fit(frame["sales"].to_numpy())
    runner = LiveRunner(runtime, options)
    runner._engine = engine
    runner._series = series
    runner._ref = "naive:latest"
    runner._target = "sales"
    runner._horizon = 2
    runner._manifest = {"name": "naive:latest"}
    events: list[dict] = []
    runner._callback = events.append
    runner._start_trainer()

    def request():
        with runner._state_lock:
            runner._train_requested += 1
            runner._train_event.set()

    def wait_for(predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return False

    try:
        request()
        assert wait_for(lambda: sum(e["event"] == "trained" for e in events) == 1)
        request()
        time.sleep(0.05)
        request()
        assert wait_for(lambda: sum(e["event"] == "trained" for e in events) == 2)
        time.sleep(0.3)
        assert sum(e["event"] == "training" for e in events) == 2
    finally:
        runner._stop_trainer()


def test_live_target_case_insensitive_and_all(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path, 30)
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="SALES",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    assert next(e for e in events if e.get("reason") == "initial")["target"] == "sales"

    events.clear()
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="all",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    assert next(e for e in events if e.get("reason") == "initial")["target"] == "sales"


def test_live_market_target_price_and_series_override(runtime):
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
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source=series,
        target="PRICE",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    assert next(e for e in events if e.get("reason") == "initial")["target"] == "Jon Ossoff"

    single_frame = pd.DataFrame(
        {
            "price": np.linspace(0.4, 0.5, 12),
            "volume": np.linspace(1000, 2200, 12),
        },
        index=index,
    )
    single = SeriesData(
        frame=single_frame,
        targets=["price", "volume"],
        freq="D",
        source="kalshi-market",
        meta={"market": {"provider": "kalshi", "series_kind": "price"}},
    )
    runtime.store.create("naive", "naive", target="price", force=True)
    events.clear()
    options = LiveOptions(
        model="naive",
        source=single,
        market_series="volume",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(e for e in events if e.get("reason") == "initial")
    assert initial["target"] == "volume"
    assert initial["values"] == pytest.approx([2200.0, 2200.0])


def test_live_runner_uses_saved_target_on_supplied_source(runtime, tmp_path: Path):
    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    runtime.train("theta", str(path), target="orders", horizon=2, save=True)
    events: list[dict] = []
    options = LiveOptions(
        model="theta",
        source=str(path),
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "orders"


def test_live_runner_survives_target_rename_and_missing_column(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path, 30)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.4,
    )
    events: list[dict] = []

    def callback(event: dict) -> None:
        events.append(event)
        if event.get("event") == "ready":
            frame = pd.read_csv(path)
            frame = frame.rename(columns={"sales": "SALES"})
            frame.to_csv(path, index=False)

    runner = LiveRunner(runtime, options)
    runner.run(callback)
    assert (
        any(event.get("event") == "error" and event.get("stage") == "load" for event in events)
        is False
    )
    updates = [
        e
        for e in events
        if e.get("event") == "forecast" and e.get("reason") in {"update", "revision"}
    ]
    assert updates and updates[-1]["target"] == "SALES"

    events.clear()

    def break_column(event: dict) -> None:
        events.append(event)
        if event.get("event") == "ready":
            frame = pd.read_csv(path)
            frame = frame.rename(columns={"SALES": "other"})
            frame.to_csv(path, index=False)

    runner = LiveRunner(runtime, options)
    runner.run(break_column)
    assert any(event.get("event") == "error" and event.get("stage") == "load" for event in events)
    assert events[-1]["event"] == "stopped"


def test_live_market_saved_target_precedes_leader(runtime):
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
    runtime.store.create("naive", "naive", target="Gavin Newsom", force=True)
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source=series,
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "Gavin Newsom"
    assert len(initial["market_items"]) == 3


def test_feedback_tracker_per_step_is_bounded():
    tracker = FeedbackTracker()
    history = _frame([float(i) for i in range(10)])
    tracker.initialize(history, "sales")
    frame = history
    start = pd.Timestamp("2026-01-01 10:00")
    for cycle in range(120):
        future = pd.date_range(start + pd.Timedelta(hours=cycle * 3), periods=3, freq="h")
        records = [
            {
                "value": float(10 + cycle + step),
                "lower80": 0.0,
                "upper80": 10000.0,
                "lower95": 0.0,
                "upper95": 10000.0,
            }
            for step in range(3)
        ]
        tracker.register(future, Forecast(mean=np.array([r["value"] for r in records])), records)
        extension = pd.DataFrame(
            {"sales": np.array([10.0 + cycle + step for step in range(3)])},
            index=future,
        )
        frame = pd.concat([frame, extension])
        tracker.score(frame, "sales")
    assert set(tracker.per_step) == {1, 2, 3}
    for bucket in tracker.per_step.values():
        assert isinstance(bucket, dict)
        assert set(bucket) == {"sum", "n"}
        assert bucket["n"] == 120
    metrics = tracker.metrics()
    assert metrics["n"] == 360
    assert metrics["per_step"]["1"]["n"] == 120


def test_live_nested_market_wrapper_keeps_candidates(runtime, monkeypatch):
    import tfa.live as live_module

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
    seen_targets: list[object] = []

    def fake_load(source, **kwargs):
        seen_targets.append(kwargs.get("target"))
        return series

    monkeypatch.setattr(live_module, "load_data", fake_load)
    url = "https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28"
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source={"source": {"source": url}},
        target="Jon Ossoff",
        interval=0.05,
        horizon=2,
        retrain=False,
        save=False,
        duration=0.12,
    )
    LiveRunner(runtime, options).run(events.append)
    assert seen_targets and all(target == "all" for target in seen_targets)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "Jon Ossoff"
    assert len(initial["market_items"]) == 3


def test_live_update_rejects_non_finite_target_without_forecast(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path, 30)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="sales",
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.4,
        fill="none",
    )
    events: list[dict] = []

    def callback(event: dict) -> None:
        events.append(event)
        if event.get("event") == "ready":
            with path.open("a", encoding="utf-8") as handle:
                handle.write("2026-01-02 06:00:00,\n")

    LiveRunner(runtime, options).run(callback)
    assert any(event.get("event") == "error" and event.get("stage") == "load" for event in events)
    forecast_events = [event for event in events if event.get("event") == "forecast"]
    assert len(forecast_events) == 1
    assert events[-1]["event"] == "stopped"


def test_live_records_payload_honors_target(runtime):
    payload = {
        "records": [
            {"timestamp": f"2024-02-{i:02d}", "sales": float(i), "orders": float(i * 10)}
            for i in range(1, 13)
        ],
        "target": "orders",
    }
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source=payload,
        horizon=2,
        interval=0.05,
        retrain=False,
        save=False,
        duration=0.1,
    )
    LiveRunner(runtime, options).run(events.append)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "orders"


def test_live_market_wrapper_payload_target_keeps_candidates(runtime, monkeypatch):
    import tfa.live as live_module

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
    seen_targets: list[object] = []

    def fake_load(source, **kwargs):
        seen_targets.append(kwargs.get("target"))
        return series

    monkeypatch.setattr(live_module, "load_data", fake_load)
    url = "https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28"
    events: list[dict] = []
    options = LiveOptions(
        model="naive",
        source={"source": url, "target": "Gavin Newsom"},
        interval=0.05,
        horizon=2,
        retrain=False,
        save=False,
        duration=0.12,
    )
    LiveRunner(runtime, options).run(events.append)
    assert seen_targets and all(target == "all" for target in seen_targets)
    initial = next(event for event in events if event.get("reason") == "initial")
    assert initial["target"] == "Gavin Newsom"
    assert len(initial["market_items"]) == 3


def test_live_runner_invalid_source(runtime, tmp_path: Path):
    options = LiveOptions(
        model="naive",
        source=str(tmp_path / "missing.csv"),
        horizon=2,
        interval=0.05,
        retrain=False,
    )
    events: list[dict] = []
    with pytest.raises(DataError):
        LiveRunner(runtime, options).run(events.append)
    assert any(event["event"] == "error" and event["stage"] == "run" for event in events)


def test_live_runner_validates_target(runtime, tmp_path: Path):
    path = tmp_path / "live.csv"
    _write_live_csv(path)
    options = LiveOptions(
        model="naive",
        source=str(path),
        target="wrong",
        horizon=2,
        interval=0.05,
        retrain=False,
    )
    events: list[dict] = []
    with pytest.raises(DataError):
        LiveRunner(runtime, options).run(events.append)
    assert any(event["event"] == "error" for event in events)
