from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import DataTable, Input, Static, TabbedContent

from tfa.tui import TFAApp

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
async def test_tui_boots_and_populates(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source=str(ROOT / "examples" / "airline.csv"), default_model="theta")
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        assert app.query_one("#run") is not None
        assert app.query_one("#models", DataTable) is not None
        catalog = app.query_one("#catalog-table", DataTable)
        assert catalog.row_count >= 70
        assert app.query_one("#source", Input).value.endswith("airline.csv")
        assert app.query_one("#model", Input).value == "theta"
        tabs = app.query_one(TabbedContent)
        assert tabs.active == "tab-forecast"


@pytest.mark.asyncio
async def test_tui_run_forecast(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source=str(ROOT / "examples" / "airline.csv"), default_model="theta")
    async with app.run_test(size=(140, 45)) as pilot:
        app.query_one("#horizon", Input).value = "3"
        await pilot.click("#run")
        table = app.query_one("#forecast-table", DataTable)
        for _ in range(80):
            await pilot.pause(0.1)
            if table.row_count == 3:
                break
        assert table.row_count == 3
        summary = app.query_one("#forecast-summary", Static)
        assert "theta" in str(summary.content)
        assert "target=passengers" in str(summary.content)
        chart = app.query_one("#chart", Static)
        assert "Legend" in str(chart.content) or "history" in str(chart.content)
        active = app.query_one("#active-model", Static)
        assert "theta:latest" in str(active.content)
        assert "gen 0" not in str(active.content)
        # model was auto-pulled into the isolated store
        assert (tmp_path / "home" / "models" / "theta" / "latest" / "manifest.json").is_file()


@pytest.mark.asyncio
async def test_tui_catalog_filter(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source="", default_model="auto")
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        box = app.query_one("#catalog-filter", Input)
        box.value = "chronos-3"
        await pilot.pause(0.2)
        table = app.query_one("#catalog-table", DataTable)
        assert table.row_count == 5


@pytest.mark.asyncio
async def test_tui_train_button(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source=str(ROOT / "examples" / "airline.csv"), default_model="theta")
    async with app.run_test(size=(140, 45)) as pilot:
        app.query_one("#horizon", Input).value = "3"
        await pilot.click("#train")
        models = app.query_one("#models", DataTable)
        for _ in range(100):
            await pilot.pause(0.1)
            if models.row_count:
                break
        assert models.row_count >= 1


@pytest.mark.asyncio
async def test_tui_pull_does_not_force_overwrite(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source="", default_model="auto")
    calls: list[tuple[str, bool]] = []

    def fake_pull(model_id: str, force: bool = False):
        calls.append((model_id, force))
        yield {"status": "already present", "model": model_id, "success": True}

    app.runtime.pull = fake_pull
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        table = app.query_one("#catalog-table", DataTable)
        table.move_cursor(row=0)
        app._pull_selected()
        for _ in range(30):
            await pilot.pause(0.05)
            if calls:
                break
    assert calls
    assert calls[0][1] is False


@pytest.mark.asyncio
async def test_tui_invalid_horizon_logs_instead_of_raising(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source=str(ROOT / "examples" / "airline.csv"), default_model="theta")
    async with app.run_test(size=(140, 45)) as pilot:
        app.query_one("#horizon", Input).value = "abc"
        app.action_train_model()
        await pilot.pause(0.1)
        app._start_live()
        await pilot.pause(0.1)
        assert app.live_runner is None
        app.query_one("#live-source", Input).value = str(ROOT / "examples" / "airline.csv")
        app.query_one("#horizon", Input).value = "99999"
        app._start_live()
        await pilot.pause(0.1)
        assert app.live_runner is None
        app.query_one("#horizon", Input).value = "3"
        app.query_one("#live-interval", Input).value = "inf"
        app._start_live()
        await pilot.pause(0.1)
        assert app.live_runner is None


@pytest.mark.asyncio
async def test_tui_live_finished_does_not_clear_new_runner(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source="", default_model="auto")
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        old = object()
        new = object()
        app.live_runner = new
        app._live_finished(old)
        assert app.live_runner is new
        app._live_finished(new)
        assert app.live_runner is None


@pytest.mark.asyncio
async def test_tui_start_live_stops_existing_runner(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source="", default_model="auto")
    stopped: list[bool] = []

    class FakeRunner:
        def __init__(self, *args, **kwargs):
            pass

        def stop(self):
            stopped.append(True)

        def run(self, callback):
            return None

    monkeypatch.setattr("tfa.tui.LiveRunner", FakeRunner)
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app.query_one("#live-source", Input).value = str(ROOT / "examples" / "airline.csv")
        app.query_one("#horizon", Input).value = "3"
        old = FakeRunner()
        app.live_runner = old
        app._start_live()
        await pilot.pause(0.2)
        assert stopped
        assert app.live_runner is None


def _live_event() -> dict:
    history = {
        "timestamps": [
            "2026-12-13T00:00:00Z",
            "2026-12-14T00:00:00Z",
            "2026-12-15T00:00:00Z",
        ],
        "values": [0.20, 0.21, 0.22],
    }
    return {
        "event": "forecast",
        "reason": "initial",
        "model": "theta:latest",
        "target": "Ossoff",
        "horizon": 2,
        "generation": 0,
        "market_items": [],
        "history": history,
        "forecast": [
            {"timestamp": "2026-12-16T00:00:00Z", "value": 0.23},
            {"timestamp": "2026-12-17T00:00:00Z", "value": 0.24},
        ],
    }


@pytest.mark.asyncio
async def test_tui_live_chart_updates_both_panes(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source="", default_model="theta")
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app._on_live_event(_live_event())
        await pilot.pause(0.2)
        live = str(app.query_one("#live-chart", Static).content)
        forecast = str(app.query_one("#chart", Static).content)
        assert "Legend" in live
        assert live == forecast
        assert app.live_event is not None


@pytest.mark.asyncio
async def test_tui_chart_resizes_with_terminal(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TFA_HOME", str(tmp_path / "home"))
    app = TFAApp(default_source=str(ROOT / "examples" / "airline.csv"), default_model="theta")
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        app._show_result(app.runtime.forecast("theta", str(ROOT / "examples" / "airline.csv")))
        await pilot.pause(0.2)
        chart = app.query_one("#chart", Static)
        wide = chart.size.width
        await pilot.resize_terminal(100, 32)
        await pilot.pause(0.3)
        assert chart.size.width < wide
        assert str(chart.content)
        # the chart must still fit the pane after re-rendering
        assert chart.size.height >= 8
