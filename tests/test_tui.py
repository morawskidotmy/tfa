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
        bars = app.query_one("#bars", Static)
        assert "▇" in str(bars.content)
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
