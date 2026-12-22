"""Textual TUI for tfa — models, forecasts, training and the live loop."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from . import catalog
from .live import LiveOptions, LiveRunner
from .render import (
    human_number,
    line_chart,
    metrics_line,
    multi_series_chart,
)
from .runtime import Runtime


def _default_source() -> str:
    for candidate in (
        "examples/retail_daily.csv",
        "examples/web_traffic_hourly.csv",
        "examples/airline.csv",
    ):
        if Path(candidate).is_file():
            return candidate
    return ""


def _fmt_params(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number >= 1e9:
        return f"{number / 1e9:.1f}B"
    if number >= 1e6:
        return f"{number / 1e6:.1f}M"
    return f"{number:.0f}"


class TFAApp(App):
    CSS = """
    Screen { background: #0d1017; color: #e6edf3; }
    Header { background: #161b22; color: #e6edf3; }
    Footer { background: #161b22; color: #8b949e; }
    #sidebar { width: 38; border: round #30363d; padding: 1; }
    #sidebar-title { text-style: bold; color: #58a6ff; }
    #main { border: round #30363d; padding: 1; }
    #active-model { height: 1; padding: 0 0 1 0; color: #58a6ff; text-style: bold; }
    .row { height: 3; }
    Grid.form { grid-size: 2 2; grid-columns: 1fr 1fr; height: 6; }
    Input { border: tall #30363d; background: #0d1017; color: #e6edf3; }
    Input:focus { border: tall #58a6ff; }
    Button { margin: 0 1; }
    #forecast-summary { height: auto; padding: 1 0; color: #8b949e; }
    #forecast-scroll { height: 1fr; }
    DataTable { height: 1fr; }
    #chart { height: 20; padding: 0; }
    #live-chart { height: 18; padding: 0; }
    #live-hint { height: 1; color: #8b949e; }
    #forecast-table { height: 14; }
    #live-log { height: 12; border: round #30363d; }
    #catalog-filter { margin-bottom: 1; }
    TabbedContent { height: 1fr; }
    TabPane { padding: 1; }
    """

    BINDINGS = [
        ("q", "quit", "quit"),
        ("r", "run_forecast", "run"),
        ("t", "train_model", "train"),
        ("l", "toggle_live", "live"),
        ("ctrl+r", "refresh", "refresh"),
    ]

    def __init__(self, default_source: str | None = None, default_model: str | None = None):
        super().__init__()
        self.runtime = Runtime()
        self.default_source = default_source or _default_source()
        self.default_model = default_model or "auto"
        self.live_runner: LiveRunner | None = None
        self._catalog_models = []
        self._last_result: dict[str, Any] | None = None
        self.live_event: dict[str, Any] | None = None
        self._forecast_seq = 0
        self._train_seq = 0

    # -- layout ------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            with Vertical(id="sidebar"):
                yield Label("MODELS", id="sidebar-title")
                yield Static("active: none", id="active-model")
                yield DataTable(id="models", cursor_type="row", zebra_stripes=True)
                with Horizontal(classes="row"):
                    yield Button("refresh", id="refresh-models", variant="default")
                    yield Button("pull", id="pull-selected", variant="primary")
                yield Static("", id="status", classes="muted")
            with Vertical(id="main"), TabbedContent(initial="tab-forecast"):
                with TabPane("Forecast", id="tab-forecast"), VerticalScroll(id="forecast-scroll"):
                    with Grid(classes="form"):
                        yield Input(placeholder="data: CSV / JSON / URL", id="source")
                        yield Input(placeholder="model (theta, auto, chronos-2…)", id="model")
                        yield Input(placeholder="target column (optional)", id="target")
                        yield Input(placeholder="horizon", id="horizon")
                    with Horizontal(classes="row"):
                        yield Button("Run forecast", id="run", variant="primary")
                        yield Button("Train", id="train")
                    yield Static(id="forecast-summary")
                    yield Static(id="chart")
                    yield DataTable(id="forecast-table", zebra_stripes=True)
                with TabPane("Live", id="tab-live"):
                    with Grid(classes="form"):
                        yield Input(placeholder="growing file or URL", id="live-source")
                        yield Input(placeholder="poll seconds", id="live-interval")
                    with Horizontal(classes="row"):
                        yield Button("Start live", id="live-start", variant="success")
                        yield Button("Stop", id="live-stop", variant="error")
                    yield Static(
                        "uses the Forecast tab's model, target and horizon",
                        id="live-hint",
                        classes="muted",
                    )
                    yield Static(id="live-chart")
                    yield RichLog(id="live-log", markup=True, wrap=True, highlight=True)
                with TabPane("Catalog", id="tab-catalog"):
                    yield Input(placeholder="search models…", id="catalog-filter")
                    yield DataTable(id="catalog-table", cursor_type="row", zebra_stripes=True)
                with TabPane("Log", id="tab-log"):
                    yield RichLog(id="log", markup=True, wrap=True, highlight=True)
        yield Footer()

    def on_mount(self) -> None:
        models = self.query_one("#models", DataTable)
        models.add_columns("NAME", "ENGINE", "TARGET")
        catalog_table = self.query_one("#catalog-table", DataTable)
        catalog_table.add_columns("MODEL", "FAMILY", "BACKEND", "PARAMS")
        self.query_one("#source", Input).value = self.default_source
        self.query_one("#live-source", Input).value = self.default_source
        self.query_one("#model", Input).value = self.default_model
        self.query_one("#horizon", Input).value = "12"
        self.query_one("#live-interval", Input).value = "2"
        self._apply_layout()
        self._refresh_models()
        self._refresh_catalog()
        self.query_one("#source", Input).focus()

    def _apply_layout(self) -> None:
        """Size the chart and table panes to the terminal instead of guessing."""
        available = max(18, self.size.height - 13)
        table_height = max(8, min(18, int(available * 0.4)))
        chart_height = max(8, available - table_height)
        with contextlib.suppress(Exception):
            self.query_one("#chart", Static).styles.height = chart_height
            self.query_one("#forecast-table", DataTable).styles.height = table_height
            live_available = max(10, self.size.height - 16)
            live_chart_height = max(8, int(live_available * 0.6))
            self.query_one("#live-chart", Static).styles.height = live_chart_height
            self.query_one("#live-log", RichLog).styles.height = max(
                5, live_available - live_chart_height
            )

    # -- rendering ---------------------------------------------------------
    def _log(self, message: str | Text) -> None:
        with contextlib.suppress(Exception):
            self.query_one("#log", RichLog).write(message)

    def _live_log(self, message: str | Text) -> None:
        with contextlib.suppress(Exception):
            self.query_one("#live-log", RichLog).write(message)

    def _status(self, message: str) -> None:
        with contextlib.suppress(Exception):
            self.query_one("#status", Static).update(Text(message, style="dim"))

    def _set_active(
        self,
        model: str | None,
        mode: str = "",
        generation: int | None = None,
    ) -> None:
        text = Text()
        if not model:
            text.append("active: none", style="dim")
        else:
            text.append("active: ", style="dim")
            text.append(str(model), style="bold")
            if generation is not None:
                text.append(f"  gen {generation}", style="cyan")
            if mode:
                text.append(f"  [{mode}]", style="dim")
        with contextlib.suppress(Exception):
            self.query_one("#active-model", Static).update(text)

    def _refresh_models(self) -> None:
        table = self.query_one("#models", DataTable)
        table.clear()
        manifests = self.runtime.list()
        for manifest in manifests:
            table.add_row(
                str(manifest.get("name")),
                str(manifest.get("engine") or "—"),
                str(manifest.get("target") or "—"),
                key=str(manifest.get("name")),
            )
        self._status(f"{len(manifests)} local model(s)")

    def _refresh_catalog(self, query: str = "") -> None:
        table = self.query_one("#catalog-table", DataTable)
        table.clear()
        self._catalog_models = catalog.search(query)
        for entry in self._catalog_models:
            table.add_row(
                entry.label,
                entry.family,
                entry.backend,
                _fmt_params(entry.params_count),
                key=entry.id,
            )
        self._status(f"{len(self._catalog_models)} catalog model(s)")

    def _show_result(self, result: dict[str, Any]) -> None:
        self._last_result = result
        item = result["results"][0] if result.get("results") else result
        summary = Text()
        summary.append(str(item.get("model")), style="bold")
        summary.append(f"  target={item.get('target')}", style="cyan")
        summary.append(f"  {item.get('freq') or 'index'}", style="dim")
        data = item.get("data") or {}
        summary.append(
            f"  {data.get('rows', '?')} points · horizon {item.get('horizon')}", style="dim"
        )
        summary.append("\n")
        summary.append_text(metrics_line(item.get("metrics")))
        self.query_one("#forecast-summary", Static).update(summary)

        table = self.query_one("#forecast-table", DataTable)
        table.clear()
        if not table.columns:
            table.add_columns(
                "#", "timestamp", "forecast", "80% low", "80% high", "95% low", "95% high"
            )
        for i, record in enumerate((item.get("forecast") or [])[:24], start=1):
            table.add_row(
                str(i),
                str(record.get("timestamp")),
                human_number(record.get("value")),
                human_number(record.get("lower80")),
                human_number(record.get("upper80")),
                human_number(record.get("lower95")),
                human_number(record.get("upper95")),
            )
        results = result.get("results") or [item]
        self._render_result_chart(results)
        self.query_one("#model", Input).value = str(item.get("model"))

        self._set_active(str(item.get("model")), "forecast")
        self._log(
            Text(
                f"forecast {item.get('target')} +{item.get('horizon')} with {item.get('model')}",
                style="green",
            )
        )
        self._refresh_models()

    def _chart_size(self, widget_id: str = "#chart") -> tuple[int, int]:
        widget = self.query_one(widget_id, Static)
        width = widget.size.width if widget.size.width > 4 else self.size.width - 52
        height = widget.size.height if widget.size.height > 2 else 18
        return max(40, width - 1), max(10, height)

    def _fit_chart(self, render, width: int, height: int) -> str:
        """Shrink the plot until its rendered text fits the pane."""
        text = ""
        for _ in range(5):
            text = render(width, height)
            lines = text.count("\n") + 1 if text else 0
            if not lines or lines <= height + 2 or height <= 8:
                return text
            height -= max(1, lines - height - 2)
        return text

    def _render_result_chart(self, results: list[dict[str, Any]]) -> None:
        item = results[0]
        multi = len(results) > 1 and any(
            (row.get("market") or {}).get("multi_series") for row in results
        )
        width, height = self._chart_size()
        if multi:
            title = str(
                (item.get("market") or {}).get("event_title")
                or (item.get("market") or {}).get("title")
                or "probability forecast"
            )
            chart = self._fit_chart(
                lambda w, h: multi_series_chart(results, width=w, height=h, title=title),
                width,
                height,
            )
        else:
            chart = self._fit_chart(
                lambda w, h: line_chart(
                    item.get("history") or {},
                    item.get("forecast") or [],
                    width=w,
                    height=h,
                    title=str(item.get("target") or "forecast"),
                ),
                width,
                height,
            )
        self.query_one("#chart", Static).update(chart or "")

    def _render_live_chart(self, event: dict[str, Any]) -> None:
        width, height = self._chart_size("#live-chart")
        market_items = event.get("market_items") or []

        def render(w: int, h: int) -> str:
            if market_items:
                return multi_series_chart(
                    market_items,
                    width=w,
                    height=h,
                    title=str(
                        (event.get("market") or {}).get("event_title")
                        or (event.get("market") or {}).get("title")
                        or "probability forecast"
                    ),
                )
            return line_chart(
                event.get("history") or {},
                event.get("forecast") or [],
                width=w,
                height=h,
                title=str(event.get("target") or "forecast"),
            )

        chart = self._fit_chart(render, width, height)
        for widget_id in ("#chart", "#live-chart"):
            with contextlib.suppress(Exception):
                self.query_one(widget_id, Static).update(chart or "")

    def on_resize(self) -> None:
        self._apply_layout()
        if self.live_event is not None:
            self._render_live_chart(self.live_event)
        elif self._last_result is not None:
            results = self._last_result.get("results") or [self._last_result]
            self._render_result_chart(results)

    # -- events ------------------------------------------------------------
    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button.id
        if button == "run":
            self.action_run_forecast()
        elif button == "train":
            self.action_train_model()
        elif button == "refresh-models":
            self._refresh_models()
        elif button == "pull-selected":
            self._pull_selected()
        elif button == "live-start":
            self._start_live()
        elif button == "live-stop":
            self._stop_live()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "catalog-filter":
            self._refresh_catalog(event.value)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "models":
            row = event.data_table.get_row(event.row_key)
            if row:
                self.query_one("#model", Input).value = str(row[0])
        elif event.data_table.id == "catalog-table":
            entry = next(
                (item for item in self._catalog_models if item.id == str(event.row_key)),
                None,
            )
            if entry is not None:
                self.query_one("#model", Input).value = entry.id
                self._log(Text(f"selected {entry.label} ({entry.backend})", style="dim"))

    # -- actions -----------------------------------------------------------
    def action_refresh(self) -> None:
        self._refresh_models()
        self._refresh_catalog(self.query_one("#catalog-filter", Input).value)

    def _parse_horizon(self, text: str) -> int:
        value = int(str(text).strip() or "12")
        if value <= 0:
            raise ValueError("horizon must be a positive integer")
        return value

    def action_run_forecast(self) -> None:
        source = self.query_one("#source", Input).value.strip()
        model = self.query_one("#model", Input).value.strip() or "auto"
        target = self.query_one("#target", Input).value.strip() or None
        horizon = self.query_one("#horizon", Input).value.strip() or "12"
        self._forecast_seq += 1
        seq = self._forecast_seq
        self.query_one("#run", Button).disabled = True
        self._forecast_worker(seq, source, model, target, horizon)

    def _enable_button(self, button_id: str) -> None:
        with contextlib.suppress(Exception):
            self.query_one(f"#{button_id}", Button).disabled = False

    @work(thread=True, exclusive="forecast")
    def _forecast_worker(
        self, seq: int, source: str, model: str, target: str | None, horizon_text: str
    ) -> None:
        try:
            if not source:
                raise ValueError("choose a data source first")
            horizon = self._parse_horizon(horizon_text)
            result = self.runtime.forecast(
                model, source, target=target, horizon=horizon, evaluate_=True
            )
            if seq == self._forecast_seq:
                self.call_from_thread(self._show_result, result)
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            if seq == self._forecast_seq:
                self.call_from_thread(self._log, Text(f"error: {exc}", style="red"))
                self.call_from_thread(self._status, f"error: {exc}")
        finally:
            if seq == self._forecast_seq:
                self.call_from_thread(self._enable_button, "run")

    def action_train_model(self) -> None:
        source = self.query_one("#source", Input).value.strip()
        model = self.query_one("#model", Input).value.strip() or "auto"
        target = self.query_one("#target", Input).value.strip() or None
        try:
            horizon = self._parse_horizon(self.query_one("#horizon", Input).value.strip() or "12")
        except ValueError as exc:
            self._log(Text(f"error: {exc}", style="red"))
            return
        self._train_seq += 1
        seq = self._train_seq
        self.query_one("#train", Button).disabled = True
        self._train_worker(seq, source, model, target, horizon)

    @work(thread=True, exclusive="train")
    def _train_worker(
        self, seq: int, source: str, model: str, target: str | None, horizon: int
    ) -> None:
        try:
            if not source:
                raise ValueError("choose a data source first")
            self.call_from_thread(self._log, Text(f"training {model}…", style="yellow"))
            result = self.runtime.train(model, source, target=target, horizon=horizon, save=True)
            if seq != self._train_seq:
                return
            self.call_from_thread(
                self._log,
                Text(
                    f"trained {result.get('model')} on {result.get('train_rows')} rows",
                    style="green",
                ),
            )
            self.call_from_thread(self._set_active, str(result.get("model")), "trained")
            if result.get("metrics"):
                self.call_from_thread(
                    self._log, Text("  " + str(metrics_line(result["metrics"])), style="dim")
                )
            self.call_from_thread(self._refresh_models)
        except Exception as exc:  # noqa: BLE001
            if seq == self._train_seq:
                self.call_from_thread(self._log, Text(f"train error: {exc}", style="red"))
        finally:
            if seq == self._train_seq:
                self.call_from_thread(self._enable_button, "train")

    def _pull_selected(self) -> None:
        table = self.query_one("#catalog-table", DataTable)
        if table.cursor_row < 0 or table.cursor_row >= len(self._catalog_models):
            return
        entry = self._catalog_models[table.cursor_row]
        self._pull_worker(entry.id)

    @work(thread=True, exclusive="pull")
    def _pull_worker(self, model_id: str) -> None:
        try:
            for event in self.runtime.pull(model_id, force=False):
                status = event.get("status") or event.get("warning") or event.get("error")
                if status:
                    self.call_from_thread(self._log, Text(str(status), style="dim"))
            self.call_from_thread(self._refresh_models)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._log, Text(f"pull error: {exc}", style="red"))

    # -- live --------------------------------------------------------------
    def action_toggle_live(self) -> None:
        if self.live_runner is not None:
            self._stop_live()
        else:
            self._start_live()

    def _start_live(self) -> None:
        source = self.query_one("#live-source", Input).value.strip()
        if not source:
            self._live_log(Text("choose a live source first", style="red"))
            return
        try:
            interval = float(self.query_one("#live-interval", Input).value or "2")
        except ValueError:
            self._live_log(Text("interval must be a number", style="red"))
            return
        model = self.query_one("#model", Input).value.strip() or "auto"
        target = self.query_one("#target", Input).value.strip() or None
        try:
            horizon = self._parse_horizon(self.query_one("#horizon", Input).value.strip() or "12")
        except ValueError as exc:
            self._live_log(Text(f"error: {exc}", style="red"))
            return
        try:
            options = LiveOptions(
                model=model,
                source=source,
                target=target,
                horizon=horizon,
                interval=max(0.5, interval),
                retrain=True,
                save=True,
            )
        except (ValueError, RuntimeError, TypeError) as exc:
            self._live_log(Text(f"error: {exc}", style="red"))
            return
        if self.live_runner is not None:
            self.live_runner.stop()
            self.live_runner = None
        runner = LiveRunner(self.runtime, options)
        self.live_runner = runner
        self._set_active(model, "live", 0)
        self._live_log(Text(f"starting live on {source}…", style="yellow"))
        self._live_worker(runner)

    @work(thread=True, exclusive="live")
    def _live_worker(self, runner: LiveRunner) -> None:
        def callback(event: dict[str, Any]) -> None:
            if self.live_runner is runner:
                self.call_from_thread(self._on_live_event, event)

        try:
            runner.run(callback)
        except Exception as exc:  # noqa: BLE001
            if self.live_runner is runner:
                self.call_from_thread(self._live_log, Text(f"live error: {exc}", style="red"))
        finally:
            self.call_from_thread(self._live_finished, runner)

    def _on_live_event(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "forecast":
            self._set_active(
                str(event.get("model") or ""),
                "live",
                int(event.get("generation") or 0),
            )
            self.live_event = event
            self._render_live_chart(event)
            reason = event.get("reason")
            if reason == "initial":
                self._live_log(
                    Text(
                        f"initial forecast {event.get('target')} +{event.get('horizon')}",
                        style="green",
                    )
                )
                for record in (event.get("forecast") or [])[:5]:
                    self._live_log(
                        Text(
                            f"  {record['timestamp']}  {human_number(record['value'])}",
                            style="cyan",
                        )
                    )
            else:
                self._live_log(
                    Text(
                        f"{reason} #{event.get('updates')} (+{event.get('new_rows')})"
                        f"  gen {event.get('generation')}",
                        style="cyan",
                    )
                )
            metrics = event.get("metrics") or {}
            if metrics.get("n"):
                self._live_log(Text("  " + str(metrics_line(metrics)), style="dim"))
        elif kind == "feedback":
            self._live_log(
                Text(
                    f"scored {event.get('scored')} on {event.get('new_rows')} new row(s)",
                    style="green",
                )
            )
        elif kind == "training":
            self._live_log(Text("training in background…", style="yellow"))
        elif kind == "trained":
            self._set_active(
                str(event.get("model") or ""),
                "live",
                int(event.get("generation") or 0),
            )
            self._live_log(
                Text(
                    f"trained in {event.get('seconds')}s (generation {event.get('generation')})",
                    style="green",
                )
            )
            self._refresh_models()
        elif kind == "error":
            self._live_log(Text(f"error: {event.get('error')}", style="red"))
        elif kind == "stopped":
            self._live_log(Text("live stopped", style="dim"))

    def _live_finished(self, runner: LiveRunner | None = None) -> None:
        if runner is not None and self.live_runner is not None and self.live_runner is not runner:
            return
        self.live_runner = None
        self._set_active(None)

    def _stop_live(self) -> None:
        if self.live_runner is not None:
            self.live_runner.stop()
            self.live_runner = None
            self._live_log(Text("stopping…", style="dim"))

    def on_unmount(self) -> None:
        if self.live_runner is not None:
            self.live_runner.stop()


def run_tui(default_source: str | None = None, default_model: str | None = None) -> None:
    TFAApp(default_source=default_source, default_model=default_model).run()
