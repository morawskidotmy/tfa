from __future__ import annotations

from io import StringIO

from rich.console import Console

from tfa.render import (
    forecast_table,
    human_number,
    metrics_line,
    print_forecast,
    spark_panel,
    sparkline,
    termgraph_bars,
    termgraph_forecast,
)


def test_human_number():
    assert human_number(None) == "—"
    assert human_number(float("nan")) == "—"
    assert human_number(0.123456) == "0.1235"
    assert human_number(12.345) == "12.35"
    assert human_number(1234.5) == "1,234.5"


def test_sparkline_downsampling_and_flat():
    assert len(sparkline(range(100), width=20)) == 20
    assert len(sparkline([5, 5, 5])) == 3
    assert sparkline([]) == "·" * 8


def test_spark_panel_contains_labels():
    text = spark_panel([1, 2, 3], [4, 5])
    assert "history" in text.plain
    assert "forecast" in text.plain
    assert "range" in text.plain


def test_termgraph_bars_and_forecast():
    output = termgraph_bars([10, 20, 30], ["a", "b", "c"], width=20)
    assert "▇" in output
    assert "a:" in output
    assert "\x1b[" not in output
    assert termgraph_bars([1, 1, 1]) == ""
    assert termgraph_bars([-1, 2]) == ""
    assert termgraph_bars([1, 2], labels=["only-one"])  # labels are regenerated

    records = [
        {"timestamp": "2026-01-01T00:00:00", "value": 10.0},
        {"timestamp": "2026-01-02T00:00:00", "value": 12.5},
        {"timestamp": "2026-01-03T00:00:00", "value": 9.0},
    ]
    bars = termgraph_forecast(records, width=18)
    assert "Jan" in bars or "▇" in bars
    assert "10.00" in bars


def test_forecast_table_and_metrics():
    records = [
        {
            "timestamp": "2026-01-01",
            "value": 3.5,
            "lower80": 2.5,
            "upper80": 4.5,
            "lower95": 2.0,
            "upper95": 5.0,
        }
    ]
    table = forecast_table({"forecast": records})
    assert table.row_count == 1
    text = metrics_line({"mase": 0.5, "mae": 2.0, "smape": 3.0})
    assert "MASE 0.5" in text.plain
    assert "sMAPE 3%" in text.plain
    assert "no holdout metrics" in metrics_line({}).plain


def test_print_forecast_with_line_chart():
    result = {
        "model": "theta:latest",
        "target": "sales",
        "engine": "theta",
        "freq": "D",
        "horizon": 2,
        "data": {"rows": 10, "span": "x → y"},
        "forecast": [
            {"timestamp": "2026-01-01", "value": 3.5},
            {"timestamp": "2026-01-02", "value": 4.5},
        ],
        "values": [3.5, 4.5],
        "history": {
            "timestamps": ["2025-12-28", "2025-12-29", "2025-12-30"],
            "values": [1.0, 2.0, 3.0],
        },
        "metrics": {"mase": 0.3},
        "warnings": ["test warning"],
    }
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=100)
    print_forecast(console, result, chart="line")
    output = buffer.getvalue()
    assert "theta:latest" in output
    assert "history" in output
    assert "forecast" in output
    assert "test warning" in output
    # termgraph bars remain available on request
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=100)
    print_forecast(console, {**result, "history": {"values": [1, 2, 3]}}, chart="bars")
    assert "▇" in buffer.getvalue()
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=100)
    print_forecast(console, result, chart="both")
    combined = buffer.getvalue()
    assert "▇" in combined
    assert "history" in combined and "forecast" in combined


def test_line_chart_tolerates_null_history_values():
    from tfa.render import line_chart

    rendered = line_chart(
        {
            "timestamps": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "values": [1.0, None, 3.0, "bad"],
        },
        [{"timestamp": "2026-01-05", "value": 4.0}],
        width=60,
        height=12,
        title="nulls",
    )
    assert rendered
    assert "nulls" in rendered


def test_line_chart_has_readable_time_axis():
    from tfa.render import line_chart

    history = {
        "timestamps": [
            "2026-12-13T16:30:00Z",
            "2026-12-14T02:42:00Z",
            "2026-12-15T09:18:00Z",
            "2026-12-16T05:42:00Z",
        ],
        "values": [0.04, 0.09, 0.13, 0.11],
    }
    forecast = [{"timestamp": "2026-12-17T02:00:00Z", "value": 0.115}]
    chart = line_chart(history, forecast, width=80, height=12, title="probability")
    lines = chart.splitlines()
    assert "Dec 13 16:30 → Dec 17 02:00" in lines[1]
    # plotille's raw "13T16:30" day/time label must not leak into the axis
    assert "T16:" not in chart
    assert any("Dec" in line for line in lines)


def test_multi_series_chart_plots_every_series():
    from tfa.render import multi_series_chart

    items = [
        {
            "target": name,
            "history": {
                "timestamps": [
                    "2026-12-13T00:00:00Z",
                    "2026-12-14T00:00:00Z",
                    "2026-12-15T00:00:00Z",
                ],
                "values": [base, base + 0.01, base + 0.02],
            },
            "forecast": [{"timestamp": "2026-12-16T00:00:00Z", "value": base + 0.03}],
        }
        for name, base in (("Ossoff", 0.2), ("Newsom", 0.1))
    ]
    chart = multi_series_chart(items, width=80, height=14, title="nominees")
    assert "nominees" in chart
    assert "Ossoff" in chart
    assert "Newsom" in chart
    assert "Dec 13" in chart


def test_line_chart_falls_back_to_step_axis_without_timestamps():
    from tfa.render import line_chart

    chart = line_chart(
        {"timestamps": ["0", "1", "2", "3"], "values": [1.0, 2.0, 3.0, 4.0]},
        [{"timestamp": "4", "value": 5.0}],
        width=60,
        height=10,
    )
    assert chart
    assert "step 0 → 4" in chart
    assert "(step)" in chart


def test_line_chart_handles_mixed_axes():
    from tfa.render import line_chart

    chart = line_chart(
        {
            "timestamps": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "values": [1.0, 2.0, 3.0],
        },
        [{"timestamp": "4", "value": 4.0}],
        width=60,
        height=10,
    )
    assert chart
    assert "(step)" in chart


def test_multi_forecast_chart_modes():
    from tfa.render import _print_multi_forecast

    items = [
        {
            "model": "theta:latest",
            "engine": "theta",
            "target": name,
            "freq": "D",
            "horizon": 2,
            "market": {"multi_series": True, "event_title": "test event"},
            "history": {
                "values": [0.1, 0.2, 0.3],
                "timestamps": ["2026-01-01", "2026-01-02", "2026-01-03"],
            },
            "forecast": [
                {"timestamp": "2026-01-04", "value": 0.31},
                {"timestamp": "2026-01-05", "value": 0.32},
            ],
            "values": [0.31, 0.32],
        }
        for name in ("Alice", "Bob")
    ]
    for mode in ("line", "bars", "spark", "both", "none"):
        buffer = StringIO()
        console = Console(file=buffer, force_terminal=False, width=100)
        _print_multi_forecast(console, items, chart=mode, chart_width=60)
        output = buffer.getvalue()
        assert "test event" in output
        assert "Alice" in output
        assert "Bob" in output


def test_line_chart_labels_multi_year_spans_with_years():
    from tfa.render import line_chart

    chart = line_chart(
        {
            "timestamps": [
                "1949-01-01",
                "1950-01-01",
                "1951-01-01",
                "1952-01-01",
                "1953-01-01",
                "1954-01-01",
            ],
            "values": [100.0, 120.0, 140.0, 160.0, 180.0, 200.0],
        },
        [],
        width=80,
        height=10,
    )
    assert "Jan 01 1949 → Jan 01 1954" in chart.splitlines()[0]
    assert "1949" in chart
