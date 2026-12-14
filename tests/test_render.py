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


def test_print_forecast_with_bars_and_spark():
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
        "history": {"values": [1, 2, 3]},
        "metrics": {"mase": 0.3},
        "warnings": ["test warning"],
    }
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=100)
    print_forecast(console, result, chart="both")
    output = buffer.getvalue()
    assert "theta:latest" in output
    assert "history" in output
    assert "▇" in output
    assert "test warning" in output
