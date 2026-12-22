"""Rich terminal rendering helpers shared by the CLI and TUI."""

from __future__ import annotations

import contextlib
import io
import re
from typing import Any

import numpy as np
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

SPARK = "▁▂▃▄▅▆▇█"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def human_number(value: Any) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "—"
    if abs(number) >= 1000:
        return f"{number:,.1f}"
    if abs(number) >= 10:
        return f"{number:.2f}"
    return f"{number:.4g}"


def sparkline(values: Any, width: int = 64, levels: str = SPARK) -> str:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "·" * min(width, 8)
    if arr.size > width:
        edges = np.linspace(0, arr.size, width + 1).astype(int)
        arr = np.array(
            [np.mean(arr[edges[i] : max(edges[i] + 1, edges[i + 1])]) for i in range(width)]
        )
    low, high = float(np.min(arr)), float(np.max(arr))
    if high - low < 1e-12:
        return levels[len(levels) // 2] * arr.size
    scaled = (arr - low) / (high - low) * (len(levels) - 1)
    return "".join(levels[int(round(value))] for value in scaled)


def termgraph_bars(
    values: Any,
    labels: list[str] | None = None,
    *,
    width: int = 42,
    fmt: str = "{:.2f}",
    scale: float | None = None,
) -> str:
    """Render horizontal bars with the ``termgraph`` library.

    Returns an empty string when termgraph cannot draw the values (negative or
    constant data); callers then fall back to the unicode sparkline.
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or np.any(arr < 0) or float(np.max(arr) - np.min(arr)) < 1e-12:
        return ""
    try:
        from termgraph.termgraph import Args, BarChart, Data
    except ImportError:  # pragma: no cover - dependency is declared
        return ""
    if labels is None or len(labels) != arr.size:
        labels = [str(i + 1) for i in range(arr.size)]
    labels = [str(label)[:10] for label in labels]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buffer:
            BarChart(
                Data([[float(value)] for value in arr], labels),
                Args(
                    width=max(10, int(width)),
                    scale=scale,
                    format=fmt,
                    no_labels=False,
                    no_values=False,
                ),
            ).draw()
    except (ValueError, TypeError, ZeroDivisionError):
        return ""
    return _ANSI.sub("", buffer.getvalue()).strip("\n")


def _short_timestamp(value: Any, *, date_only: bool = False) -> str:
    text = str(value)
    try:
        import pandas as pd

        stamp = pd.Timestamp(text)
    except (ValueError, TypeError):
        return text[:10]
    if date_only:
        return stamp.strftime("%b %d")
    if stamp.hour or stamp.minute or stamp.second:
        return stamp.strftime("%d %H:%M")
    return stamp.strftime("%b %d")


def termgraph_forecast(records: list[dict[str, Any]], *, width: int = 42, limit: int = 0) -> str:
    if not records:
        return ""
    rows = records[:limit] if limit else records
    labels = [_short_timestamp(record.get("timestamp", "")) for record in rows]
    values = [record.get("value") for record in rows]
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    fmt = "{:.2f}"
    if finite and min(finite) >= 0 and max(finite) <= 1:
        fmt = "{:.2%}" if max(finite) < 0.2 else "{:.1%}"
    return termgraph_bars(values, labels, width=width, fmt=fmt)


PALETTE = (33, 39, 201, 46, 208, 129, 226, 51, 196, 99, 21, 160)


def _plot_datetime(value: Any):
    """Parse a timestamp to a naive UTC datetime for plotille."""
    try:
        import pandas as pd

        stamp = pd.Timestamp(str(value))
        if stamp is pd.NaT:
            return None
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert("UTC").tz_localize(None)
        return stamp.to_pydatetime()
    except (ValueError, TypeError):
        return None


def _plot_series(
    history: dict[str, Any] | None,
    forecast: list[dict[str, Any]] | None,
    *,
    max_points: int = 60,
) -> tuple[list[tuple[Any, float]], list[tuple[Any, float]]]:
    """Collect finite (x, value) points, evenly thinned.

    ``x`` is a datetime when the timestamps parse, otherwise the integer step so
    plain value-only series still get a chart.
    """
    history = history or {}
    stamps = [value for value in (history.get("timestamps") or [])]
    values: list[float] = []
    for value in history.get("values") or []:
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            values.append(float("nan"))
    hist: list[tuple[Any, float]] = []
    for index, (stamp, value) in enumerate(zip(stamps, values, strict=False)):
        if not np.isfinite(value):
            continue
        parsed = _plot_datetime(stamp)
        hist.append((parsed if parsed is not None else float(index), value))
    if len(hist) > max_points:
        step = max(1, len(hist) // max_points)
        hist = hist[::step]
    fut: list[tuple[Any, float]] = []
    for offset, record in enumerate(forecast or []):
        try:
            value = float(record.get("value"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        parsed = _plot_datetime(record.get("timestamp"))
        fut.append((parsed if parsed is not None else float(len(stamps) + offset), value))
    axes = [stamp for stamp, _ in (*hist, *fut)]
    numeric = any(isinstance(axis, (int, float)) for axis in axes)
    datetimes = any(hasattr(axis, "strftime") for axis in axes)
    if numeric and datetimes:
        # plotille refuses mixed axes; fall back to positions for both lines.
        hist = [(float(index), value) for index, (_, value) in enumerate(hist)]
        fut = [(float(len(hist) + index), value) for index, (_, value) in enumerate(fut)]
    return hist, fut


def _time_axis(points: list[tuple[Any, float]]) -> tuple[bool, str]:
    """Return ``(is_datetime, caption)`` for the points' x axis."""
    stamps = [stamp for stamp, _ in points if hasattr(stamp, "strftime")]
    if not stamps:
        xs = [float(stamp) for stamp, _ in points if isinstance(stamp, (int, float))]
        if not xs:
            return False, ""
        return False, f"step {min(xs):g} → {max(xs):g}"
    start, end = min(stamps), max(stamps)
    fmt = "%b %d %Y" if (end - start).days > 300 else "%b %d %H:%M"
    return True, f"{start.strftime(fmt)} → {end.strftime(fmt)}"


def _register_time_ticks(figure) -> None:
    """Teach plotille to label a datetime axis readably ("Dec 13", "16:30")."""
    seen: set[tuple[int, int, int]] = set()

    def formatter(value, chars: int, delta, left: bool = False) -> str:
        days = getattr(delta, "days", 0)
        seconds = getattr(delta, "total_seconds", lambda: 0.0)()
        if seconds <= 86400:
            text = value.strftime("%H:%M")
        elif days <= 10 and chars >= 13:
            text = value.strftime("%b %d %H:%M")
        elif days <= 10:
            key = (value.year, value.month, value.day)
            text = value.strftime("%b %d") if key not in seen else ""
            seen.add(key)
        elif days > 300:
            text = value.strftime("%b %Y") if chars < 10 else value.strftime("%Y-%m-%d")
        else:
            text = value.strftime("%b %d") if chars < 10 else value.strftime("%Y-%m-%d")
        return text.ljust(chars) if left else text.rjust(chars)

    from datetime import datetime

    figure.register_label_formatter(datetime, formatter)


def line_chart(
    history: dict[str, Any] | None,
    forecast: list[dict[str, Any]] | None = None,
    *,
    width: int = 80,
    height: int = 18,
    title: str | None = None,
    y_label: str = "value",
) -> str:
    """A braille line chart of history plus the forecast, with a readable time axis."""
    try:
        import plotille
    except ImportError:  # pragma: no cover - declared dependency
        return ""
    hist, fut = _plot_series(history, forecast)
    if len(hist) + len(fut) < 2:
        return ""
    hist_x = [stamp for stamp, _ in hist]
    hist_y = [value for _, value in hist]
    fut_x = [stamp for stamp, _ in fut]
    fut_y = [value for _, value in fut]
    if hist_x and fut_x:
        fut_x.insert(0, hist_x[-1])
        fut_y.insert(0, hist_y[-1])
    is_time, caption = _time_axis([*hist, *fut])
    figure = plotille.Figure()
    figure.width = max(30, width)
    figure.height = max(8, height)
    figure.color_mode = "byte"
    figure.x_label = "time" if is_time else "step"
    figure.y_label = y_label[:8]
    if is_time:
        _register_time_ticks(figure)
    if hist_y:
        figure.plot(hist_x, hist_y, label="history", lc=33)
    if fut_y:
        figure.plot(fut_x, fut_y, label="forecast", lc=201)
    combined = [value for value in (*hist_y, *fut_y) if np.isfinite(value)]
    if combined and min(combined) >= 0 and max(combined) <= 1:
        figure.set_y_limits(min_=0.0, max_=min(1.0, max(combined) * 1.15 + 0.01))
    try:
        rendered = figure.show(legend=True)
    except (ValueError, TypeError, ZeroDivisionError):
        return ""
    heading = f"{title}\n" if title else ""
    return (
        f"{heading}{caption}\n{rendered}".rstrip() if caption else f"{heading}{rendered}".rstrip()
    )


def multi_series_chart(
    items: list[dict[str, Any]],
    *,
    width: int = 88,
    height: int = 22,
    title: str | None = None,
    max_points: int = 40,
    show_forecast: bool = True,
) -> str:
    """Draw many histories plus their forecast tails as one dated line chart."""
    try:
        import plotille
    except ImportError:  # pragma: no cover - declared dependency
        return ""
    series: list[tuple[str, int, list[tuple[Any, float]], list[tuple[Any, float]]]] = []
    all_points: list[tuple[Any, float]] = []
    for index, item in enumerate(items):
        hist, fut = _plot_series(
            item.get("history"),
            item.get("forecast") if show_forecast else [],
            max_points=max_points,
        )
        if len(hist) < 2:
            continue
        label = str(item.get("target") or f"series {index + 1}")
        series.append((label, index, hist, fut))
        all_points.extend([*hist, *fut])
    if not series:
        return ""
    is_time, caption = _time_axis(all_points)
    figure = plotille.Figure()
    figure.width = max(40, width)
    figure.height = max(10, height)
    figure.color_mode = "byte"
    figure.x_label = "time" if is_time else "step"
    figure.y_label = "prob"
    if is_time:
        _register_time_ticks(figure)
    bounds: list[float] = []
    for label, index, hist, fut in series:
        xs = [stamp for stamp, _ in hist] + [stamp for stamp, _ in fut]
        ys = [value for _, value in hist] + [value for _, value in fut]
        color = PALETTE[index % len(PALETTE)]
        figure.plot(xs, ys, label=label, lc=color)
        bounds.extend(ys)
    if bounds and min(bounds) >= 0 and max(bounds) <= 1:
        figure.set_y_limits(min_=0.0, max_=min(1.0, max(bounds) * 1.15 + 0.01))
    try:
        rendered = figure.show(legend=True)
    except (ValueError, TypeError, ZeroDivisionError):
        return ""
    heading = f"{title}\n" if title else ""
    return (
        f"{heading}{caption}\n{rendered}".rstrip() if caption else f"{heading}{rendered}".rstrip()
    )


def termgraph_timeline(
    history: dict[str, Any] | None,
    forecast: list[dict[str, Any]] | None = None,
    *,
    width: int = 34,
    history_points: int = 16,
    title: str | None = None,
) -> str:
    """Render a compact, time-labelled bar timeline with the forecast appended."""
    history = history or {}
    timestamps = list(history.get("timestamps") or [])
    values = np.asarray(history.get("values") or [], dtype=float).reshape(-1)
    valid = np.isfinite(values)
    values = values[valid]
    timestamps = [stamp for stamp, keep in zip(timestamps, valid, strict=False) if keep]
    if values.size == 0:
        return ""

    date_only = str(history.get("freq") or "").upper() in {
        "D",
        "W",
        "MS",
        "ME",
        "QS",
        "QE",
        "YS",
        "YE",
    }
    try:
        import pandas as pd

        parsed = pd.to_datetime(timestamps, utc=True, errors="coerce")
        if len(parsed) > 1:
            diffs = np.diff(parsed.asi8) / 1e9
            diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
            date_only = date_only or bool(diffs.size and float(np.median(diffs)) >= 12 * 3600)
    except (ValueError, TypeError, AttributeError):
        pass

    if values.size > history_points:
        edges = np.linspace(0, values.size, history_points + 1).astype(int)
        reduced_values: list[float] = []
        reduced_stamps: list[Any] = []
        for i in range(history_points):
            lo, hi = edges[i], max(edges[i] + 1, edges[i + 1])
            reduced_values.append(float(np.mean(values[lo:hi])))
            reduced_stamps.append(
                timestamps[min(hi - 1, len(timestamps) - 1)] if timestamps else str(i)
            )
        values = np.asarray(reduced_values, dtype=float)
        timestamps = reduced_stamps

    labels = [_short_timestamp(stamp, date_only=date_only) for stamp in timestamps]
    forecast = forecast or []
    for i, record in enumerate(forecast):
        try:
            value = float(record.get("value"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values = np.append(values, value)
            labels.append(f"+{i + 1}")

    if values.size < 2 or float(np.max(values) - np.min(values)) < 1e-9:
        return ""
    is_probability = np.min(values) >= 0 and np.max(values) <= 1
    fmt = "{:.1%}" if is_probability else "{:.3g}"
    bars = termgraph_bars(
        values,
        labels,
        width=width,
        fmt=fmt,
        scale=0.01 if is_probability else None,
    )
    if not bars:
        return ""
    heading = f"{title} · history → forecast" if title else "history → forecast"
    return f"{heading}\n{bars}"


def _plot_date(value: Any) -> str:
    try:
        import pandas as pd

        stamp = pd.Timestamp(str(value))
        if stamp is pd.NaT:
            return str(value)
        return stamp.strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return str(value)[:10]


def multi_series_table(items: list[dict[str, Any]], horizon: int) -> Table:
    table = Table(box=box.SIMPLE_HEAD, pad_edge=False, show_edge=False, header_style="bold")
    table.add_column("candidate")
    table.add_column("now", justify="right")
    table.add_column(f"+{horizon}", justify="right", style="cyan")
    table.add_column("change", justify="right")
    for item in sorted(items, key=lambda row: row.get("latest") or 0, reverse=True):
        latest = item.get("latest")
        forecast = item.get("values") or []
        delta = item.get("delta")
        style = "green" if (delta or 0) > 0 else "red" if (delta or 0) < 0 else "dim"
        change = Text(f"{delta:+.3f}", style=style) if delta is not None else Text("—")
        table.add_row(
            str(item.get("target")),
            human_number(latest),
            human_number(forecast[-1] if forecast else None),
            change,
        )
    return table


def spark_panel(history: Any, forecast: Any, width: int = 56) -> Text:
    hist = np.asarray(history or [], dtype=float)
    fc = np.asarray(forecast or [], dtype=float)
    if hist.size > width:
        hist = hist[-width:]
    if fc.size > width:
        fc = fc[:width]
    text = Text()
    if hist.size:
        text.append("history ", style="dim")
        text.append(sparkline(hist, width=width), style="dim")
        text.append("  ")
    if fc.size:
        text.append("forecast ", style="bold cyan")
        text.append(sparkline(fc, width=width), style="bold cyan")
    if hist.size or fc.size:
        combined = np.concatenate([hist, fc])
        text.append(
            f"\nrange {human_number(np.nanmin(combined))} … {human_number(np.nanmax(combined))}",
            style="dim",
        )
    return text


def forecast_table(result: dict[str, Any], title: str | None = None, limit: int = 0) -> Table:
    records = result.get("forecast") or []
    table = Table(
        title=title,
        box=box.SIMPLE_HEAD,
        pad_edge=False,
        show_edge=False,
        header_style="bold",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("timestamp", overflow="fold")
    table.add_column("forecast", justify="right", style="bold cyan")
    table.add_column("80% interval", justify="right")
    table.add_column("95% interval", justify="right")
    rows = records[:limit] if limit else records
    for i, record in enumerate(rows, start=1):
        low80, high80 = record.get("lower80"), record.get("upper80")
        low95, high95 = record.get("lower95"), record.get("upper95")
        interval80 = (
            f"{human_number(low80)} … {human_number(high80)}"
            if low80 is not None and high80 is not None
            else "—"
        )
        interval95 = (
            f"{human_number(low95)} … {human_number(high95)}"
            if low95 is not None and high95 is not None
            else "—"
        )
        table.add_row(
            str(i),
            str(record.get("timestamp", "")),
            human_number(record.get("value")),
            interval80,
            interval95,
        )
    return table


def metrics_line(metrics: dict[str, Any] | None) -> Text:
    text = Text()
    if not metrics:
        return Text("no holdout metrics", style="dim")
    order = [
        ("mase", "MASE"),
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("smape", "sMAPE"),
        ("wape", "WAPE"),
        ("coverage80", "80% coverage"),
        ("coverage95", "95% coverage"),
    ]
    parts = []
    for key, label in order:
        value = metrics.get(key)
        if value is None:
            continue
        if key in {"smape", "wape"}:
            parts.append(f"{label} {human_number(value)}%")
        elif key.startswith("coverage"):
            parts.append(f"{label} {human_number(value * 100)}%")
        else:
            parts.append(f"{label} {human_number(value)}")
    text.append(" · ".join(parts) if parts else "no holdout metrics", style="dim")
    return text


def print_forecast(
    console: Console,
    result: dict[str, Any],
    *,
    chart: str = "both",
    chart_width: int = 42,
) -> None:
    results = result.get("results") if "results" in result else [result]
    multi = len(results) > 1 and any(
        (item.get("market") or {}).get("multi_series") for item in results
    )
    if multi:
        _print_multi_forecast(console, results, chart=chart, chart_width=chart_width)
        return
    for item in results:
        header = Text()
        header.append(str(item.get("model")), style="bold")
        header.append("  ")
        header.append(f"target={item.get('target')}", style="cyan")
        header.append(f"  engine={item.get('engine')}", style="dim")
        header.append(f"  {item.get('freq') or 'index'}", style="dim")
        data = item.get("data") or {}
        header.append(f"  {data.get('rows', '?')} points · {data.get('span', '')}", style="dim")
        table = forecast_table(item)
        blocks = [header, table]
        market = item.get("market") or {}
        if market.get("title"):
            blocks.append(
                Text(
                    f"market: {market['title']}"
                    + (f" ({market['status']})" if market.get("status") else ""),
                    style="dim",
                )
            )
        is_multi_market = bool(market.get("multi_series"))
        resolved = str(market.get("status") or "").lower() in {"closed", "resolved", "settled"}
        resolved = resolved or any(
            "effectively resolved" in warning for warning in item.get("warnings") or []
        )
        if is_multi_market and item.get("history") and not resolved:
            timeline = termgraph_timeline(
                item["history"],
                item.get("forecast") or [],
                width=max(24, chart_width),
                title=str(item.get("target") or "price"),
            )
            if timeline:
                blocks.append(Text(timeline))
        elif chart in {"line", "both"} and item.get("history") and not resolved:
            rendered = line_chart(
                item["history"],
                item.get("forecast") or [],
                width=max(50, chart_width),
                height=16,
                title=str(item.get("target") or "forecast"),
                y_label=str(item.get("target") or "value"),
            )
            if rendered:
                console.print(Text(rendered), soft_wrap=True)
        elif chart == "spark" and item.get("history") and not resolved:
            blocks.append(spark_panel(item["history"].get("values"), item.get("values"), width=56))
        if not is_multi_market and chart in {"bars", "both"} and not resolved:
            bars = termgraph_forecast(item.get("forecast") or [], width=chart_width)
            if bars:
                blocks.append(Text(bars))
            else:
                blocks.append(Text("chart unavailable for these values", style="dim"))
        elif chart in {"bars", "both"} and resolved:
            blocks.append(Text("chart omitted: market is closed/resolved", style="yellow"))
        blocks.append(metrics_line(item.get("metrics")))
        warnings = item.get("warnings") or []
        for warning in warnings:
            blocks.append(Text(f"note: {warning}", style="yellow"))
        console.print(Panel(Group(*blocks), box=box.ROUNDED, expand=False))


def _print_multi_forecast(
    console: Console,
    items: list[dict[str, Any]],
    *,
    chart: str,
    chart_width: int,
) -> None:
    first = items[0]
    market = first.get("market") or {}
    horizon = int(first.get("horizon") or 0)
    title = str(market.get("event_title") or market.get("title") or "probability forecast")
    header = Text()
    header.append(str(first.get("model")), style="bold")
    header.append(f"  {title}", style="cyan")
    header.append(f"  engine={first.get('engine')}", style="dim")
    header.append(f"  {first.get('freq') or 'index'}", style="dim")
    header.append(f"  {len(items)} contracts", style="dim")
    console.print(header)
    for warning in first.get("warnings") or []:
        console.print(Text(f"note: {warning}", style="yellow"))
    if chart in {"line", "both"}:
        terminal_width = getattr(console.size, "width", 100)
        rendered = multi_series_chart(
            items,
            width=max(40, min(terminal_width - 2, chart_width * 2)),
            height=min(40, max(18, len(items) + 13)),
            title=title,
        )
        if rendered:
            console.print(Text(rendered), soft_wrap=True)
        else:
            console.print(Text("chart unavailable for these series", style="yellow"))
    if chart in {"bars", "both"}:
        for item in items:
            timeline = termgraph_timeline(
                item.get("history"),
                item.get("forecast"),
                width=max(24, chart_width),
                title=str(item.get("target") or "price"),
            )
            if timeline:
                console.print(Text(timeline))
    elif chart == "spark":
        for item in items:
            console.print(
                Text(str(item.get("target") or "price"), style="bold")
                + Text("  ")
                + spark_panel(
                    (item.get("history") or {}).get("values"),
                    item.get("values"),
                    width=max(40, chart_width - 8),
                )
            )
    console.print(multi_series_table(items, horizon))


def print_train(console: Console, result: dict[str, Any]) -> None:
    header = Text()
    header.append(str(result.get("model")), style="bold")
    header.append(f"  target={result.get('target')}", style="cyan")
    header.append(
        f"  trained on {result.get('train_rows')} rows (holdout {result.get('holdout')})",
        style="dim",
    )
    blocks = [header, metrics_line(result.get("metrics"))]
    if result.get("forecast"):
        preview = {"forecast": result["forecast"][:5]}
        blocks.append(forecast_table(preview, "next values"))
    if result.get("params"):
        params = ", ".join(f"{k}={v}" for k, v in sorted(result["params"].items()))
        blocks.append(Text(f"params: {params}", style="dim"))
    for warning in result.get("warnings") or []:
        blocks.append(Text(f"note: {warning}", style="yellow"))
    console.print(Panel(Group(*blocks), title="trained", box=box.ROUNDED, expand=False))


def live_event(console: Console, event: dict[str, Any], *, verbose: bool = False) -> None:
    kind = event.get("event")
    metrics = event.get("metrics") or {}
    if kind == "forecast":
        reason = event.get("reason", "")
        prefix = {
            "initial": "initial forecast",
            "update": f"update #{event.get('updates')} (+{event.get('new_rows')} rows)",
            "revision": f"revision #{event.get('updates')}",
            "heartbeat": "heartbeat",
        }.get(reason, reason)
        text = Text()
        text.append("» ", style="cyan")
        text.append(prefix, style="bold")
        text.append(
            f"  {event.get('model')} · {event.get('target')} +{event.get('horizon')}"
            f"  gen {event.get('generation')}",
            style="dim",
        )
        if reason != "initial" and event.get("training"):
            text.append("  (old weights forecasting, replacement training)", style="yellow")
        console.print(text)
        records = event.get("forecast") or []
        market_items = event.get("market_items") or []
        if market_items:
            title = str(
                (event.get("market") or {}).get("event_title")
                or (event.get("market") or {}).get("title")
                or "probability forecast"
            )
            if reason == "initial" or verbose:
                terminal_width = getattr(console.size, "width", 100)
                chart = multi_series_chart(
                    market_items,
                    width=max(40, min(terminal_width - 2, 100)),
                    height=min(40, max(16, len(market_items) + 11)),
                    title=title,
                )
                if chart:
                    console.print(Text(chart), soft_wrap=True)
            if reason != "heartbeat":
                console.print(multi_series_table(market_items, int(event.get("horizon") or 0)))
        elif reason == "initial" or verbose:
            console.print(forecast_table({"forecast": records}, limit=5))
            if event.get("history"):
                chart = line_chart(
                    event["history"],
                    records,
                    width=max(50, getattr(console.size, "width", 100) - 20),
                    height=15,
                    title=str(event.get("target") or "forecast"),
                )
                if chart:
                    console.print(Text(chart), soft_wrap=True)
        else:
            bits = []
            for record in records[:3]:
                bits.append(
                    f"{record['timestamp']} → {human_number(record['value'])} "
                    f"[{human_number(record.get('lower80'))}…{human_number(record.get('upper80'))}]"
                )
            console.print(Text("   next: " + "   ".join(bits), style="cyan"))
        if metrics.get("n"):
            console.print(Text("   live: ", style="dim") + metrics_line(metrics))
    elif kind == "feedback":
        text = Text()
        text.append("✓ ", style="green")
        text.append(
            f"scored {event.get('scored')} prediction(s) on {event.get('new_rows')} new row(s)",
            style="green",
        )
        console.print(text)
        console.print(Text("   live: ", style="dim") + metrics_line(metrics))
        for point in (event.get("points") or [])[-3:]:
            console.print(
                Text(
                    f"   {point['timestamp']}  actual {human_number(point['actual'])}"
                    f"  predicted {human_number(point['predicted'])}"
                    f"  error {human_number(point['error'])}",
                    style="dim",
                )
            )
    elif kind == "training":
        console.print(
            Text(
                f"⚙ training in background: {event.get('rows')} rows, generation "
                f"{event.get('generation')}…",
                style="yellow",
            )
        )
    elif kind == "trained":
        text = Text()
        text.append("✔ trained", style="green")
        text.append(
            f" in {event.get('seconds')}s  generation {event.get('generation')}",
            style="dim",
        )
        if event.get("loss") is not None:
            text.append(f"  loss {human_number(event.get('loss'))}", style="dim")
        console.print(text)
        if metrics.get("n"):
            console.print(Text("   live: ", style="dim") + metrics_line(metrics))
    elif kind == "ready":
        console.print(
            Text(
                f"watching {event.get('model')} → {event.get('target')} (Ctrl-C to stop)",
                style="dim",
            )
        )
    elif kind == "stopped":
        console.print(
            Text(
                f"stopped · {event.get('updates')} update(s) · saved={event.get('saved')}",
                style="dim",
            )
        )
    elif kind == "error":
        console.print(Text(f"!! {event.get('stage')}: {event.get('error')}", style="red"))
    elif verbose:
        console.print(Text(str(event), style="dim"))
