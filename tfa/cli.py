"""``tfa`` command line interface — an Ollama-shaped UX for forecasting."""

from __future__ import annotations

import argparse
import ipaddress
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__, catalog, config, markets
from .client import Client, ClientError
from .data import DataError
from .jsonutil import dumps as json_dumps
from .live import LiveOptions, LiveRunner
from .models.base import ModelError
from .render import human_number, live_event, metrics_line, print_forecast, print_train
from .runtime import Runtime
from .server import make_server
from .store import ModelExists, ModelNotFound, StoreError

console = Console()
err_console = Console(stderr=True)

EXAMPLES = """examples:
  tfa run auto --data examples/airline.csv --horizon 12
  tfa train theta --data sales.csv --target sales --horizon 24 --save
  tfa pull holt_winters && tfa run holt_winters -d sales.csv
  tfa live theta --source live.csv --interval 5 --retrain
  tfa tui
  tfa serve --host 127.0.0.1 --port 11435

The default store is ~/.tfa (override with TFA_HOME). Point the CLI at a daemon
with --host or TFA_HOST; otherwise commands run in-process.
"""


# ---------------------------------------------------------------------------
# Argument parsing helpers
# ---------------------------------------------------------------------------
def _add_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="emit raw JSON output")


def _add_market_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--market-series",
        choices=["price", "volume", "open_interest"],
        help="Kalshi/Polymarket series to use as the target (default: price)",
    )
    parser.add_argument(
        "--market-limit",
        type=int,
        help="maximum most-recent market points to fetch (default: 1000)",
    )
    parser.add_argument(
        "--market-start",
        help="market history start (ISO date or epoch seconds)",
    )
    parser.add_argument(
        "--market-end",
        help="market history end (ISO date or epoch seconds)",
    )
    parser.add_argument(
        "--market-interval",
        choices=["auto", "1m", "1h", "1d"],
        help="market sampling interval (default: auto)",
    )
    parser.add_argument(
        "--market-outcome",
        help="Polymarket outcome: yes, no, index or label (default: yes)",
    )
    parser.add_argument(
        "--market-candidates",
        help="Kalshi event contracts to chart: an integer or 'all' (default: 3)",
    )


def _parse_candidates(value: Any) -> int | str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "all", "every", "*", "0"}:
        return "all"
    try:
        number = int(text)
    except ValueError:
        raise ValueError(
            f"--market-candidates must be an integer or 'all', not {value!r}"
        ) from None
    return max(1, number)


def _add_data_args(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    parser.add_argument(
        "-d",
        "--data",
        "--source",
        dest="data",
        required=required,
        help="CSV/TSV/JSON/JSONL/Parquet/Excel file, URL, inline CSV, or Kalshi/Polymarket URL",
    )
    parser.add_argument("-t", "--target", help="value column(s), comma separated, or 'all'")
    parser.add_argument("-n", "--horizon", type=int, help="forecast horizon (steps)")
    parser.add_argument("--freq", help="sampling frequency (e.g. h, D, MS, 5min)")
    parser.add_argument("--time-column", help="explicit timestamp column")
    parser.add_argument(
        "--fill",
        choices=["interpolate", "ffill", "drop", "zero", "none"],
        default=None,
        help="missing-value policy",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a model parameter (repeatable)",
    )
    _add_market_args(parser)


def _market_options(args: argparse.Namespace) -> dict[str, Any]:
    values = {
        "series": getattr(args, "market_series", None),
        "limit": getattr(args, "market_limit", None),
        "start": getattr(args, "market_start", None),
        "end": getattr(args, "market_end", None),
        "interval": getattr(args, "market_interval", None),
        "outcome": getattr(args, "market_outcome", None),
        "candidates": _parse_candidates(getattr(args, "market_candidates", None)),
    }
    return {key: value for key, value in values.items() if value is not None}


def _wrap_market(
    source: Any,
    args: argparse.Namespace,
    persisted: dict[str, Any] | None = None,
) -> Any:
    """Merge persisted and CLI market options into a Kalshi/Polymarket URL."""
    options = dict(persisted or {})
    options.update(_market_options(args))
    if not options:
        return source
    if not isinstance(source, str) or not markets.is_market_url(source):
        raise ValueError("--market-* options require a Kalshi or Polymarket URL")
    return {"source": source, **options}


def _market_source(source: Any, args: argparse.Namespace) -> Any:
    """Wrap a Kalshi/Polymarket URL with optional market flags for load_data."""
    return _wrap_market(source, args)


def _market_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    mapping = {
        "series": "market_series",
        "limit": "market_limit",
        "start": "market_start",
        "end": "market_end",
        "interval": "market_interval",
        "outcome": "market_outcome",
        "candidates": "market_candidates",
    }
    return {mapping[key]: value for key, value in _market_options(args).items()}


def _client_source(source: Any) -> Any:
    if not isinstance(source, str) or not source or source == "-":
        return source
    if (
        source.startswith(("http://", "https://"))
        or "\n" in source
        or source.lstrip().startswith(("{", "["))
        or markets.is_market_url(source)
    ):
        return source
    try:
        path = Path(source).expanduser()
        return str(path.resolve())
    except (OSError, RuntimeError, ValueError):
        return source


def _client_data(source: Any, args: argparse.Namespace) -> Any:
    if source is None:
        return None
    source = _client_source(source)
    wrapped = _market_source(source, args)
    return {"data": wrapped} if wrapped is not source else source


def parse_params(pairs: list[str]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"invalid --param {pair!r}; expected key=value")
        raw = raw.strip()
        lowered = raw.lower()
        if lowered in {"true", "false"}:
            value: Any = lowered == "true"
        elif lowered in {"none", "null"}:
            value = None
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    value = raw.strip("\"'")
                else:
                    if not math.isfinite(value):
                        raise ValueError(f"--param {key} must be a finite number")
        params[key] = value
    return params


def _json_print(payload: Any) -> None:
    sys.stdout.write(json_dumps(payload, indent=2) + "\n")


def _clean_manifest(manifest: dict[str, Any], *, keep_state: bool = False) -> dict[str, Any]:
    data = {k: v for k, v in manifest.items() if k != "_path"}
    if not keep_state:
        data.pop("state", None)
        data.pop("modelfile", None)
    return data


def _fmt_metrics(manifest: dict[str, Any]) -> str:
    metrics = manifest.get("metrics") or {}
    mase = metrics.get("mase")
    return human_number(mase) if mase is not None else "—"


def _fmt_date(value: Any) -> str:
    if not value:
        return "—"
    text = str(value)
    return text.replace("T", " ")[:19]


def _fmt_params(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number >= 1e9:
        return f"{number / 1e9:.1f}B"
    if number >= 1e6:
        return f"{number / 1e6:.1f}M"
    if number >= 1e3:
        return f"{number / 1e3:.0f}K"
    return f"{number:.0f}"


def _source_from_manifest(
    runtime: Runtime, model: str
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    manifest, _ = runtime.resolve(model)
    data = manifest.get("data") or {}
    source = data.get("source")
    if not source:
        raise ValueError(
            f"model {manifest.get('name')} has no saved data source; pass --data <file>"
        )
    defaults = {
        "target": data.get("target") or manifest.get("target"),
        "fill": data.get("fill") or manifest.get("fill"),
        "freq": data.get("freq") or manifest.get("freq"),
        "time_column": data.get("time_column") or manifest.get("time_column"),
    }
    market_options = dict(data.get("market_options") or {})
    return (
        source,
        {key: value for key, value in defaults.items() if value is not None},
        market_options,
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_run(args, client: Client | None, runtime: Runtime | None) -> int:
    params = parse_params(args.param)
    defaults: dict[str, Any] = {}
    if client is not None:
        data: Any = _client_data(args.data, args)
    else:
        assert runtime is not None
        if args.data is not None:
            data, persisted = args.data, None
        else:
            data, defaults, persisted = _source_from_manifest(runtime, args.model)
        data = _wrap_market(data, args, persisted)
    options = {
        "target": args.target
        if client is not None
        else (args.target or (None if args.market_series else defaults.get("target"))),
        "horizon": args.horizon,
        "params": params or None,
        "fit": not args.no_fit,
        "evaluate_": not args.no_eval,
        "save": args.save,
        "fill": args.fill if client is not None else (args.fill or defaults.get("fill")),
        "freq": args.freq if client is not None else (args.freq or defaults.get("freq")),
        "time_column": args.time_column
        if client is not None
        else (args.time_column or defaults.get("time_column")),
    }
    if client is not None:
        options.update(_market_kwargs(args))
        result = client.forecast(args.model, data, **options)
    else:
        assert runtime is not None
        result = runtime.forecast(args.model, data, **options)
    if args.json:
        _json_print(result)
    else:
        print_forecast(console, result, chart=args.chart)
    return 0


def cmd_train(args, client: Client | None, runtime: Runtime | None) -> int:
    params = parse_params(args.param)
    defaults: dict[str, Any] = {}
    if client is not None:
        data: Any = _client_data(args.data, args)
    else:
        assert runtime is not None
        if args.data is not None:
            data, persisted = args.data, None
        else:
            data, defaults, persisted = _source_from_manifest(runtime, args.model)
        data = _wrap_market(data, args, persisted)
    options = {
        "target": args.target
        if client is not None
        else (args.target or (None if args.market_series else defaults.get("target"))),
        "horizon": args.horizon,
        "params": params or None,
        "holdout": args.holdout,
        "epochs": args.epochs,
        "lr": args.lr,
        "fill": args.fill if client is not None else (args.fill or defaults.get("fill")),
        "freq": args.freq if client is not None else (args.freq or defaults.get("freq")),
        "time_column": args.time_column
        if client is not None
        else (args.time_column or defaults.get("time_column")),
        "save": not args.no_save,
        "from_scratch": not args.finetune,
    }
    if client is not None:
        options.update(_market_kwargs(args))
        result = client.train(args.model, data, **options)
    else:
        assert runtime is not None
        result = runtime.train(args.model, data, **options)
    if args.json:
        _json_print(result)
    else:
        print_train(console, result)
    return 0


def cmd_create(args, client: Client | None, runtime: Runtime | None) -> int:
    try:
        path = Path(args.file).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"invalid Modelfile path {args.file!r}: {exc}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Modelfile not found: {path}")
    text = path.read_text(encoding="utf-8")
    params = parse_params(args.param)
    if client is not None:
        for event in client.create(
            args.name,
            text,
            data=_client_source(args.data),
            target=args.target,
            horizon=args.horizon,
            params=params or None,
            force=args.force,
            train=not args.no_train,
            base_dir=str(path.parent),
        ):
            if args.json:
                sys.stdout.write(json_dumps(event) + "\n")
            else:
                _render_status(event)
    else:
        assert runtime is not None
        result = runtime.create(
            args.name,
            text,
            data=_client_source(args.data),
            target=args.target,
            horizon=args.horizon,
            params=params or None,
            force=args.force,
            train=not args.no_train,
            base_dir=str(path.parent),
        )
        if args.json:
            _json_print(
                {k: v for k, v in result.items() if k != "manifest"}
                | {"manifest": _clean_manifest(result.get("manifest") or {})}
            )
        else:
            manifest = result.get("manifest") or {}
            console.print(
                Text(f"created {manifest.get('name')}", style="green")
                + Text(f"  engine={manifest.get('engine')}", style="dim")
            )
            if result.get("metrics"):
                console.print(metrics_line(result["metrics"]))
    return 0


def cmd_pull(args, client: Client | None, runtime: Runtime | None) -> int:
    events = (
        client.pull(args.model, force=args.force)
        if client
        else runtime.pull(args.model, force=args.force)
    )
    assert events is not None
    for event in events:
        if args.json:
            sys.stdout.write(json_dumps(event) + "\n")
        else:
            _render_status(event)
    return 0


def _render_status(event: dict[str, Any]) -> None:
    status = event.get("status") or event.get("event") or ""
    model = event.get("model")
    line = Text()
    if event.get("error"):
        line.append("!! ", style="red")
        line.append(str(event["error"]), style="red")
    elif event.get("warning"):
        line.append("note ", style="yellow")
        line.append(str(event["warning"]), style="yellow")
    else:
        line.append("✓ ", style="green")
        line.append(str(status), style="bold")
    if model and status != "success":
        line.append(f"  {model}", style="dim")
    console.print(line)


def cmd_list(args, client: Client | None, runtime: Runtime | None) -> int:
    manifests = client.tags() if client else runtime.list()
    if args.json:
        _json_print([_clean_manifest(m) for m in manifests])
        return 0
    if not manifests:
        console.print(
            Text("no models yet — try `tfa pull theta` or `tfa run auto -d data.csv`", style="dim")
        )
        return 0
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    table.add_column("NAME", style="bold")
    table.add_column("ENGINE", style="cyan")
    table.add_column("SIZE", justify="right")
    table.add_column("MASE", justify="right")
    table.add_column("MODIFIED", style="dim")
    for manifest in manifests:
        details = manifest.get("details") or {}
        table.add_row(
            str(manifest.get("name")),
            str(manifest.get("engine") or details.get("parameter_size") or "—"),
            config.human_size(manifest.get("size") or 0),
            _fmt_metrics(manifest),
            _fmt_date(manifest.get("modified_at")),
        )
    console.print(table)
    return 0


def cmd_ps(args, client: Client | None, runtime: Runtime | None) -> int:
    sessions = client.ps() if client else runtime.ps()
    if args.json:
        _json_print(sessions)
        return 0
    if not sessions:
        console.print(Text("no running sessions", style="dim"))
        return 0
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    for column in ("ID", "MODEL", "MODE", "SOURCE", "STATUS", "UPDATES", "STARTED"):
        table.add_column(column)
    for session in sessions:
        table.add_row(
            str(session.get("id")),
            str(session.get("model")),
            str(session.get("mode")),
            str(session.get("source", ""))[:40],
            str(session.get("status")),
            str(session.get("updates", 0)),
            _fmt_date(session.get("started_at")),
        )
    console.print(table)
    return 0


def cmd_show(args, client: Client | None, runtime: Runtime | None) -> int:
    info = client.show(args.model) if client else runtime.show(args.model)
    if args.json:
        _json_print(info)
        return 0
    manifest = info.get("manifest") or {}
    rows = Table(box=box.SIMPLE_HEAD, show_header=False)
    rows.add_column(style="dim", width=14)
    rows.add_column()
    fields = [
        ("name", manifest.get("name")),
        ("engine", manifest.get("engine")),
        ("backend", manifest.get("backend")),
        ("catalog", manifest.get("catalog") or "—"),
        ("target", manifest.get("target") or "—"),
        ("horizon", manifest.get("horizon") or "—"),
        ("freq", manifest.get("freq") or "—"),
        ("trained_at", _fmt_date(manifest.get("trained_at"))),
        ("created_at", _fmt_date(manifest.get("created_at"))),
        ("params", ", ".join(f"{k}={v}" for k, v in (manifest.get("params") or {}).items()) or "—"),
    ]
    for key, value in fields:
        rows.add_row(key, str(value))
    data = manifest.get("data") or {}
    if data:
        rows.add_row(
            "data",
            f"{data.get('source', '—')} ({data.get('rows', '?')} rows, {data.get('span', '')})",
        )
    engine_info = info.get("engine") or {}
    if engine_info and "candidates" in engine_info:
        rows.add_row(
            "candidates",
            ", ".join(str(c) for c in engine_info.get("candidates") or []),
        )
    if engine_info.get("error"):
        rows.add_row("engine error", str(engine_info["error"]))
    blocks = [rows]
    if manifest.get("metrics"):
        blocks.append(metrics_line(manifest["metrics"]))
    console.print(
        Panel(Group(*blocks), title=str(manifest.get("name")), box=box.ROUNDED, expand=False)
    )
    if info.get("modelfile"):
        console.print(
            Panel(info["modelfile"].rstrip(), title="Modelfile", box=box.ROUNDED, expand=False)
        )
    return 0


def cmd_rm(args, client: Client | None, runtime: Runtime | None) -> int:
    if not args.yes:
        if not sys.stdin.isatty():
            raise ValueError("refusing to delete without --yes in a non-interactive session")
        answer = console.input(f"remove [bold]{args.model}[/]? [y/N] ")
        if answer.strip().lower() not in {"y", "yes"}:
            console.print(Text("cancelled", style="dim"))
            return 0
    result = (
        client.delete(args.model)
        if client
        else {"status": "deleted", "model": runtime.delete(args.model)}
    )
    console.print(Text(f"deleted {result.get('model')}", style="green"))
    return 0


def cmd_cp(args, client: Client | None, runtime: Runtime | None) -> int:
    result = (
        client.copy(args.source, args.destination)
        if client
        else {"model": runtime.copy(args.source, args.destination)}
    )
    console.print(Text(f"copied to {result.get('model') or args.destination}", style="green"))
    return 0


def cmd_catalog(args, client: Client | None, runtime: Runtime | None) -> int:
    if client is not None:
        models = client.catalog(args.search or "", args.family, args.backend, native=args.native)
    else:
        entries = catalog.search(args.search or "", args.family, args.backend)
        if args.native:
            entries = [entry for entry in entries if entry.backend == "builtin"]
        models = []
        for entry in entries:
            data = asdict(entry)
            data["label"] = entry.label
            data["runnable"] = entry.runnable
            models.append(data)
    if args.json:
        _json_print(models)
        return 0
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    table.add_column("NAME", style="bold")
    table.add_column("FAMILY", style="cyan")
    table.add_column("BACKEND", style="dim")
    table.add_column("PARAMS", justify="right")
    table.add_column("YEAR", justify="right")
    table.add_column("DESCRIPTION")
    for model in models:
        description = str(model.get("description") or "")
        if len(description) > 62:
            description = description[:59] + "…"
        table.add_row(
            str(model.get("label") or model.get("id")),
            str(model.get("family")),
            str(model.get("backend")),
            _fmt_params(model.get("params_count")),
            str(model.get("year") or "—"),
            description,
        )
    console.print(table)
    runnable = sum(1 for model in models if model.get("runnable"))
    console.print(
        Text(
            f"{len(models)} models · {runnable} runnable with the built-in numpy engine",
            style="dim",
        )
    )
    return 0


def cmd_data(args, client: Client | None, runtime: Runtime | None) -> int:
    options = {
        "target": args.target,
        "freq": args.freq,
        "time_column": args.time_column,
        "fill": args.fill if client is not None else (args.fill or "interpolate"),
    }
    wrapped = _market_source(args.data, args)
    info = (
        client.inspect(_client_data(args.data, args), **options)
        if client
        else runtime.inspect_data(wrapped, **options)
    )
    if args.json:
        _json_print(info)
        return 0
    rows = Table(box=box.SIMPLE_HEAD, show_header=False)
    rows.add_column(style="dim", width=14)
    rows.add_column()
    for key in ("source", "rows", "targets", "time_column", "freq", "span", "missing"):
        value = info.get(key)
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value)
        rows.add_row(key, str(value if value is not None else "—"))
    console.print(Panel(rows, title="data", box=box.ROUNDED, expand=False))
    head = info.get("head") or []
    if head:
        columns = list(head[0])
        table = Table(box=box.SIMPLE_HEAD, header_style="bold")
        for column in columns:
            table.add_column(str(column), overflow="fold")
        for row in head:
            table.add_row(
                *(
                    human_number(value) if isinstance(value, (int, float)) else str(value)
                    for value in row.values()
                )
            )
        console.print(table)
    for warning in info.get("warnings") or []:
        console.print(Text(f"note: {warning}", style="yellow"))
    return 0


def cmd_live(args, client: Client | None, runtime: Runtime | None) -> int:
    if args.json:
        render = lambda event: sys.stdout.write(json_dumps(event) + "\n")  # noqa: E731
    else:
        render = lambda event: live_event(console, event, verbose=args.verbose)  # noqa: E731

    wrapped = _market_source(args.data, args) if args.data is not None else None
    if client is not None:
        failed = False
        try:
            for event in client.live(
                args.model,
                _client_data(args.data, args),
                target=args.target,
                horizon=args.horizon,
                interval=args.interval,
                retrain=not args.no_retrain,
                retrain_interval=args.retrain_interval,
                epochs=args.epochs,
                lr=args.lr,
                fill=args.fill,
                freq=args.freq,
                time_column=args.time_column,
                save=not args.no_save,
                fit_initial=not args.no_fit_initial,
                emit=args.emit,
                max_updates=args.max_updates,
                duration=args.duration,
                **_market_kwargs(args),
            ):
                render(event)
                if event.get("event") == "error" and event.get("stage") == "run":
                    failed = True
        except KeyboardInterrupt:
            console.print(Text("stopped", style="dim"))
        return 1 if failed else 0

    assert runtime is not None
    defaults: dict[str, Any] = {}
    if wrapped is not None:
        source = wrapped
    else:
        source, defaults, persisted = _source_from_manifest(runtime, args.model)
        source = _wrap_market(source, args, persisted)
    options = LiveOptions(
        model=args.model,
        source=source,
        target=args.target or (None if args.market_series else defaults.get("target")),
        horizon=args.horizon,
        interval=args.interval,
        retrain=not args.no_retrain,
        retrain_interval=args.retrain_interval,
        epochs=args.epochs,
        lr=args.lr,
        fill=args.fill or defaults.get("fill"),
        freq=args.freq or defaults.get("freq"),
        time_column=args.time_column or defaults.get("time_column"),
        save=not args.no_save,
        fit_initial=not args.no_fit_initial,
        emit=args.emit,
        max_updates=args.max_updates,
        duration=args.duration,
        market_series=args.market_series,
        market_limit=args.market_limit,
        market_start=args.market_start,
        market_end=args.market_end,
        market_interval=args.market_interval,
        market_outcome=args.market_outcome,
        market_candidates=_parse_candidates(args.market_candidates),
    )
    runner = LiveRunner(runtime, options)
    try:
        runner.run(render)
    except KeyboardInterrupt:
        runner.stop()
        console.print(Text("stopped", style="dim"))
    return 0


def cmd_serve(args) -> int:
    try:
        server = make_server(args.host, args.port, verbose=args.verbose)
    except OSError as exc:
        raise StoreError(f"could not bind {args.host}:{args.port}: {exc}") from exc
    loopback = args.host == "localhost"
    if not loopback:
        try:
            loopback = ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            loopback = False
    if not loopback:
        console.print(
            Text(
                f"warning: {args.host} exposes an unauthenticated API beyond this machine",
                style="yellow",
            )
        )
    console.print(
        Text("tfa server listening on ", style="dim")
        + Text(f"http://{args.host}:{args.port}", style="bold cyan")
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print(Text("shutting down", style="dim"))
    finally:
        server.server_close()
    return 0


def cmd_tui(args) -> int:
    from .tui import run_tui

    run_tui(default_source=args.data, default_model=args.model)
    return 0


def cmd_version(args) -> int:
    console.print(f"tfa {__version__}")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tfa",
        description="Time Forecast Anything — an Ollama-style time-series runtime.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"tfa {__version__}")
    parser.add_argument(
        "-H",
        "--host",
        help="remote tfa daemon (host:port or URL); default: run in-process",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = sub.add_parser("run", help="forecast with a model")
    run.add_argument("model", help="model name, tag, or any catalog id (auto-pulled)")
    _add_data_args(run)
    run.add_argument("--no-fit", action="store_true", help="use stored weights only")
    run.add_argument("--no-eval", action="store_true", help="skip holdout evaluation")
    run.add_argument("--save", action="store_true", help="persist fitted weights")
    run.add_argument(
        "--chart",
        choices=["line", "bars", "both", "spark", "none"],
        default="line",
        help="terminal chart style: braille line (default), termgraph bars, both, "
        "sparkline only, or none",
    )
    _add_output(run)

    train = sub.add_parser("train", help="fit or fine-tune a model and save it")
    train.add_argument("model")
    _add_data_args(train)
    train.add_argument("--holdout", type=float, help="holdout rows (int) or fraction (0-1)")
    train.add_argument("--epochs", type=int, help="epochs for iterative models")
    train.add_argument("--lr", type=float, help="learning rate for iterative models")
    train.add_argument("--finetune", action="store_true", help="continue from stored weights")
    train.add_argument("--no-save", action="store_true", help="do not persist the result")
    _add_output(train)

    create = sub.add_parser("create", help="create a model from a Modelfile")
    create.add_argument("name")
    create.add_argument("-f", "--file", required=True, help="path to a Modelfile")
    create.add_argument("-d", "--data", help="training data (overrides TRAIN)")
    create.add_argument("-t", "--target")
    create.add_argument("-n", "--horizon", type=int)
    create.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    create.add_argument("--force", action="store_true", help="overwrite an existing model")
    create.add_argument("--no-train", action="store_true", help="only register the recipe")
    _add_output(create)

    pull = sub.add_parser("pull", help="register / prepare a catalog model")
    pull.add_argument("model")
    pull.add_argument("--force", action="store_true")
    _add_output(pull)

    listing = sub.add_parser("list", aliases=["ls"], help="list local models")
    _add_output(listing)

    ps = sub.add_parser("ps", help="list running sessions")
    _add_output(ps)

    show = sub.add_parser("show", help="show model details")
    show.add_argument("model")
    _add_output(show)

    rm = sub.add_parser("rm", help="remove a local model")
    rm.add_argument("model")
    rm.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")

    cp = sub.add_parser("cp", help="copy a model")
    cp.add_argument("source")
    cp.add_argument("destination")

    cat = sub.add_parser("catalog", help="browse every model known to tfa")
    cat.add_argument("--search", "-s", default="", help="substring search")
    cat.add_argument("--family", help="filter by family")
    cat.add_argument("--backend", help="filter by backend")
    cat.add_argument("--native", action="store_true", help="only built-in numpy models")
    _add_output(cat)

    data = sub.add_parser("data", help="inspect and auto-parse a data source")
    data.add_argument("data", help="file, URL or inline CSV")
    data.add_argument("-t", "--target")
    data.add_argument("--freq")
    data.add_argument("--time-column")
    data.add_argument(
        "--fill",
        choices=["interpolate", "ffill", "drop", "zero", "none"],
        default=None,
    )
    _add_market_args(data)
    _add_output(data)

    live = sub.add_parser("live", help="live forecast with a feedback + training loop")
    live.add_argument("model")
    live.add_argument("-d", "--data", "--source", dest="data", help="growing file or URL")
    live.add_argument("-t", "--target")
    live.add_argument("-n", "--horizon", type=int)
    live.add_argument("--interval", type=float, default=2.0, help="poll interval seconds")
    live.add_argument(
        "--retrain-interval", type=float, default=0.0, help="minimum seconds between fits"
    )
    live.add_argument(
        "--no-retrain", action="store_true", help="predict only, no background training"
    )
    live.add_argument(
        "--no-fit-initial", action="store_true", help="reuse stored weights at startup"
    )
    live.add_argument("--no-save", action="store_true", help="do not persist trained weights")
    live.add_argument("--epochs", type=int)
    live.add_argument("--lr", type=float)
    live.add_argument("--emit", choices=["change", "always"], default="change")
    live.add_argument("--freq")
    live.add_argument("--time-column")
    live.add_argument(
        "--fill",
        choices=["interpolate", "ffill", "drop", "zero", "none"],
        default=None,
    )
    _add_market_args(live)
    live.add_argument("--max-updates", type=int, default=0)
    live.add_argument("--duration", type=float, default=0.0, help="stop after N seconds")
    live.add_argument("--verbose", action="store_true")
    _add_output(live)

    serve = sub.add_parser("serve", help="start the HTTP daemon")
    serve.add_argument("--host", default=config.DEFAULT_HOST)
    serve.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    serve.add_argument("--verbose", action="store_true")

    tui = sub.add_parser("tui", help="open the terminal UI")
    tui.add_argument("-d", "--data", help="initial data source")
    tui.add_argument("-m", "--model", help="initial model")

    sub.add_parser("version", help="print version")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    client: Client | None = None
    runtime: Runtime | None = None
    if args.command not in {"serve", "tui", "version"}:
        host = getattr(args, "host", None) or config.host_from_env()
        if host:
            client = Client(host)
        else:
            try:
                runtime = Runtime()
            except (OSError, RuntimeError, ValueError) as exc:
                err_console.print(Text(f"Error: cannot open the model store: {exc}", style="red"))
                return 1

    try:
        handlers = {
            "run": cmd_run,
            "train": cmd_train,
            "create": cmd_create,
            "pull": cmd_pull,
            "list": cmd_list,
            "ls": cmd_list,
            "ps": cmd_ps,
            "show": cmd_show,
            "rm": cmd_rm,
            "cp": cmd_cp,
            "catalog": cmd_catalog,
            "data": cmd_data,
            "live": cmd_live,
        }
        if args.command in handlers:
            return handlers[args.command](args, client, runtime)
        if args.command == "serve":
            return cmd_serve(args)
        if args.command == "tui":
            return cmd_tui(args)
        if args.command == "version":
            return cmd_version(args)
        parser.error(f"unknown command {args.command}")
        return 2
    except KeyboardInterrupt:
        err_console.print(Text("interrupted", style="dim"))
        return 130
    except (
        ClientError,
        DataError,
        ModelError,
        ModelExists,
        ModelNotFound,
        StoreError,
        ValueError,
        FileNotFoundError,
        KeyError,
    ) as exc:
        message = str(exc)
        if not message:
            message = type(exc).__name__
        err_console.print(Text(f"Error: {message}", style="red"))
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        err_console.print(Text(f"Error: {type(exc).__name__}: {exc}", style="red"))
        if "--verbose" in (argv or sys.argv):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
