"""Ollama-shaped HTTP API for tfa.

Endpoints::

    GET  /                       health
    GET  /api/version
    GET  /api/tags               local models
    GET  /api/ps                 running sessions
    GET  /api/catalog            full model catalog
    POST /api/show               manifest + engine details
    POST /api/pull               register / prepare a model       (NDJSON)
    POST /api/create             build a model from a Modelfile   (NDJSON)
    POST /api/delete
    POST /api/copy
    POST /api/forecast           one-shot forecast
    POST /api/train              fit / fine-tune and persist
    POST /api/inspect            data schema + summary
    POST /api/live               continuous live feedback loop    (NDJSON)
"""

from __future__ import annotations

import ipaddress
import json
import math
import select
import socket
import sys
import threading
import time
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__, catalog, config
from .data import is_source_wrapper, unwrap_source
from .jsonutil import dumps as json_dumps
from .live import LiveOptions, LiveRunner
from .models import UnknownModelError
from .models.base import ModelError
from .runtime import Runtime, RuntimeError_
from .store import ModelExists, ModelNotFound, ModelStore, StoreError

MAX_BODY_BYTES = 10 * 1024 * 1024


class PayloadTooLarge(ValueError):
    pass


def _split_host_port(header: str) -> tuple[str, int | None]:
    text = header.strip()
    if text.startswith("["):
        end = text.find("]")
        if end > 0:
            host = text[1:end].lower()
            rest = text[end + 1 :]
            port = int(rest[1:]) if rest.startswith(":") and rest[1:].isdigit() else None
            return host, port
        return text.lower(), None
    if text.count(":") == 1:
        host, raw_port = text.rsplit(":", 1)
        return host.lower(), int(raw_port) if raw_port.isdigit() else None
    return text.lower(), None


def _host_name(header: str) -> str:
    return _split_host_port(header)[0]


def _is_loopback(host: str) -> bool:
    name = _host_name(host)
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(_host_name(host))
        return True
    except ValueError:
        return False


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _bool_field(body: dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in body or body[key] is None:
        return default
    value = body[key]
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _bool_alias(body: dict[str, Any], primary: str, alias: str, default: bool = False) -> bool:
    if primary in body and body[primary] is not None:
        return _bool_field(body, primary, default)
    if alias in body and body[alias] is not None:
        return _bool_field(body, alias, default)
    return default


def _params_field(body: dict[str, Any]) -> dict[str, Any] | None:
    if "params" not in body or body["params"] is None:
        return None
    value = body["params"]
    if not isinstance(value, dict):
        raise ValueError("params must be a JSON object")
    return value


def _check_json_finite(value: Any) -> None:
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, float):
            if not math.isfinite(current):
                raise ValueError("non-finite number in JSON body")
        elif isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)


def _check_json_depth(value: Any, max_depth: int = 64) -> None:
    stack = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise ValueError("JSON body nesting is too deep")
        if isinstance(current, dict):
            stack.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list):
            stack.extend((item, depth + 1) for item in current)


def _watch_disconnect(sock: socket.socket, runner: LiveRunner) -> None:
    while not runner.stop_event.is_set():
        try:
            readable, _, _ = select.select([sock], [], [], 0.2)
        except (OSError, ValueError):
            runner.stop()
            return
        if not readable:
            continue
        try:
            peek = sock.recv(1, socket.MSG_PEEK)
        except (BlockingIOError, InterruptedError):
            continue
        except OSError:
            runner.stop()
            return
        if not peek:
            runner.stop()
            return
        try:
            sock.recv(4096)
        except (BlockingIOError, InterruptedError):
            continue
        except OSError:
            runner.stop()
            return
        time.sleep(0.05)


def _compact(value: Any, limit: int = 200) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


class TFAHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"tfa/{__version__}"
    timeout = 30
    runtime: Runtime
    verbose = False

    # -- plumbing ----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if self.verbose:
            sys.stderr.write(f"[tfa] {self.address_string()} {fmt % args}\n")

    def _headers(self, status: int, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def _json(self, payload: Any, status: int = 200) -> None:
        body = json_dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str, status: int = 400) -> None:
        self._json({"error": message}, status=status)

    def _allowed(self) -> bool:
        host = self.headers.get("Host", "").strip()
        if not host:
            self._error("missing Host header", 403)
            return False
        bind_host = getattr(self.server, "bind_host", "")
        if bind_host:
            if _is_loopback(bind_host):
                if not _is_loopback(host):
                    self._error("invalid Host header", 403)
                    return False
            else:
                host_name = _host_name(host)
                bind_name = _host_name(bind_host)
                if not (
                    _is_loopback(host)
                    or _is_ip_literal(host_name)
                    or (bind_name and host_name == bind_name)
                ):
                    self._error("invalid Host header", 403)
                    return False
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlparse(origin)
                scheme = parsed.scheme
                origin_host = (parsed.hostname or "").lower()
                origin_port = parsed.port or 80
            except ValueError:
                self._error("cross-origin requests are not allowed", 403)
                return False
            if scheme != "http" or not origin_host:
                self._error("cross-origin requests are not allowed", 403)
                return False
            host_name, host_port = _split_host_port(host)
            request_port = host_port if host_port is not None else 80
            if origin_host != host_name or origin_port != request_port:
                self._error("cross-origin requests are not allowed", 403)
                return False
        return True

    def _body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        if length > MAX_BODY_BYTES:
            raise PayloadTooLarge(f"request body exceeds {MAX_BODY_BYTES} bytes")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc
        if payload is None:
            return {}
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        _check_json_depth(payload)
        _check_json_finite(payload)
        return payload

    def _stream(self, events) -> None:
        self._headers(200, "application/x-ndjson")
        try:
            for event in events:
                if isinstance(event, bytes):
                    line = event
                else:
                    line = json_dumps(event).encode("utf-8")
                self.wfile.write(line + b"\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001 - headers are already committed
            if self.verbose:
                traceback.print_exc()
            try:
                error = json_dumps({"error": str(exc), "success": False}).encode("utf-8")
                self.wfile.write(error + b"\n")
                self.wfile.flush()
            except OSError:
                pass

    # -- routing -----------------------------------------------------------
    def do_OPTIONS(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        self._headers(204, "text/plain")

    def do_GET(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/":
                self._json({"app": "tfa", "version": __version__, "status": "running"})
            elif path == "/api/version":
                self._json({"version": __version__})
            elif path == "/api/tags":
                self._json({"models": self._tags()})
            elif path == "/api/ps":
                self._json({"models": self.runtime.ps()})
            elif path == "/api/catalog":
                query = parse_qs(parsed.query)
                q = (query.get("q") or [""])[0]
                family = (query.get("family") or [None])[0]
                backend = (query.get("backend") or [None])[0]
                native = (query.get("native") or [""])[0].lower() in {"1", "true", "yes"}
                models = []
                for entry in catalog.search(q, family=family, backend=backend):
                    if native and entry.backend != "builtin":
                        continue
                    data = asdict(entry)
                    data["label"] = entry.label
                    data["runnable"] = entry.runnable
                    models.append(data)
                self._json({"models": models})
            else:
                self._error(f"unknown endpoint {path}", 404)
        except Exception as exc:  # noqa: BLE001
            self._error(str(exc), 500)

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        path = urlparse(self.path).path
        if path != "/api/delete":
            self._error(f"unknown endpoint {path}", 404)
            return
        try:
            body = self._body()
            name = self._required(body, "name", "model")
            self._json({"status": "deleted", "model": self.runtime.delete(name)})
        except PayloadTooLarge as exc:
            self._error(str(exc), 413)
        except (UnknownModelError, ModelNotFound) as exc:
            self._error(str(exc), 404)
        except KeyError as exc:
            self._error(f"missing field: {exc}", 400)
        except (StoreError, ValueError, TypeError) as exc:
            self._error(str(exc), 400)
        except TimeoutError:
            self._error("request timed out", 408)
        except Exception as exc:  # noqa: BLE001
            self._error(str(exc), 400)

    def do_POST(self) -> None:  # noqa: N802
        if not self._allowed():
            return
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/api/show":
                self._json(self.runtime.show(self._required(body, "name", "model")))
            elif path == "/api/tags":
                self._json({"models": self._tags()})
            elif path == "/api/pull":
                self._required(body, "name", "model")
                _bool_field(body, "force", False)
                self._stream(self._pull(body))
            elif path == "/api/create":
                self._required(body, "name")
                if not (body.get("modelfile") or body.get("modelfile_text")):
                    raise ValueError("modelfile text is required")
                _bool_field(body, "force", False)
                _bool_field(body, "train", True)
                data = self._data(body)
                params = _params_field(body)
                base_dir = body.get("base_dir")
                if (
                    isinstance(data, str)
                    and data != "-"
                    and "\n" not in data
                    and "://" not in data
                    and not data.lstrip().startswith(("{", "["))
                ):
                    try:
                        path = Path(data).expanduser()
                        if not path.is_absolute() and base_dir:
                            path = Path(base_dir).expanduser() / path
                        data = str(path.resolve())
                    except (OSError, RuntimeError, ValueError) as exc:
                        raise ValueError(f"invalid data path: {exc}") from exc
                self._validate_source_path(data, require_exists=True)
                self._stream(self._create(body, data, params))
            elif path == "/api/delete":
                name = self._required(body, "name", "model")
                self._json({"status": "deleted", "model": self.runtime.delete(name)})
            elif path == "/api/copy":
                copied = self.runtime.copy(
                    self._required(body, "source"),
                    self._required(body, "destination"),
                )
                self._json({"status": "copied", "model": copied})
            elif path == "/api/forecast":
                self._json(self._forecast(body))
            elif path == "/api/train":
                self._json(self._train(body))
            elif path == "/api/inspect":
                self._json(self._inspect(body))
            elif path == "/api/live":
                self._live(body)
            else:
                self._error(f"unknown endpoint {path}", 404)
        except PayloadTooLarge as exc:
            self._error(str(exc), 413)
        except (UnknownModelError, ModelNotFound) as exc:
            self._error(str(exc), 404)
        except (ModelExists, StoreError) as exc:
            self._error(str(exc), 400)
        except KeyError as exc:
            self._error(f"missing field: {exc}", 400)
        except (RuntimeError_, ModelError, ValueError, TypeError, OverflowError) as exc:
            self._error(str(exc), 400)
        except TimeoutError:
            self._error("request timed out", 408)
        except FileNotFoundError as exc:
            self._error(str(exc), 404)
        except Exception as exc:  # noqa: BLE001
            if self.verbose:
                traceback.print_exc()
            self._error(str(exc), 500)

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _required(body: dict[str, Any], *keys: str) -> Any:
        for key in keys:
            value = body.get(key)
            if value in (None, ""):
                continue
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            return value
        raise KeyError(" or ".join(keys))

    def _tags(self) -> list[dict[str, Any]]:
        models = []
        for manifest in self.runtime.list():
            models.append(
                {
                    "name": manifest.get("name"),
                    "model": manifest.get("name"),
                    "modified_at": manifest.get("modified_at"),
                    "size": manifest.get("size", 0),
                    "digest": manifest.get("catalog"),
                    "details": {
                        "family": manifest.get("family"),
                        "parameter_size": manifest.get("engine"),
                        "quantization_level": "none",
                        "backend": manifest.get("backend", "builtin"),
                    },
                    "metrics": manifest.get("metrics") or {},
                    "trained_at": manifest.get("trained_at"),
                }
            )
        return models

    @staticmethod
    def _reject_stdin(source: Any) -> Any:
        if unwrap_source(source) == "-":
            raise ValueError("stdin source '-' is not supported by the HTTP API")
        return source

    @staticmethod
    def _validate_source_path(source: Any, *, require_exists: bool = False) -> None:
        current = unwrap_source(source)
        if isinstance(current, Path):
            current = str(current)
        if (
            isinstance(current, str)
            and "\n" not in current
            and "://" not in current
            and not current.lstrip().startswith(("{", "["))
        ):
            try:
                path = Path(current).expanduser()
                exists = path.exists()
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"invalid data path {current!r}: {exc}") from exc
            if exists:
                if not path.is_file():
                    raise ValueError(f"data source is not a file: {path}")
            elif require_exists:
                raise ValueError(f"data source not found: {path}")

    def _data(self, body: dict[str, Any]) -> Any:
        if body.get("data") is not None:
            source = self._reject_stdin(body["data"])
            return self._market_options(body, source)
        if body.get("source") is not None:
            source = self._reject_stdin(body["source"])
            return self._market_options(body, source)
        if body.get("csv") is not None:
            return {"csv": body["csv"]}
        if body.get("values") is not None:
            return {
                "values": body["values"],
                "timestamps": body.get("timestamps"),
                "target": body.get("target"),
                "time_column": body.get("time_column"),
            }
        return None

    @staticmethod
    def _market_fields(body: dict[str, Any]) -> dict[str, Any]:
        options = {
            "series": body.get("market_series"),
            "limit": body.get("market_limit"),
            "start": body.get("market_start"),
            "end": body.get("market_end"),
            "interval": body.get("market_interval"),
            "outcome": body.get("market_outcome"),
            "candidates": body.get("market_candidates"),
        }
        return {key: value for key, value in options.items() if value is not None}

    @staticmethod
    def _market_options(body: dict[str, Any], source: Any) -> Any:
        """Fold top-level market_* request fields into the source payload."""
        options = TFAHandler._market_fields(body)
        if not options:
            return source
        if isinstance(source, str) and "://" in source:
            return {"source": source, **options}
        if is_source_wrapper(source):
            return {**source, **options}
        return source

    def _manifest_source(
        self, model: str, body: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        manifest, _ = self.runtime.resolve(model)
        data = manifest.get("data") or {}
        source = data.get("source")
        if not source:
            raise ValueError(
                "no data supplied; pass `data`, `source`, `csv` or `values`, "
                "or train the model with a data source first"
            )
        source = self._reject_stdin(source)
        options = dict(data.get("market_options") or {})
        if body is not None:
            options.update(self._market_fields(body))
        if options and isinstance(source, str) and "://" in source:
            source = {"source": source, **options}
        defaults = {
            "target": data.get("target") or manifest.get("target"),
            "fill": data.get("fill") or manifest.get("fill"),
            "freq": data.get("freq") or manifest.get("freq"),
            "time_column": data.get("time_column") or manifest.get("time_column"),
        }
        return source, {key: value for key, value in defaults.items() if value is not None}

    def _manifest_data(self, model: str) -> Any:
        return self._manifest_source(model)[0]

    def _pull(self, body: dict[str, Any]):
        name = self._required(body, "name", "model")
        yield {"status": "pulling manifest", "model": name}
        try:
            yield from self.runtime.pull(name, force=_bool_field(body, "force", False))
        except Exception as exc:  # noqa: BLE001
            yield {"error": str(exc), "success": False}

    def _create(self, body: dict[str, Any], data: Any, params: dict[str, Any] | None):
        name = self._required(body, "name")
        modelfile = body.get("modelfile") or body.get("modelfile_text")
        if not modelfile:
            raise ValueError("modelfile text is required")
        yield {"status": "parsing modelfile", "model": name}
        try:
            result = self.runtime.create(
                name,
                modelfile,
                data=data,
                target=body.get("target"),
                horizon=body.get("horizon"),
                params=params,
                force=_bool_field(body, "force", False),
                train=_bool_field(body, "train", True),
                base_dir=body.get("base_dir"),
            )
            manifest = result.get("manifest") or {}
            yield {
                "status": "success",
                "model": manifest.get("name", name),
                "metrics": result.get("metrics") or manifest.get("metrics") or {},
                "success": True,
            }
        except Exception as exc:  # noqa: BLE001
            yield {"error": str(exc), "success": False}

    def _forecast(self, body: dict[str, Any]) -> dict[str, Any]:
        model = self._required(body, "model", "name")
        data = self._data(body)
        defaults: dict[str, Any] = {}
        if data is None:
            data, defaults = self._manifest_source(model, body)
        if body.get("target") is not None:
            target = body.get("target")
        elif body.get("market_series") is not None:
            target = None
        else:
            target = defaults.get("target")
        with self.runtime.session(
            model,
            "forecast",
            source=_compact(data),
            target=target,
            horizon=body.get("horizon"),
        ) as session:
            result = self.runtime.forecast(
                model,
                data,
                target=target,
                horizon=body.get("horizon"),
                params=_params_field(body),
                fit=_bool_field(body, "fit", True),
                evaluate_=_bool_alias(body, "evaluate", "evaluate_", True),
                save=_bool_field(body, "save", False),
                fill=body.get("fill") if body.get("fill") is not None else defaults.get("fill"),
                freq=body.get("freq") if body.get("freq") is not None else defaults.get("freq"),
                time_column=body.get("time_column")
                if body.get("time_column") is not None
                else defaults.get("time_column"),
                include_history=_bool_alias(body, "history", "include_history", True),
                session=session,
            )
        result["session_id"] = session.id
        return result

    def _inspect(self, body: dict[str, Any]) -> dict[str, Any]:
        data = self._data(body)
        defaults: dict[str, Any] = {}
        if data is None:
            model = body.get("model") or body.get("name")
            if not model:
                raise ValueError("inspect needs `data`/`source`/`values` or a trained `model`")
            if not isinstance(model, str):
                raise ValueError("model must be a string")
            data, defaults = self._manifest_source(model, body)
        if body.get("target") is not None:
            target = body.get("target")
        elif body.get("market_series") is not None:
            target = None
        else:
            target = defaults.get("target")
        return self.runtime.inspect_data(
            data,
            target=target,
            freq=body.get("freq") if body.get("freq") is not None else defaults.get("freq"),
            time_column=body.get("time_column")
            if body.get("time_column") is not None
            else defaults.get("time_column"),
            fill=body.get("fill") if body.get("fill") is not None else defaults.get("fill"),
        )

    def _train(self, body: dict[str, Any]) -> dict[str, Any]:
        model = self._required(body, "model", "name")
        data = self._data(body)
        defaults: dict[str, Any] = {}
        if data is None:
            data, defaults = self._manifest_source(model, body)
        if body.get("target") is not None:
            target = body.get("target")
        elif body.get("market_series") is not None:
            target = None
        else:
            target = defaults.get("target")
        with self.runtime.session(
            model,
            "train",
            source=_compact(data),
            target=target,
            horizon=body.get("horizon"),
        ) as session:
            result = self.runtime.train(
                model,
                data,
                target=target,
                horizon=body.get("horizon"),
                params=_params_field(body),
                holdout=body.get("holdout"),
                epochs=body.get("epochs"),
                lr=body.get("lr"),
                fill=body.get("fill") if body.get("fill") is not None else defaults.get("fill"),
                freq=body.get("freq") if body.get("freq") is not None else defaults.get("freq"),
                time_column=body.get("time_column")
                if body.get("time_column") is not None
                else defaults.get("time_column"),
                save=_bool_field(body, "save", True),
                from_scratch=_bool_field(body, "from_scratch", True),
                session=session,
            )
        result.pop("manifest", None)
        result["session_id"] = session.id
        return result

    def _live(self, body: dict[str, Any]) -> None:
        model = self._required(body, "model", "name")
        source = self._data(body)
        defaults: dict[str, Any] = {}
        if source is None:
            source, defaults = self._manifest_source(model, body)
        self._validate_source_path(source, require_exists=True)

        def option(key: str, default: Any) -> Any:
            value = body.get(key)
            return default if value is None else value

        live_target = (
            body.get("target")
            if body.get("target") is not None
            else (None if body.get("market_series") is not None else defaults.get("target"))
        )
        options = LiveOptions(
            model=model,
            source=source,
            target=live_target,
            horizon=body.get("horizon"),
            interval=option("interval", 2.0),
            retrain=_bool_field(body, "retrain", True),
            retrain_interval=option("retrain_interval", 0.0),
            epochs=body.get("epochs"),
            lr=body.get("lr"),
            fill=option("fill", defaults.get("fill")),
            freq=option("freq", defaults.get("freq")),
            time_column=option("time_column", defaults.get("time_column")),
            save=_bool_field(body, "save", True),
            fit_initial=_bool_field(body, "fit_initial", True),
            emit=body.get("emit", "change"),
            max_updates=option("max_updates", 0),
            duration=option("duration", 0.0),
            market_series=body.get("market_series"),
            market_limit=body.get("market_limit"),
            market_start=body.get("market_start"),
            market_end=body.get("market_end"),
            market_interval=body.get("market_interval"),
            market_outcome=body.get("market_outcome"),
            market_candidates=body.get("market_candidates"),
        )
        session = self.runtime.new_session(
            model,
            "live",
            source=_compact(source),
            target=options.target,
            horizon=options.horizon,
        )
        runner = LiveRunner(self.runtime, options, session=session)
        disconnected = False

        def send(event: dict[str, Any]) -> None:
            nonlocal disconnected
            if disconnected:
                return
            try:
                self.wfile.write(json_dumps(event).encode("utf-8") + b"\n")
                self.wfile.flush()
            except OSError:
                disconnected = True
                runner.stop()
            if event.get("event") == "stopped":
                runner.stop()

        watcher: threading.Thread | None = None
        status = "error"
        try:
            self._headers(200, "application/x-ndjson")
            watcher = threading.Thread(
                target=_watch_disconnect,
                args=(self.connection, runner),
                name="tfa-live-watch",
                daemon=True,
            )
            watcher.start()
            runner.run(send)
            status = "stopped"
        except OSError:
            runner.stop()
        except Exception:
            # ``run`` already emitted an error event; headers are gone, so do
            # not attempt to send an HTTP error response here.
            runner.stop()
        finally:
            runner.stop()
            if watcher is not None:
                watcher.join(timeout=1.0)
            if session.status == "running":
                self.runtime.finish_session(session, status=status)


class TFAServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, store: ModelStore | None = None, verbose: bool = False):
        self.bind_host = str(address[0])
        self.runtime = Runtime(store)
        handler = type(
            "BoundTFAHandler", (TFAHandler,), {"runtime": self.runtime, "verbose": verbose}
        )
        super().__init__(address, handler)


def make_server(
    host: str = config.DEFAULT_HOST,
    port: int = config.DEFAULT_PORT,
    store: ModelStore | None = None,
    verbose: bool = False,
) -> TFAServer:
    return TFAServer((host, int(port)), store=store, verbose=verbose)
