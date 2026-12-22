"""HTTP client used by the CLI and external tools."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

from . import config
from .jsonutil import dumps as json_dumps


class ClientError(RuntimeError):
    pass


class Client:
    def __init__(self, host: str | None = None, timeout: float = 900.0):
        self.base = config.normalize_host(host or config.host_from_env())
        self.timeout = timeout

    # -- transport ---------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json_dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                message = parsed.get("error", raw)
            except json.JSONDecodeError:
                message = raw
            raise ClientError(f"{exc.code} {exc.reason}: {message}") from exc
        except urllib.error.URLError as exc:
            raise ClientError(
                f"cannot reach tfa at {self.base} ({exc.reason}). "
                f"Start it with `tfa serve` or pass --host."
            ) from exc
        if not body.strip():
            return {}
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ClientError(f"invalid JSON from server: {body[:300]}") from exc
        if isinstance(parsed, dict) and parsed.get("error"):
            raise ClientError(str(parsed["error"]))
        return parsed

    def _stream(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
        raise_on_error: bool = True,
    ) -> Iterator[dict[str, Any]]:
        data = json_dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )
        try:
            response = urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                message = parsed.get("error", raw)
            except json.JSONDecodeError:
                message = raw
            raise ClientError(f"{exc.code} {exc.reason}: {message}") from exc
        except urllib.error.URLError as exc:
            raise ClientError(
                f"cannot reach tfa at {self.base} ({exc.reason}). "
                f"Start it with `tfa serve` or pass --host."
            ) from exc
        try:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if raise_on_error and isinstance(event, dict) and event.get("error"):
                    raise ClientError(str(event["error"]))
                yield event
        finally:
            response.close()

    # -- API ---------------------------------------------------------------
    def version(self) -> dict[str, Any]:
        return self._request("GET", "/api/version")

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/")

    def tags(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/tags").get("models", [])

    def ps(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/ps").get("models", [])

    def catalog(
        self,
        query: str = "",
        family: str | None = None,
        backend: str | None = None,
        native: bool = False,
    ):
        from urllib.parse import urlencode

        params = {}
        if query:
            params["q"] = query
        if family:
            params["family"] = family
        if backend:
            params["backend"] = backend
        if native:
            params["native"] = "1"
        suffix = f"?{urlencode(params)}" if params else ""
        return self._request("GET", f"/api/catalog{suffix}").get("models", [])

    def show(self, name: str) -> dict[str, Any]:
        return self._request("POST", "/api/show", {"name": name})

    def pull(self, name: str, force: bool = False) -> Iterator[dict[str, Any]]:
        yield from self._stream("/api/pull", {"name": name, "force": force})

    def create(self, name: str, modelfile: str, **kwargs: Any) -> Iterator[dict[str, Any]]:
        body = {"name": name, "modelfile": modelfile, **kwargs}
        yield from self._stream("/api/create", body)

    def delete(self, name: str) -> dict[str, Any]:
        return self._request("DELETE", "/api/delete", {"name": name})

    def copy(self, source: str, destination: str) -> dict[str, Any]:
        return self._request("POST", "/api/copy", {"source": source, "destination": destination})

    @staticmethod
    def _normalize_options(kwargs: dict[str, Any]) -> dict[str, Any]:
        options = dict(kwargs)
        if "evaluate_" in options and "evaluate" not in options:
            options["evaluate"] = options.pop("evaluate_")
        if "include_history" in options and "history" not in options:
            options["history"] = options.pop("include_history")
        return options

    _API_DATA_KEYS = {
        "data",
        "source",
        "csv",
        "values",
        "timestamps",
        "target",
        "time_column",
        "freq",
        "fill",
        "params",
        "horizon",
        "fit",
        "evaluate",
        "evaluate_",
        "save",
        "include_history",
        "history",
        "holdout",
        "epochs",
        "lr",
        "from_scratch",
        "interval",
        "retrain",
        "retrain_interval",
        "emit",
        "max_updates",
        "duration",
        "fit_initial",
        "base_dir",
        "force",
        "train",
        "market_series",
        "market_limit",
        "market_start",
        "market_end",
        "market_interval",
        "market_outcome",
        "market_candidates",
        "model",
        "name",
    }

    @classmethod
    def _merge_data(
        cls, body: dict[str, Any], data: Any, *, source_key: str = "data"
    ) -> dict[str, Any]:
        if data is None:
            return body
        if isinstance(data, dict):
            if data and set(data).issubset(cls._API_DATA_KEYS):
                return {**data, **body}
            return {**body, "data": data}
        return {**body, source_key: data}

    def forecast(self, model: str, data: Any = None, **kwargs: Any) -> dict[str, Any]:
        body = {"model": model, **self._normalize_options(kwargs)}
        body = self._merge_data(body, data)
        return self._request("POST", "/api/forecast", body)

    def train(self, model: str, data: Any = None, **kwargs: Any) -> dict[str, Any]:
        body = {"model": model, **self._normalize_options(kwargs)}
        body = self._merge_data(body, data)
        return self._request("POST", "/api/train", body)

    def inspect(self, data: Any = None, **kwargs: Any) -> dict[str, Any]:
        body = self._merge_data(dict(kwargs), data)
        return self._request("POST", "/api/inspect", body)

    def live(self, model: str, data: Any = None, **kwargs: Any) -> Iterator[dict[str, Any]]:
        body = {"model": model, **kwargs}
        body = self._merge_data(body, data, source_key="source")
        yield from self._stream("/api/live", body, timeout=86400, raise_on_error=False)
