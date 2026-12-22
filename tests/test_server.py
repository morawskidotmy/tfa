from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfa.client import Client, ClientError
from tfa.server import make_server
from tfa.store import ModelStore


@pytest.fixture
def live_server(tmp_path: Path):
    store = ModelStore(tmp_path / "models")
    server = make_server("127.0.0.1", 0, store=store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield server, store, f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_root_version_tags_and_catalog(live_server):
    _server, _store, url = live_server
    client = Client(url)
    assert client.health()["status"] == "running"
    assert "version" in client.version()
    assert client.tags() == []
    models = client.catalog()
    assert len(models) >= 70
    assert any(model["id"] == "theta" and model["runnable"] for model in models)
    search = client.catalog("chronos")
    assert search and all("chronos" in model["id"].lower() for model in search)
    native = client.catalog(backend="builtin")
    assert all(model["backend"] == "builtin" for model in native)


def test_pull_and_tags(live_server):
    _server, _store, url = live_server
    client = Client(url)
    events = list(client.pull("theta"))
    assert any(event.get("success") for event in events)
    tags = client.tags()
    assert tags[0]["name"] == "theta:latest"
    assert tags[0]["details"]["backend"] == "builtin"
    assert "size" in tags[0]


def test_market_options_are_folded_into_source(live_server):
    from tfa.server import TFAHandler

    wrapped = TFAHandler._market_options(
        {"market_candidates": 2, "market_series": "volume"},
        "https://kalshi.com/events/ABC",
    )
    assert wrapped == {
        "source": "https://kalshi.com/events/ABC",
        "series": "volume",
        "candidates": 2,
    }
    # nothing to fold, or a non-URL source, is passed through untouched
    assert TFAHandler._market_options({}, "sales.csv") == "sales.csv"
    assert TFAHandler._market_options({"market_candidates": 2}, "sales.csv") == "sales.csv"
    assert TFAHandler._market_options({}, "https://kalshi.com/events/ABC") == (
        "https://kalshi.com/events/ABC"
    )


def test_forecast_from_file_and_values(live_server, csv_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    result = client.forecast("theta", str(csv_path), horizon=5, evaluate=True)
    assert len(result["values"]) == 5
    assert result["target"] == "sales"
    assert result["metrics"]["mase"] > 0
    inline = client.forecast("naive", {"values": [1, 2, 3, 4, 5, 6]}, horizon=2, evaluate=False)
    assert inline["values"] == [6.0, 6.0]
    assert inline["metrics"] == {}


def test_forecast_uses_series_target_when_manifest_target_is_stale(live_server, tmp_path: Path):
    _server, store, url = live_server
    store.create("stale", "theta", {"seasonality": 12}, target="passengers")
    path = tmp_path / "market.csv"
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=30, freq="h"),
            "price": [0.2 + i * 0.02 for i in range(30)],
        }
    )
    frame.to_csv(path, index=False)
    client = Client(url)
    result = client.forecast("stale", str(path), horizon=3, evaluate=False)
    assert result["target"] == "price"
    assert len(result["values"]) == 3
    with pytest.raises(ClientError):
        client.forecast("stale", str(path), target="passengers", horizon=2)


def test_train_show_copy_delete(live_server, csv_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    trained = client.train("holt_winters", str(csv_path), horizon=6, holdout=0.2)
    assert trained["target"] == "sales"
    assert trained["metrics"]["holdout"] == 19
    assert trained["model"] == "holt_winters:latest"
    info = client.show("holt_winters")
    assert info["manifest"]["engine"] == "holt_winters"
    assert info["engine"]["fitted"] is True
    copied = client.copy("holt_winters", "copy")
    assert copied["model"] == "copy:latest"
    assert client.show("copy")["manifest"]["name"] == "copy:latest"
    deleted = client.delete("copy")
    assert deleted["model"] == "copy:latest"
    with pytest.raises(ClientError):
        client.show("copy")
    with pytest.raises(ClientError):
        client.delete("copy")


def test_create_stream(live_server, csv_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    modelfile = f"FROM theta\nHORIZON 3\nTARGET sales\nTRAIN {csv_path}\n"
    events = list(client.create("recipe", modelfile, train=True))
    assert any(event.get("success") for event in events)
    info = client.show("recipe")
    assert info["manifest"]["state_file"] == "weights.npz"
    forecast = client.forecast("recipe", str(csv_path), horizon=3)
    assert len(forecast["values"]) == 3


def test_inspect(live_server, csv_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    info = client.inspect(str(csv_path))
    assert info["rows"] == 96
    assert info["targets"] == ["sales"]
    assert info["head"]


def test_live_stream_with_feedback_and_training(live_server, tmp_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    path = tmp_path / "live.csv"
    base = pd.Timestamp("2026-01-01")
    rows = ["timestamp,sales"]
    for i in range(48):
        rows.append(f"{base + pd.Timedelta(hours=i):%Y-%m-%d %H:%M:%S},{100 + i * 0.5:.3f}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def append_later():
        time.sleep(0.6)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{base + pd.Timedelta(hours=48):%Y-%m-%d %H:%M:%S},124.0\n")
            handle.write(f"{base + pd.Timedelta(hours=49):%Y-%m-%d %H:%M:%S},125.5\n")

    threading.Thread(target=append_later, daemon=True).start()
    events = list(
        client.live(
            "theta",
            str(path),
            horizon=3,
            interval=0.2,
            max_updates=1,
            retrain=True,
            save=False,
        )
    )
    kinds = [event.get("event") for event in events]
    assert "forecast" in kinds
    assert "feedback" in kinds
    assert "training" in kinds
    assert "trained" in kinds
    assert kinds[-1] == "stopped"
    forecast_events = [event for event in events if event.get("event") == "forecast"]
    assert any(event.get("reason") == "update" for event in forecast_events)
    feedback = next(event for event in events if event.get("event") == "feedback")
    assert feedback["scored"] >= 1
    assert feedback["metrics"]["n"] >= 1


def test_ps_during_live_session(live_server, tmp_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    path = tmp_path / "live.csv"
    rows = ["timestamp,sales"] + [f"2026-01-01 {i:02d}:00:00,{100 + i:.2f}" for i in range(30)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    events: list[dict] = []
    ready = threading.Event()
    finished = threading.Event()

    def consume():
        try:
            for event in client.live(
                "naive", str(path), horizon=2, interval=0.2, max_updates=1, retrain=False
            ):
                events.append(event)
                if event.get("event") in {"forecast", "ready"}:
                    ready.set()
        finally:
            finished.set()

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    deadline = time.time() + 5
    sessions = []
    while time.time() < deadline:
        sessions = client.ps()
        if sessions and ready.is_set():
            break
        time.sleep(0.05)
    assert sessions
    assert sessions[0]["mode"] == "live"
    assert ready.wait(timeout=5)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("2026-01-02 06:00:00,131.0\n")
    assert finished.wait(timeout=10)
    thread.join(timeout=2)
    assert events


def test_error_responses(live_server):
    _server, _store, url = live_server
    client = Client(url)
    with pytest.raises(ClientError):
        client.show("missing")
    with pytest.raises(ClientError):
        client.forecast("nope-not-real", {"values": [1, 2, 3]})
    with pytest.raises(ClientError):
        client._request("GET", "/api/does-not-exist")
    with pytest.raises(ClientError):
        client._request("POST", "/api/show", {})


def test_invalid_json_body(live_server):
    _server, _store, url = live_server
    request = urllib.request.Request(
        url + "/api/forecast",
        data=b"{not-json",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 400


def test_options_and_404(live_server):
    _server, _store, url = live_server
    request = urllib.request.Request(url + "/", method="OPTIONS")
    with urllib.request.urlopen(request, timeout=5) as response:
        assert response.status == 204
    request = urllib.request.Request(url + "/nope")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 404


def test_streaming_validation_returns_json_error(live_server):
    _server, _store, url = live_server
    for path, payload in (("/api/pull", {}), ("/api/create", {"name": "empty"})):
        request = urllib.request.Request(
            url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400
        body = json.loads(exc.value.read().decode("utf-8"))
        assert "error" in body


def test_server_rejects_cross_origin_and_bad_host(live_server):
    server, _store, url = live_server
    host, port = server.server_address
    request = urllib.request.Request(
        url + "/api/version", headers={"Origin": "https://evil.example"}
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 403
    with urllib.request.urlopen(url + "/api/version", timeout=5) as response:
        assert "Access-Control-Allow-Origin" not in response.headers
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.request("GET", "/api/version", headers={"Host": "evil.example"})
    response = connection.getresponse()
    assert response.status == 403
    connection.close()


def test_server_origin_authority_and_missing_host(live_server):
    server, _store, url = live_server
    host, port = server.server_address
    request = urllib.request.Request(
        url + "/api/version",
        headers={"Origin": f"http://{host}:{port + 1}"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 403
    request = urllib.request.Request(
        url + "/api/version",
        headers={"Origin": f"https://{host}:{port}"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 403
    # Exact same-origin is allowed.
    request = urllib.request.Request(
        url + "/api/version",
        headers={"Origin": f"http://{host}:{port}"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        assert response.status == 200
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.putrequest("GET", "/api/version", skip_host=True)
    connection.putheader("Origin", f"http://{host}:{port}")
    connection.endheaders()
    response = connection.getresponse()
    assert response.status == 403
    connection.close()


def test_server_rejects_json_nan_and_writes_strict_manifest(live_server, csv_path: Path):
    _server, store, url = live_server
    request = urllib.request.Request(
        url + "/api/forecast",
        data=b'{"model":"naive","values":[1,2,3],"params":{"alpha":NaN}}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 400
    client = Client(url)
    client.train("theta", str(csv_path), horizon=3)
    manifest_text = (store.path_for("theta") / "manifest.json").read_text(encoding="utf-8")
    json.loads(
        manifest_text,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    info = client.show("theta")
    assert "_path" not in info["manifest"]
    assert "size" not in info["manifest"]


def test_live_client_disconnect_cleans_session(live_server, tmp_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    path = tmp_path / "live.csv"
    rows = ["timestamp,sales"] + [f"2026-01-01 {i:02d}:00:00,{100 + i:.2f}" for i in range(30)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    stream = client.live(
        "naive",
        str(path),
        horizon=2,
        interval=0.1,
        retrain=False,
        save=False,
        emit="change",
    )
    first = next(stream)
    assert first["event"] == "forecast"
    deadline = time.time() + 3
    while time.time() < deadline:
        running = [
            session
            for session in client.ps()
            if session["mode"] == "live" and session["status"] == "running"
        ]
        if running:
            break
        time.sleep(0.05)
    assert running
    stream.close()
    deadline = time.time() + 3
    while time.time() < deadline:
        running = [
            session
            for session in client.ps()
            if session["mode"] == "live" and session["status"] == "running"
        ]
        if not running:
            break
        time.sleep(0.05)
    assert not running


def test_remote_cli_live_failure_and_catalog_native(live_server, tmp_path: Path, capsys):
    _server, _store, url = live_server
    path = tmp_path / "live.csv"
    path.write_text(
        "timestamp,sales\n" + "".join(f"2026-01-01 {i:02d}:00:00,{100 + i}\n" for i in range(24)),
        encoding="utf-8",
    )
    from tfa.cli import main

    code = main(["-H", url, "live", "nope-not-real", "-d", str(path), "--json"])
    assert code == 1
    capsys.readouterr()
    assert main(["-H", url, "catalog", "--native", "--json"]) == 0
    models = json.loads(capsys.readouterr().out)
    assert models and all(model["backend"] == "builtin" for model in models)


def test_remote_create_resolves_relative_train_and_options(live_server, tmp_path: Path):
    _server, _store, url = live_server
    data = tmp_path / "data.csv"
    data.write_text(
        "date,sales\n" + "".join(f"2024-01-{i:02d},{100 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    client = Client(url)
    modelfile = "FROM theta\nHORIZON 3\nTARGET sales\nTRAIN data.csv\n"
    events = list(client.create("relative", modelfile, base_dir=str(tmp_path), train=True))
    assert any(event.get("success") for event in events)
    info = client.show("relative")
    assert info["manifest"]["state_file"] == "weights.npz"
    result = client.forecast(
        "naive",
        {"values": {"sales": [1, 2, 3, 4, 5, 6]}},
        horizon=2,
        evaluate=False,
        include_history=False,
    )
    assert "history" not in result
    stamped = client.forecast(
        "naive",
        {
            "values": {"sales": [1, 2, 3, 4, 5, 6]},
            "timestamps": [
                "2026-01-01T00:00:00",
                "2026-01-01T01:00:00",
                "2026-01-01T02:00:00",
                "2026-01-01T03:00:00",
                "2026-01-01T04:00:00",
                "2026-01-01T05:00:00",
            ],
        },
        horizon=2,
        evaluate=False,
    )
    assert stamped["freq"] == "h"
    assert "2026-01-01T06:00:00" in str(stamped["forecast"][0]["timestamp"])
    with pytest.raises(ClientError) as exc:
        list(client.pull(""))
    assert "missing field" in str(exc.value)


def test_server_closes_http11_connection_promptly(live_server):
    import socket

    server, _store, _url = live_server
    host, port = server.server_address
    connection = socket.create_connection((host, port), timeout=2)
    body = b'{"name": "theta"}'
    connection.sendall(
        (
            f"POST /api/pull HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode("ascii")
        + body
    )
    chunks = []
    while True:
        chunk = connection.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
    connection.close()
    response = b"".join(chunks)
    assert response.startswith(b"HTTP/1.1 200")


def test_server_dict_payload_target_is_honored(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    client = Client(url)
    client.train("theta", str(path), target="sales", horizon=2, save=True)
    result = client.forecast(
        "theta",
        {
            "values": {
                "sales": [100, 101, 102, 103, 104, 105, 106, 107],
                "orders": [10, 12, 14, 16, 18, 20, 22, 24],
            },
            "timestamps": [f"2024-02-{i:02d}" for i in range(1, 9)],
            "target": "orders",
        },
        horizon=2,
        evaluate=False,
    )
    assert result["target"] == "orders"


def test_server_rejects_oversized_body(live_server):
    server, _store, _url = live_server
    host, port = server.server_address
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.putrequest("POST", "/api/forecast")
    connection.putheader("Content-Length", str(10 * 1024 * 1024 + 1))
    connection.endheaders()
    response = connection.getresponse()
    assert response.status == 413
    connection.close()


def test_remote_forecast_no_eval_and_json_safety(live_server, csv_path: Path, capsys):
    _server, _store, url = live_server
    client = Client(url)
    result = client.forecast("theta", str(csv_path), horizon=2, evaluate_=False)
    assert result["metrics"] == {}
    from tfa.cli import main

    assert main(["-H", url, "run", "theta", "-d", str(csv_path), "--no-eval", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metrics"] == {}
    csv = "t,v\n2024-01-01,1\n2024-01-02,\n2024-01-03,3\n"
    info = client.inspect({"csv": csv}, fill="none")
    assert info["missing"] >= 1
    assert "NaN" not in json.dumps(info)
    request = urllib.request.Request(
        url + "/api/inspect",
        data=json.dumps({"csv": csv, "fill": "none"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        raw = response.read().decode("utf-8")
    strict = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert strict["missing"] >= 1


def test_server_rejects_bad_live_options_and_non_dict_params(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "live.csv"
    path.write_text(
        "timestamp,sales\n" + "".join(f"2026-01-01 {i:02d}:00:00,{100 + i}\n" for i in range(24)),
        encoding="utf-8",
    )
    for payload in (
        {"model": "mlp", "source": str(path), "lr": "nan"},
        {"model": "mlp", "source": str(path), "epochs": 1e9},
        {"model": "naive", "source": str(path), "interval": "inf"},
        {"model": "naive", "source": str(path), "max_updates": -1},
    ):
        request = urllib.request.Request(
            url + "/api/live",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400
    for params in ("x", [1]):
        request = urllib.request.Request(
            url + "/api/forecast",
            data=json.dumps({"model": "naive", "values": [1, 2, 3, 4], "params": params}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400
    for params in (
        {"lags": 5000},
        {"hidden": "9999"},
        {"batch_size": 10_000_000},
        {"fourier": 500},
        {"seasonality": 999999},
    ):
        request = urllib.request.Request(
            url + "/api/forecast",
            data=json.dumps({"model": "mlp", "values": list(range(30)), "params": params}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400


def test_server_strict_bool_and_live_option_types(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "live.csv"
    path.write_text(
        "timestamp,sales\n" + "".join(f"2026-01-01 {i:02d}:00:00,{100 + i}\n" for i in range(24)),
        encoding="utf-8",
    )
    cases = [
        ("/api/live", {"model": "naive", "source": str(path), "interval": 0}),
        ("/api/live", {"model": "naive", "source": str(path), "interval": False}),
        ("/api/live", {"model": "naive", "source": str(path), "max_updates": 1.5}),
        ("/api/live", {"model": "naive", "source": str(path), "duration": True}),
        ("/api/live", {"model": "naive", "source": str(path), "retrain": "false"}),
        ("/api/live", {"model": "naive", "source": str(path), "fill": "bogus"}),
        ("/api/live", {"model": "naive", "source": str(path), "emit": "sometimes"}),
        ("/api/live", {"model": "naive", "source": str(path), "market_series": "bogus"}),
        ("/api/create", {"name": "x", "modelfile": "FROM theta\n", "force": "false"}),
        ("/api/create", {"name": "x", "modelfile": "FROM theta\n", "train": "false"}),
        ("/api/forecast", {"model": "naive", "values": [1, 2, 3, 4], "save": "false"}),
        ("/api/forecast", {"model": "naive", "values": [1, 2, 3, 4], "params": []}),
        ("/api/train", {"model": "naive", "values": [1, 2, 3, 4], "save": "false"}),
        ("/api/train", {"model": "mlp", "values": list(range(20)), "epochs": True}),
    ]
    for endpoint, payload in cases:
        request = urllib.request.Request(
            url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400, (endpoint, payload, exc.value.code)


def test_server_non_loopback_host_validation(live_server):
    server, _store, _url = live_server
    host, port = server.server_address
    assert host == "127.0.0.1"
    store = ModelStore(server.runtime.store.root / "other")
    exposed = make_server("0.0.0.0", 0, store=store)
    thread = threading.Thread(target=exposed.serve_forever, daemon=True)
    thread.start()
    exposed_port = exposed.server_address[1]
    try:
        connection = http.client.HTTPConnection("127.0.0.1", exposed_port, timeout=5)
        connection.request(
            "GET",
            "/api/version",
            headers={
                "Host": f"evil.example:{exposed_port}",
                "Origin": f"http://evil.example:{exposed_port}",
            },
        )
        response = connection.getresponse()
        assert response.status == 403
        connection.close()
        connection = http.client.HTTPConnection("127.0.0.1", exposed_port, timeout=5)
        connection.request("GET", "/api/version", headers={"Host": f"127.0.0.1:{exposed_port}"})
        response = connection.getresponse()
        assert response.status == 200
        connection.close()
    finally:
        exposed.shutdown()
        exposed.server_close()
        thread.join(timeout=5)


def test_server_validation_and_session_error_status(live_server, csv_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    for body in (
        {"model": "naive", "values": [1, 2, 3, 4], "horizon": 10001},
        {"model": "naive", "values": [1, 2, 3, 4], "horizon": -1},
        {"model": "naive", "values": [1, 2, 3, 4], "horizon": 1e400},
        {"model": "prophet", "values": list(range(20)), "params": {"changepoints": 500}},
    ):
        request = urllib.request.Request(
            url + "/api/forecast",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400
    with pytest.raises(ClientError) as exc:
        client.forecast("nope-not-real", {"values": [1, 2, 3, 4]})
    assert "unknown model" in str(exc.value)
    with pytest.raises(ClientError):
        client.train("mlp", str(csv_path), horizon=2, epochs=200000, save=False)
    sessions = client.ps()
    assert sessions
    assert all(session["status"] == "error" for session in sessions)


def test_malformed_origin_and_partial_live_headers(live_server):
    server, _store, _url = live_server
    host, port = server.server_address
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.request(
        "GET",
        "/api/version",
        headers={"Origin": f"http://{host}:bad"},
    )
    response = connection.getresponse()
    assert response.status == 403
    connection.close()

    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.putrequest("POST", "/api/live")
    connection.putheader("Host", f"{host}:{port}")
    connection.putheader("Content-Length", "100")
    connection.putheader("Content-Type", "application/json")
    connection.endheaders()
    connection.close()
    time.sleep(0.2)
    client = Client(f"http://{host}:{port}")
    assert not [
        session
        for session in client.ps()
        if session["mode"] == "live" and session["status"] == "running"
    ]


def test_manifest_defaults_applied_on_data_less_forecast(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "missing.csv"
    path.write_text(
        "date,sales\n"
        + "2024-01-01,1\n2024-01-02,2\n2024-01-03,\n2024-01-04,4\n"
        + "2024-01-05,5\n2024-01-06,6\n2024-01-07,7\n2024-01-08,8\n",
        encoding="utf-8",
    )
    client = Client(url)
    client.train("mean", str(path), fill="ffill", horizon=2, save=True)
    result = client.forecast("mean", horizon=2, evaluate=False)
    assert result["values"] == [4.375, 4.375]
    assert result["freq"] == "D"
    supplied = client.forecast("mean", str(path), horizon=2, evaluate=False)
    assert supplied["values"] == [4.375, 4.375]
    inline = "ds,y\n" + "".join(f"2024-01-{i:02d},{i}\n" for i in range(1, 25))
    client.train("theta", {"csv": inline}, horizon=2, save=True)
    with pytest.raises(ClientError, match="no data supplied"):
        client.forecast("theta")


def test_saved_market_model_reload_and_options(live_server, monkeypatch):
    from types import SimpleNamespace

    from tfa import markets

    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=12, freq="D"), name="timestamp")
    calls: list[dict] = []

    def fake_fetch(source, **kwargs):
        calls.append(dict(kwargs))
        frame = pd.DataFrame({"price": np.linspace(0.2, 0.4, 12)}, index=index)
        meta = {
            "provider": "kalshi",
            "title": "Test market",
            "market_type": "binary",
            "series": kwargs.get("series", "price"),
            "multi_series": bool(kwargs.get("candidates")),
        }
        return SimpleNamespace(frame=frame, meta=meta, target=kwargs.get("series", "price"))

    monkeypatch.setattr(markets, "fetch", fake_fetch)
    _server, _store, url = live_server
    client = Client(url)
    url_source = "https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28"
    client.train(
        "naive",
        url_source,
        market_candidates="all",
        market_outcome="no",
        target="price",
        horizon=2,
        save=True,
    )
    saved = client.show("naive")["manifest"]["data"]
    assert saved["time_column"] == "timestamp"
    assert saved["market_options"]["candidates"] == "all"
    assert saved["market_options"]["outcome"] == "no"
    calls.clear()
    result = client.forecast("naive", horizon=2, evaluate=False)
    assert len(result["values"]) == 2
    assert calls and calls[-1]["candidates"] == "all"
    assert calls[-1]["outcome"] == "no"
    calls.clear()
    client.forecast("naive", url_source, horizon=2, evaluate=False)
    assert calls and calls[-1]["candidates"] == "all"
    assert calls[-1]["outcome"] == "no"
    calls.clear()
    client.forecast("naive", horizon=2, evaluate=False, market_series="volume")
    assert calls and calls[-1]["series"] == "volume"
    calls.clear()
    info = client.forecast(
        "naive",
        {
            "values": [1, 2, 3, 4],
            "timestamps": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "time_column": "ts",
        },
        horizon=2,
        evaluate=False,
    )
    assert "2026-01-05" in str(info["forecast"][0]["timestamp"])


def test_data_less_forecast_uses_saved_target(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    client = Client(url)
    client.train("theta", str(path), target="orders", horizon=3, save=True)
    result = client.forecast("theta", horizon=3, evaluate=False)
    assert result["target"] == "orders"
    supplied = client.forecast("theta", str(path), horizon=3, evaluate=False)
    assert supplied["target"] == "orders"
    info = client.inspect(model="theta")
    assert info["targets"] == ["orders"]


def test_inspect_with_supplied_data_uses_saved_defaults(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    client = Client(url)
    client.train("theta", str(path), target="orders", fill="ffill", horizon=2, save=True)
    info = client.inspect(str(path), model="theta")
    assert info["targets"] == ["orders"]
    assert info["fill"] == "ffill"
    overridden = client.inspect(str(path), model="theta", target="sales", fill="drop")
    assert overridden["targets"] == ["sales"]
    assert overridden["fill"] == "drop"


def test_market_series_override_beats_saved_target(live_server, monkeypatch):
    from types import SimpleNamespace

    from tfa import markets

    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=12, freq="D"), name="timestamp")

    def fake_fetch(source, **kwargs):
        frame = pd.DataFrame(
            {
                "price": np.linspace(0.4, 0.5, 12),
                "volume": np.linspace(1000, 2200, 12),
            },
            index=index,
        )
        meta = {
            "provider": "kalshi",
            "title": "Test",
            "series": kwargs.get("series", "price"),
        }
        return SimpleNamespace(frame=frame, meta=meta, target=kwargs.get("series", "price"))

    monkeypatch.setattr(markets, "fetch", fake_fetch)
    _server, _store, url = live_server
    client = Client(url)
    source = "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-24dec31-t71"
    client.train("naive", source, target="price", horizon=2, save=True)
    result = client.forecast("naive", horizon=2, evaluate=False, market_series="volume")
    assert result["target"] == "volume"
    assert result["values"] == [2200.0, 2200.0]


def test_server_dict_source_merges_market_options(live_server, monkeypatch):
    from types import SimpleNamespace

    from tfa import markets

    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=12, freq="D"), name="timestamp")
    calls: list[dict] = []

    def fake_fetch(source, **kwargs):
        calls.append(dict(kwargs))
        frame = pd.DataFrame(
            {
                "price": np.linspace(0.4, 0.5, 12),
                "volume": np.linspace(1000, 2200, 12),
            },
            index=index,
        )
        meta = {"provider": "kalshi", "title": "Test", "series": kwargs.get("series", "price")}
        return SimpleNamespace(frame=frame, meta=meta, target=kwargs.get("series", "price"))

    monkeypatch.setattr(markets, "fetch", fake_fetch)
    _server, _store, url = live_server
    client = Client(url)
    source = "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-24dec31-t71"
    result = client.forecast(
        "naive",
        {"data": {"source": source}, "market_series": "volume"},
        horizon=2,
        evaluate=False,
    )
    assert calls and calls[-1]["series"] == "volume"
    assert result["target"] == "volume"


def test_mixed_case_target_and_values_time_column(live_server, csv_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    result = client.forecast("theta", str(csv_path), target="SALES", horizon=2)
    assert result["target"] == "sales"
    stamped = client.forecast(
        "naive",
        {
            "values": [1, 2, 3, 4],
            "timestamps": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "time_column": "ts",
        },
        horizon=2,
        evaluate=False,
    )
    assert stamped["freq"] == "D"
    assert "2026-01-05" in str(stamped["forecast"][0]["timestamp"])


def test_delete_error_statuses(live_server):
    _server, store, url = live_server
    store.create("keep", "naive")
    for payload, code in (
        ({"name": "missing"}, 404),
        ({"name": ["keep"]}, 400),
        ({}, 400),
    ):
        request = urllib.request.Request(
            url + "/api/delete",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="DELETE",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == code
    assert store.exists("keep")


def test_show_survives_invalid_modelfile_bytes(live_server):
    _server, store, url = live_server
    store.create("keep", "naive")
    (store.path_for("keep") / "Modelfile").write_bytes(b"\xff\xfe")
    info = Client(url).show("keep")
    assert info["manifest"]["name"] == "keep:latest"
    assert "modelfile" in info


def test_delete_unknown_endpoint_does_not_delete(live_server):
    _server, store, url = live_server
    store.create("keep", "naive")
    request = urllib.request.Request(
        url + "/api/unknown",
        data=json.dumps({"name": "keep"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="DELETE",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 404
    assert store.exists("keep")
    assert Client(url).delete("keep")["model"] == "keep:latest"


def test_non_string_model_names_rejected(live_server):
    _server, _store, url = live_server
    for endpoint, payload in (
        ("/api/show", {"name": 123}),
        ("/api/show", {"name": ["theta"]}),
        ("/api/forecast", {"model": {"x": 1}, "values": [1, 2, 3]}),
        ("/api/inspect", {"model": ["theta"]}),
    ):
        request = urllib.request.Request(
            url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400
        assert "error" in json.loads(exc.value.read().decode("utf-8"))


def test_server_rejects_stdin_and_directory_sources(live_server, tmp_path: Path):
    _server, _store, url = live_server
    client = Client(url)
    with pytest.raises(ClientError) as exc:
        client.forecast("naive", "-", horizon=2, evaluate=False)
    assert "400" in str(exc.value)
    assert "stdin" in str(exc.value).lower()
    with pytest.raises(ClientError) as exc:
        client.inspect(str(tmp_path))
    assert "400" in str(exc.value)
    cases = [
        ("/api/forecast", {"model": "naive", "data": {"source": {"source": "-"}}}),
        ("/api/inspect", {"data": {"source": {"source": "-"}}}),
        ("/api/live", {"model": "naive", "source": {"source": {"source": "-"}}}),
        (
            "/api/create",
            {
                "name": "bad",
                "modelfile": "FROM theta\n",
                "data": {"source": {"source": "-"}},
            },
        ),
        (
            "/api/create",
            {"name": "bad", "modelfile": "FROM theta\n", "data": str(tmp_path)},
        ),
        (
            "/api/create",
            {"name": "bad", "modelfile": "FROM theta\n", "params": ["x"]},
        ),
        (
            "/api/create",
            {
                "name": "bad",
                "modelfile": "FROM theta\n",
                "data": str(tmp_path / "missing.csv"),
            },
        ),
    ]
    deep: object = "-"
    for _ in range(21):
        deep = {"source": deep}
    cases.append(("/api/forecast", {"model": "naive", "data": deep}))
    cases.append(("/api/inspect", {"data": deep}))
    for endpoint, payload in cases:
        request = urllib.request.Request(
            url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400, (endpoint, payload, exc.value.code)


def test_client_payload_dicts_and_explicit_kwargs(live_server):
    _server, _store, url = live_server
    client = Client(url)
    records = client.forecast(
        "naive",
        {
            "records": [
                {"timestamp": "2024-01-01", "y": 1.0},
                {"timestamp": "2024-01-02", "y": 2.0},
                {"timestamp": "2024-01-03", "y": 3.0},
                {"timestamp": "2024-01-04", "y": 4.0},
            ]
        },
        horizon=2,
        evaluate=False,
    )
    assert records["target"] == "y"
    table = client.forecast(
        "naive",
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "y": [1.0, 2.0, 3.0, 4.0],
        },
        horizon=2,
        evaluate=False,
    )
    assert table["target"] == "y"
    explicit = client.forecast(
        "theta",
        {
            "values": {
                "sales": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                "orders": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            },
            "timestamps": [f"2024-02-{i:02d}" for i in range(1, 9)],
            "target": "sales",
        },
        target="orders",
        horizon=2,
        evaluate=False,
    )
    assert explicit["target"] == "orders"


def test_live_api_validates_before_headers(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "live.csv"
    path.write_text(
        "timestamp,sales\n" + "".join(f"2026-01-01 {i:02d}:00:00,{100 + i}\n" for i in range(24)),
        encoding="utf-8",
    )
    cases = [
        {"model": "naive", "source": str(tmp_path)},
        {"model": "naive", "source": str(tmp_path / "missing.csv")},
        {"model": "naive", "source": str(path), "market_limit": "abc"},
        {"model": "naive", "source": str(path), "market_candidates": "bad"},
        {"model": "naive", "source": str(path), "target": ["sales"]},
        {"model": "naive", "source": str(path), "market_interval": "2h"},
        {"model": "naive", "source": str(path), "market_outcome": 5},
        {"model": "naive", "source": str(path), "freq": ["D"]},
        {"model": "naive", "source": str(path), "time_column": 5},
    ]
    for payload in cases:
        request = urllib.request.Request(
            url + "/api/live",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400, (payload, exc.value.code)


def test_deep_payload_rejected(live_server):
    _server, _store, url = live_server
    deep: object = {"values": [1, 2, 3, 4]}
    for _ in range(30):
        deep = {"data": deep}
    payload = {"model": "naive", "data": deep}
    request = urllib.request.Request(
        url + "/api/forecast",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 400

    raw = b'{"model":"naive","values":' + b"[" * 1500 + b"1" + b"]" * 1500 + b"}"
    request = urllib.request.Request(
        url + "/api/forecast",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 400

    deep_params: object = 1
    for _ in range(120):
        deep_params = {"x": deep_params}
    request = urllib.request.Request(
        url + "/api/forecast",
        data=json.dumps({"model": "naive", "values": [1, 2, 3], "params": deep_params}).encode(
            "utf-8"
        ),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request, timeout=5)
    assert exc.value.code == 400


def test_create_resolves_data_relative_to_base_dir(live_server, tmp_path: Path):
    _server, _store, url = live_server
    data = tmp_path / "data.csv"
    data.write_text(
        "date,y\n" + "".join(f"2024-01-{i:02d},{i}\n" for i in range(1, 20)),
        encoding="utf-8",
    )
    client = Client(url)
    events = list(
        client.create(
            "relbase",
            "FROM theta\nTARGET y\nHORIZON 2\n",
            data="data.csv",
            base_dir=str(tmp_path),
            train=True,
        )
    )
    assert any(event.get("success") for event in events)
    assert client.show("relbase")["manifest"]["state_file"] == "weights.npz"

    payload = {
        "name": "relwrap",
        "modelfile": "FROM theta\nHORIZON 2\n",
        "data": {"source": "data.csv", "target": "y"},
        "base_dir": str(tmp_path),
    }
    request = urllib.request.Request(
        url + "/api/create",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        body = response.read().decode("utf-8")
    assert '"success": true' in body
    assert client.show("relwrap")["manifest"]["state_file"] == "weights.npz"


def test_path_expansion_errors_return_400(live_server):
    _server, _store, url = live_server
    bad = "~nosuchuser_tfa_xyz/a.csv"
    for endpoint, payload in (
        ("/api/forecast", {"model": "naive", "source": bad}),
        ("/api/live", {"model": "naive", "source": bad}),
        ("/api/create", {"name": "bad", "modelfile": "FROM theta\n", "data": bad}),
    ):
        request = urllib.request.Request(
            url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=5)
        assert exc.value.code == 400, (endpoint, exc.value.code)


def test_tags_survive_corrupt_manifest_json(live_server):
    _server, store, url = live_server
    store.create("theta", "naive")
    manifest = store.path_for("theta") / "manifest.json"
    manifest.write_text('{"name": "theta:latest", "x": ' + "9" * 5000 + "}", encoding="utf-8")
    assert Client(url).tags() == []


def test_saved_freq_not_injected_over_timestamps(live_server, tmp_path: Path):
    _server, _store, url = live_server
    path = tmp_path / "hourly.csv"
    stamps = pd.date_range("2024-01-01", periods=30, freq="h")
    path.write_text(
        "timestamp,sales\n"
        + "".join(f"{stamp:%Y-%m-%d %H:%M:%S},{100 + i}\n" for i, stamp in enumerate(stamps)),
        encoding="utf-8",
    )
    client = Client(url)
    client.train("theta", str(path), freq="D", horizon=2, save=True)
    inferred = client.forecast("theta", horizon=2, evaluate=False)
    assert inferred["freq"] == "h"
    values_only = client.forecast(
        "theta", {"values": [1, 2, 3, 4, 5, 6]}, horizon=2, evaluate=False
    )
    assert values_only["freq"] == "D"


def test_server_tampered_state_returns_400(live_server):
    _server, store, url = live_server
    store.create("theta", "naive")
    manifest = store.path_for("theta") / "manifest.json"
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    raw["state"] = {"params": "x"}
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    client = Client(url)
    with pytest.raises(ClientError) as exc:
        client.forecast("theta", {"values": [1, 2, 3, 4]}, horizon=2)
    assert "400" in str(exc.value)


def test_duplicate_server_create(live_server):
    _server, store, url = live_server
    store.create("dupe", "theta")
    client = Client(url)
    with pytest.raises(ClientError):
        list(client.create("dupe", "FROM theta\n", train=False))
