from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tfa.cli import main


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("TFA_HOME", str(home))
    monkeypatch.delenv("TFA_HOST", raising=False)
    return home


def _json(capsys):
    captured = capsys.readouterr()
    return json.loads(captured.out)


def test_version(capsys):
    assert main(["version"]) == 0
    assert "tfa 0.1.0" in capsys.readouterr().out


def test_data_json(csv_path: Path, capsys):
    assert main(["data", str(csv_path), "--json"]) == 0
    payload = _json(capsys)
    assert payload["rows"] == 96
    assert payload["targets"] == ["sales"]


def test_run_json_auto_pull(csv_path: Path, capsys):
    code = main(
        [
            "run",
            "theta",
            "-d",
            str(csv_path),
            "--horizon",
            "4",
            "--json",
        ]
    )
    assert code == 0
    payload = _json(capsys)
    assert payload["model"] == "theta:latest"
    assert len(payload["values"]) == 4
    assert payload["metrics"]["mase"] >= 0


def test_run_no_fit_no_eval(csv_path: Path, capsys):
    # no stored weights -> --no-fit must fail cleanly
    code = main(["run", "theta", "-d", str(csv_path), "--no-fit", "--json"])
    assert code == 1
    assert "no stored weights" in capsys.readouterr().err.lower()
    assert main(["run", "mean", "-d", str(csv_path), "--no-eval", "--json"]) == 0
    payload = _json(capsys)
    assert payload["metrics"] == {}


def test_run_bars_chart(csv_path: Path, capsys):
    code = main(
        [
            "run",
            "theta",
            "-d",
            str(csv_path),
            "--horizon",
            "4",
            "--chart",
            "bars",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "▇" in out
    assert "forecast" in out.lower()


def test_train_list_show_and_run_saved(csv_path: Path, capsys):
    code = main(
        [
            "train",
            "theta",
            "-d",
            str(csv_path),
            "--target",
            "sales",
            "--horizon",
            "5",
            "--holdout",
            "0.2",
            "--json",
        ]
    )
    assert code == 0
    trained = _json(capsys)
    assert trained["model"] == "theta:latest"
    assert trained["metrics"]["holdout"] == 19

    assert main(["list", "--json"]) == 0
    listing = _json(capsys)
    assert listing[0]["name"] == "theta:latest"
    assert listing[0]["target"] == "sales"

    assert main(["show", "theta", "--json"]) == 0
    shown = _json(capsys)
    assert shown["manifest"]["engine"] == "theta"
    assert shown["engine"]["fitted"] is True

    assert main(["run", "theta", "--horizon", "3", "--json"]) == 0
    forecast = _json(capsys)
    assert len(forecast["values"]) == 3


def test_pull_catalog_copy_rm(csv_path: Path, capsys):
    assert main(["pull", "holt_winters", "--json"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(event.get("success") for event in events)

    assert main(["catalog", "--native", "--json"]) == 0
    models = _json(capsys)
    assert len(models) >= 17
    assert all(model["backend"] == "builtin" for model in models)

    assert main(["cp", "holt_winters", "copy"]) == 0
    capsys.readouterr()
    assert main(["list", "--json"]) == 0
    names = {manifest["name"] for manifest in _json(capsys)}
    assert "copy:latest" in names

    assert main(["rm", "copy", "--yes"]) == 0
    capsys.readouterr()
    assert main(["list", "--json"]) == 0
    names = {manifest["name"] for manifest in _json(capsys)}
    assert "copy:latest" not in names


def test_create_from_modelfile(csv_path: Path, tmp_path: Path, capsys):
    recipe = tmp_path / "recipe.Modelfile"
    recipe.write_text(f"FROM theta\nHORIZON 4\nTARGET sales\nTRAIN {csv_path}\n", encoding="utf-8")
    assert main(["create", "recipe", "-f", str(recipe), "--json"]) == 0
    payload = _json(capsys)
    assert payload["manifest"]["name"] == "recipe:latest"
    assert main(["show", "recipe", "--json"]) == 0
    assert _json(capsys)["manifest"]["state_file"] == "weights.npz"


def test_ps_and_empty_list(capsys):
    assert main(["ps", "--json"]) == 0
    assert _json(capsys) == []
    assert main(["list", "--json"]) == 0
    assert _json(capsys) == []


def test_table_rendering(csv_path: Path, capsys):
    assert main(["train", "theta", "-d", str(csv_path), "--horizon", "3"]) == 0
    capsys.readouterr()
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "theta:latest" in out
    assert "MASE" in out
    assert main(["show", "theta"]) == 0
    out = capsys.readouterr().out
    assert "name" in out and "theta:latest" in out
    assert main(["data", str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert "sales" in out


def test_inline_training_does_not_persist_fake_source(tmp_path: Path, capsys):
    rows = ["ds,y"] + [f"2024-01-{i:02d},{i}" for i in range(1, 25)]
    inline = "\n".join(rows)
    assert main(["train", "theta", "-d", inline, "--horizon", "3", "--json"]) == 0
    capsys.readouterr()
    assert main(["show", "theta", "--json"]) == 0
    shown = _json(capsys)
    assert shown["manifest"]["data"]["source"] == ""
    capsys.readouterr()
    assert main(["run", "theta", "--json"]) == 1
    assert "no saved data source" in capsys.readouterr().err.lower()


def test_manifest_fill_and_time_column_defaults(tmp_path: Path, capsys):
    path = tmp_path / "missing.csv"
    path.write_text(
        "date,sales\n"
        + "2024-01-01,1\n2024-01-02,2\n2024-01-03,\n2024-01-04,4\n"
        + "2024-01-05,5\n2024-01-06,6\n2024-01-07,7\n2024-01-08,8\n",
        encoding="utf-8",
    )
    assert (
        main(["train", "mean", "-d", str(path), "--fill", "ffill", "--horizon", "2", "--json"]) == 0
    )
    capsys.readouterr()
    assert main(["show", "mean", "--json"]) == 0
    manifest = _json(capsys)["manifest"]
    assert manifest["data"]["fill"] == "ffill"
    assert manifest["data"]["time_column"] == "date"
    capsys.readouterr()
    assert main(["run", "mean", "--json"]) == 0
    payload = _json(capsys)
    assert payload["values"] == [4.375, 4.375]
    capsys.readouterr()
    assert main(["run", "mean", "-d", str(path), "--json"]) == 0
    supplied = _json(capsys)
    assert supplied["values"] == [4.375, 4.375]


def test_data_less_run_infers_timestamps_despite_saved_freq(tmp_path: Path, capsys):
    path = tmp_path / "hourly.csv"
    stamps = pd.date_range("2024-01-01", periods=30, freq="h")
    path.write_text(
        "timestamp,sales\n"
        + "".join(f"{stamp:%Y-%m-%d %H:%M:%S},{100 + i}\n" for i, stamp in enumerate(stamps)),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "train",
                "theta",
                "-d",
                str(path),
                "--freq",
                "D",
                "--horizon",
                "2",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["run", "theta", "--json"]) == 0
    payload = _json(capsys)
    assert payload["freq"] == "h"


def test_manifest_saved_target_and_live_market_flags(tmp_path: Path, monkeypatch, capsys):
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from tfa import markets

    path = tmp_path / "multi.csv"
    path.write_text(
        "date,sales,orders\n"
        + "".join(f"2024-01-{i:02d},{100 + i},{10 + i * 2}\n" for i in range(1, 29)),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "train",
                "theta",
                "-d",
                str(path),
                "--target",
                "orders",
                "--horizon",
                "3",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["run", "theta", "--json"]) == 0
    forecast = _json(capsys)
    assert forecast["target"] == "orders"
    assert len(forecast["values"]) == 3
    capsys.readouterr()
    assert main(["run", "theta", "-d", str(path), "--json"]) == 0
    supplied = _json(capsys)
    assert supplied["target"] == "orders"

    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=12, freq="D"), name="timestamp")
    calls: list[dict] = []

    def fake_fetch(source, **kwargs):
        calls.append(dict(kwargs))
        frame = pd.DataFrame({"price": np.linspace(0.2, 0.4, 12)}, index=index)
        meta = {"provider": "kalshi", "title": "Test", "series": kwargs.get("series", "price")}
        return SimpleNamespace(frame=frame, meta=meta, target=kwargs.get("series", "price"))

    monkeypatch.setattr(markets, "fetch", fake_fetch)
    url = "https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28"
    code = main(
        [
            "live",
            "naive",
            "-d",
            url,
            "--market-series",
            "price",
            "--market-candidates",
            "4",
            "--interval",
            "0.05",
            "--duration",
            "0.1",
            "--no-retrain",
            "--no-save",
            "--json",
        ]
    )
    assert code == 0
    assert calls and calls[0]["candidates"] == 4
    assert calls[0]["series"] == "price"


def test_manifest_market_options_and_cli_override(monkeypatch, capsys):
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    from tfa import markets

    index = pd.DatetimeIndex(pd.date_range("2026-01-01", periods=12, freq="D"), name="timestamp")
    calls: list[dict] = []

    def fake_fetch(source, **kwargs):
        calls.append(dict(kwargs))
        frame = pd.DataFrame({"price": np.linspace(0.2, 0.4, 12)}, index=index)
        meta = {"provider": "kalshi", "title": "Test", "series": kwargs.get("series", "price")}
        return SimpleNamespace(frame=frame, meta=meta, target=kwargs.get("series", "price"))

    monkeypatch.setattr(markets, "fetch", fake_fetch)
    url = "https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28"
    assert (
        main(
            [
                "train",
                "naive",
                "-d",
                url,
                "--market-outcome",
                "no",
                "--market-candidates",
                "all",
                "--target",
                "price",
                "--horizon",
                "2",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    calls.clear()
    assert main(["run", "naive", "--market-series", "volume", "--json"]) == 0
    capsys.readouterr()
    assert calls and calls[-1]["series"] == "volume"
    assert calls[-1]["outcome"] == "no"
    assert calls[-1]["candidates"] == "all"


def test_create_local_data_path_resolves_from_cwd(tmp_path: Path, monkeypatch, capsys):
    data = tmp_path / "data.csv"
    data.write_text(
        "date,y\n" + "".join(f"2024-01-{i:02d},{i}\n" for i in range(1, 16)),
        encoding="utf-8",
    )
    subdir = tmp_path / "recipes"
    subdir.mkdir()
    recipe = subdir / "recipe.Modelfile"
    recipe.write_text("FROM theta\nTARGET y\nHORIZON 2\n", encoding="utf-8")
    decoy = subdir / "data.csv"
    decoy.write_text(
        "date,y\n" + "".join(f"2024-01-{i:02d},{100 + i}\n" for i in range(1, 16)),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            [
                "create",
                "recipe",
                "-f",
                "recipes/recipe.Modelfile",
                "-d",
                "data.csv",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["show", "recipe", "--json"]) == 0
    shown = _json(capsys)
    assert shown["manifest"]["data"]["source"] == str(data.resolve())
    assert shown["manifest"]["target"] == "y"

    data.unlink()
    capsys.readouterr()
    assert (
        main(
            [
                "create",
                "missing-data",
                "-f",
                "recipes/recipe.Modelfile",
                "-d",
                "data.csv",
                "--json",
            ]
        )
        == 1
    )
    assert str(data.resolve()) in capsys.readouterr().err
    assert not (tmp_path / "home" / "models" / "missing-data" / "latest").exists()


def test_remote_cli_resolves_local_data_paths(tmp_path: Path, monkeypatch, capsys):
    from tfa.cli import _client_source

    data = tmp_path / "data.csv"
    data.write_text("date,y\n2024-01-01,1\n2024-01-02,2\n", encoding="utf-8")
    recipe = tmp_path / "recipe.Modelfile"
    recipe.write_text("FROM theta\nTRAIN data.csv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert _client_source("data.csv") == str(data.resolve())
    assert _client_source("missing.csv") == str((tmp_path / "missing.csv").resolve())
    assert _client_source("https://example.com/x.csv") == "https://example.com/x.csv"
    assert _client_source("date,y\n2024-01-01,1") == "date,y\n2024-01-01,1"
    assert _client_source("-") == "-"

    calls: list[tuple[str, object]] = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def forecast(self, model, data=None, **kwargs):
            calls.append(("forecast", data))
            return {"model": model, "values": [1.0], "target": "y"}

        def train(self, model, data=None, **kwargs):
            calls.append(("train", data))
            return {"model": model, "values": [1.0], "target": "y"}

        def inspect(self, data=None, **kwargs):
            calls.append(("inspect", data))
            return {"rows": 2, "targets": ["y"], "source": "x", "head": []}

        def create(self, name, modelfile, **kwargs):
            calls.append(("create", kwargs.get("data")))
            yield {"status": "success", "model": name, "success": True}

    monkeypatch.setattr("tfa.cli.Client", FakeClient)
    create_calls: list[object] = []

    class CaptureClient(FakeClient):
        def create(self, name, modelfile, **kwargs):
            create_calls.append(kwargs.get("base_dir"))
            yield from super().create(name, modelfile, **kwargs)

    monkeypatch.setattr("tfa.cli.Client", CaptureClient)
    assert main(["-H", "http://daemon", "run", "theta", "-d", "data.csv", "--json"]) == 0
    capsys.readouterr()
    assert main(["-H", "http://daemon", "data", "data.csv", "--json"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "-H",
                "http://daemon",
                "create",
                "recipe",
                "-f",
                "recipe.Modelfile",
                "-d",
                "data.csv",
                "--no-train",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert calls == [
        ("forecast", str(data.resolve())),
        ("inspect", str(data.resolve())),
        ("create", str(data.resolve())),
    ]
    assert create_calls == [str(tmp_path.resolve())]


def test_unknown_home_user_reports_clean_error(monkeypatch, capsys):
    monkeypatch.setenv("TFA_HOME", "~nosuchuser_tfa_xyz/.tfa")
    assert main(["list"]) == 1
    captured = capsys.readouterr()
    assert "Error:" in captured.err
    assert "Traceback" not in captured.err


def test_errors(csv_path: Path, capsys):
    assert main(["run", "definitely-not-real", "-d", str(csv_path)]) == 1
    assert "unknown model" in capsys.readouterr().err.lower()
    assert main(["data", "/tmp/definitely-missing.csv"]) == 1
    assert "not found" in capsys.readouterr().err.lower()
    assert main(["rm", "missing", "--yes"]) == 1
    assert "not found" in capsys.readouterr().err.lower()
    assert main(["run", "theta", "-d", str(csv_path), "--param", "bad"]) == 1
    assert "param" in capsys.readouterr().err.lower()
    with pytest.raises(SystemExit) as exc:
        main(["nonsense"])
    assert exc.value.code == 2


def test_parse_candidates_accepts_counts_and_all():
    from tfa.cli import _parse_candidates

    assert _parse_candidates(None) is None
    assert _parse_candidates("all") == "all"
    assert _parse_candidates("0") == "all"
    assert _parse_candidates("4") == 4
    assert _parse_candidates(" 2 ") == 2
    with pytest.raises(ValueError):
        _parse_candidates("many")
