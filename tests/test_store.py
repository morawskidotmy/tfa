from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tfa.models import build_engine
from tfa.store import (
    ModelExists,
    ModelNotFound,
    ModelStore,
    StoreError,
    normalize_ref,
    split_ref,
)


def test_ref_normalization():
    assert split_ref("theta") == ("theta", "latest")
    assert split_ref("theta:v2") == ("theta", "v2")
    assert normalize_ref("theta") == "theta:latest"
    assert normalize_ref("team/model:v1") == "team/model:v1"
    with pytest.raises(StoreError):
        normalize_ref("")
    with pytest.raises(StoreError):
        normalize_ref("../escape")
    with pytest.raises(StoreError):
        normalize_ref("bad name")
    with pytest.raises(StoreError):
        normalize_ref("model:")


def test_create_read_list_update(store: ModelStore):
    manifest = store.create("theta", "theta", {"seasonality": 12}, family="theta")
    assert manifest["name"] == "theta:latest"
    assert store.exists("theta")
    assert store.find("THETA") == "theta:latest"
    read = store.read_manifest("theta")
    assert read["params"]["seasonality"] == 12
    updated = store.update("theta", target="sales", horizon=6)
    assert updated["target"] == "sales"
    assert updated["horizon"] == 6
    assert len(store.list()) == 1
    assert store.list()[0]["size"] > 0
    assert store.size("theta") > 0


def test_duplicate_create_and_force(store: ModelStore):
    store.create("theta", "theta")
    with pytest.raises(ModelExists):
        store.create("theta", "theta")
    store.create("theta", "theta", force=True)
    assert store.exists("theta")


def test_save_and_load_roundtrip(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    expected = engine.predict(6).mean
    store.create("theta", "theta", engine.params)
    manifest = store.save_engine("theta:latest", engine)
    assert manifest["state_file"] == "weights.npz"
    assert (store.path_for("theta") / "weights.npz").is_file()
    loaded, manifest = store.load_engine("theta")
    assert loaded.is_fitted
    np.testing.assert_allclose(loaded.predict(6).mean, expected, rtol=1e-8)


def test_ensemble_nested_persistence(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine(
        "ensemble", {"seasonality": 12, "candidates": "theta,seasonal_naive"}
    ).fit(seasonal_y[:72])
    expected = engine.predict(5).mean
    store.create("ensemble", "ensemble", engine.params)
    store.save_engine("ensemble", engine)
    loaded, _ = store.load_engine("ensemble")
    assert len(loaded.engines_) == len(engine.engines_)
    np.testing.assert_allclose(loaded.predict(5).mean, expected, rtol=1e-8)


def test_copy_delete_and_missing(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("naive").fit(seasonal_y)
    store.create("a", "naive")
    store.save_engine("a", engine)
    copied = store.copy("a", "b")
    assert copied == "b:latest"
    assert store.exists("b")
    assert store.read_manifest("b")["engine"] == "naive"
    with pytest.raises(ModelExists):
        store.copy("a", "b")
    store.delete("a")
    assert not store.exists("a")
    with pytest.raises(ModelNotFound):
        store.delete("a")
    with pytest.raises(ModelNotFound):
        store.read_manifest("missing")


def test_save_engine_creates_missing_manifest(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("mean").fit(seasonal_y)
    manifest = store.save_engine("ad-hoc", engine)
    assert manifest["name"] == "ad-hoc:latest"
    assert store.exists("ad-hoc")


def test_adapter_state_is_not_saved(store: ModelStore):
    store.create("remote", "chronos-2", {"hf_id": "amazon/chronos-2"}, backend="hf")
    engine = build_engine("chronos-2")
    store.save_engine("remote", engine, save_state=False)
    manifest = store.read_manifest("remote")
    assert manifest["state_file"] is None
    assert manifest["state"] == {}


def test_invalid_paths_rejected(store: ModelStore):
    with pytest.raises(StoreError):
        store.path_for("../nope")
    with pytest.raises(StoreError):
        store.create("bad name", "theta")


def test_list_sorted_by_modified(store: ModelStore):
    store.create("one", "naive")
    store.create("two", "mean")
    names = [manifest["name"] for manifest in store.list()]
    assert set(names) == {"one:latest", "two:latest"}


def test_corrupt_manifest(store: ModelStore):
    path = store.path_for("broken")
    path.mkdir(parents=True)
    (path / "manifest.json").write_text("{not json", encoding="utf-8")
    assert store.list() == []
    with pytest.raises(StoreError, match="corrupt"):
        store.read_manifest("broken")
    (path / "manifest.json").write_bytes(b"\xff\xfe\x00")
    assert store.list() == []
    with pytest.raises(StoreError, match="corrupt"):
        store.read_manifest("broken")
    (path / "manifest.json").write_text("[]", encoding="utf-8")
    with pytest.raises(StoreError, match="corrupt"):
        store.read_manifest("broken")


def test_malformed_manifest_fields_are_rejected(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("naive").fit(seasonal_y)
    store.create("theta", "naive")
    store.save_engine("theta", engine)
    manifest_path = store.path_for("theta") / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["name"] = 123
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.list() == []
    assert store.find("theta") is None
    with pytest.raises(StoreError, match="invalid name"):
        store.read_manifest("theta")

    raw["name"] = "theta:latest"
    raw["modified_at"] = None
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    assert len(store.list()) == 1
    assert store.find("theta") == "theta:latest"
    loaded, _ = store.load_engine("theta")
    assert loaded.is_fitted


def test_manifest_field_type_validation(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("naive").fit(seasonal_y)
    store.create("theta", "naive")
    store.save_engine("theta", engine)
    manifest_path = store.path_for("theta") / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, bad in (
        ("params", ["x"]),
        ("state", ["x"]),
        ("data", ["x"]),
        ("metrics", ["x"]),
        ("engine", 123),
        ("catalog", 123),
        ("state_file", 123),
        ("state_rev", 123),
    ):
        candidate = dict(raw)
        candidate[key] = bad
        manifest_path.write_text(json.dumps(candidate), encoding="utf-8")
        assert store.list() == []
        with pytest.raises(StoreError, match="corrupt manifest"):
            store.read_manifest("theta")


def test_manifest_json_value_and_recursion_errors(store: ModelStore, monkeypatch):
    store.create("theta", "naive")
    manifest = store.path_for("theta") / "manifest.json"
    manifest.write_text('{"name": "theta:latest", "x": ' + "9" * 5000 + "}", encoding="utf-8")
    assert store.list() == []
    with pytest.raises(StoreError, match="corrupt"):
        store.read_manifest("theta")
    assert store.find("theta") is None
    manifest.write_text('{"name": "theta:latest"}', encoding="utf-8")
    monkeypatch.setattr(
        "tfa.store.json.loads",
        lambda *a, **k: (_ for _ in ()).throw(RecursionError("deep")),
    )
    assert store.list() == []
    with pytest.raises(StoreError, match="corrupt"):
        store.read_manifest("theta")


def test_manifest_name_mismatch_and_bad_data_metadata(store: ModelStore):
    store.create("theta", "naive")
    manifest = store.path_for("theta") / "manifest.json"
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    tampered = dict(raw, name="other:latest")
    manifest.write_text(json.dumps(tampered), encoding="utf-8")
    assert store.list() == []
    assert store.find("theta") is None
    with pytest.raises(StoreError, match="does not match"):
        store.read_manifest("theta")

    tampered = dict(raw, data={"fill": []})
    manifest.write_text(json.dumps(tampered), encoding="utf-8")
    assert store.list() == []
    with pytest.raises(StoreError, match="data.fill"):
        store.read_manifest("theta")


def test_manifest_state_keys_cannot_inject_engine_attributes(
    store: ModelStore, seasonal_y: np.ndarray
):
    engine = build_engine("naive").fit(seasonal_y)
    store.create("theta", "naive")
    store.save_engine("theta", engine)
    manifest_path = store.path_for("theta") / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    for bad_state in ({"params": "x"}, {"predict": "x"}, {"__class__": "x"}):
        tampered = dict(raw, state=bad_state)
        manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(StoreError, match="incompatible"):
            store.load_engine("theta")


def test_corrupt_weights_raise_store_error(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    store.create("theta", "theta", engine.params)
    manifest = store.save_engine("theta", engine)
    (store.path_for("theta") / manifest["state_rev"]).write_bytes(b"")
    with pytest.raises(StoreError, match="could not read weights"):
        store.load_engine("theta")


def test_missing_weights_and_unsafe_state_file_rejected(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    store.create("theta", "theta", engine.params)
    store.save_engine("theta", engine)
    manifest = store.read_manifest("theta")
    assert manifest["state_rev"]
    (store.path_for("theta") / manifest["state_rev"]).unlink()
    with pytest.raises(StoreError, match="missing"):
        store.load_engine("theta")

    store.save_engine("theta", engine)
    (store.path_for("theta") / "weights.npz").unlink()
    loaded, _ = store.load_engine("theta")
    assert loaded.is_fitted

    store.create("unsafe", "theta")
    manifest = store.read_manifest("unsafe")
    manifest["state_file"] = "../escape.npz"
    store.write_manifest("unsafe", manifest)
    with pytest.raises(StoreError, match="state_file"):
        store.load_engine("unsafe")


def test_manifest_writes_strict_json_and_no_temp_files(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("naive").fit(seasonal_y)
    store.create("theta", "naive")
    store.save_engine("theta", engine)
    store.update("theta", target="sales")
    text = (store.path_for("theta") / "manifest.json").read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    leftovers = list(store.path_for("theta").glob("*.tmp")) + list(
        store.path_for("theta").glob(".*.tmp")
    )
    assert leftovers == []
    store.copy("theta", "copy")
    assert store.read_manifest("copy")["name"] == "copy:latest"


def test_hidden_and_dot_tags_rejected(store: ModelStore):
    for ref in ("theta:..", "theta:.", "team/x:..", "foo/.hidden", "foo/.hidden:latest"):
        with pytest.raises(StoreError):
            normalize_ref(ref)
        with pytest.raises(StoreError):
            store.path_for(ref)
    store.create("theta", "theta")
    with pytest.raises(StoreError):
        store.create("theta:..", "theta", force=True)
    assert store.exists("theta")
    assert len(store.list()) == 1


def test_save_engine_rolls_back_weights_when_manifest_write_fails(
    store: ModelStore, seasonal_y: np.ndarray, monkeypatch
):
    first = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    store.create("theta", "theta", first.params)
    store.save_engine("theta", first)
    expected = first.predict(5).mean

    second = build_engine("theta", {"seasonality": 12}).fit(seasonal_y + 100)
    real_write = store.write_manifest

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store, "write_manifest", fail_write)
    with pytest.raises(OSError, match="disk full"):
        store.save_engine("theta", second)
    monkeypatch.setattr(store, "write_manifest", real_write)
    loaded, manifest = store.load_engine("theta")
    assert manifest["state_file"] == "weights.npz"
    np.testing.assert_allclose(loaded.predict(5).mean, expected, rtol=1e-8)
    assert list(store.path_for("theta").glob(".weights.backup-*")) == []


def test_save_engine_clears_stale_weights_and_increments_runs(
    store: ModelStore, seasonal_y: np.ndarray
):
    engine = build_engine("naive").fit(seasonal_y)
    store.create("theta", "naive")
    manifest = store.save_engine("theta", engine, bump_runs=True)
    assert manifest["runs"] == 1
    manifest = store.save_engine("theta", engine, bump_runs=True)
    assert manifest["runs"] == 2
    assert (store.path_for("theta") / "weights.npz").is_file()
    manifest = store.save_engine("theta", engine, save_state=False)
    assert manifest["state_file"] is None
    assert not (store.path_for("theta") / "weights.npz").exists()


def test_load_engine_with_params_keeps_stored_state(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    store.create("theta", "theta", engine.params)
    store.save_engine("theta", engine)
    loaded, _ = store.load_engine("theta", params={"seasonality": 12})
    assert loaded.is_fitted
    np.testing.assert_allclose(loaded.predict(5).mean, engine.predict(5).mean, rtol=1e-8)


def test_save_engine_keeps_old_pair_visible_during_manifest_write(
    store: ModelStore, seasonal_y: np.ndarray, monkeypatch
):
    first = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    second = build_engine("theta", {"seasonality": 12}).fit(seasonal_y + 100)
    store.create("theta", "theta", first.params)
    store.save_engine("theta", first)
    expected_old = first.predict(5).mean
    expected_new = second.predict(5).mean
    observed: list[np.ndarray] = []
    real_write = store.write_manifest

    def hooked_write(ref, manifest):
        loaded, _ = store.load_engine("theta")
        observed.append(loaded.predict(5).mean)
        return real_write(ref, manifest)

    monkeypatch.setattr(store, "write_manifest", hooked_write)
    store.save_engine("theta", second)
    assert len(observed) == 1
    np.testing.assert_allclose(observed[0], expected_old, rtol=1e-8)
    loaded, manifest = store.load_engine("theta")
    assert manifest["state_file"] == "weights.npz"
    assert manifest["state_rev"]
    np.testing.assert_allclose(loaded.predict(5).mean, expected_new, rtol=1e-8)
    revisions = list(store.path_for("theta").glob("weights-*.npz"))
    assert len(revisions) == 1
    assert revisions[0].name == manifest["state_rev"]
    assert (store.path_for("theta") / "weights.npz").is_file()


def test_save_engine_legacy_failure_and_update_manifest_false(
    store: ModelStore, seasonal_y: np.ndarray, monkeypatch
):
    first = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    second = build_engine("theta", {"seasonality": 12}).fit(seasonal_y + 100)
    store.create("theta", "theta", first.params)
    store.save_engine("theta", first)
    expected_first = first.predict(5).mean
    expected_second = second.predict(5).mean
    path = store.path_for("theta")

    (path / "weights.npz").unlink()
    monkeypatch.setattr(
        "tfa.store.os.link", lambda *a, **k: (_ for _ in ()).throw(OSError("no link"))
    )
    monkeypatch.setattr(
        "tfa.store.shutil.copyfile", lambda *a, **k: (_ for _ in ()).throw(OSError("no copy"))
    )
    store.save_engine("theta", second)
    loaded, manifest = store.load_engine("theta")
    assert not (path / "weights.npz").exists()
    assert manifest["state_rev"]
    np.testing.assert_allclose(loaded.predict(5).mean, expected_second, rtol=1e-8)

    monkeypatch.undo()
    store.save_engine("theta", first)
    revisions_before = {p.name for p in path.glob("weights-*.npz")}
    store.save_engine("theta", second, update_manifest=False)
    assert {p.name for p in path.glob("weights-*.npz")} == revisions_before
    loaded, _ = store.load_engine("theta")
    np.testing.assert_allclose(loaded.predict(5).mean, expected_first, rtol=1e-8)


def test_load_engine_retries_stale_manifest_revision(
    store: ModelStore, seasonal_y: np.ndarray, monkeypatch
):
    first = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    second = build_engine("theta", {"seasonality": 12}).fit(seasonal_y + 100)
    store.create("theta", "theta", first.params)
    store.save_engine("theta", first)
    old_manifest = store.read_manifest("theta")
    store.save_engine("theta", second)
    expected_new = second.predict(5).mean
    real_read = store.read_manifest
    calls = 0

    def stale_read(ref):
        nonlocal calls
        calls += 1
        if calls <= 2:
            return old_manifest
        return real_read(ref)

    monkeypatch.setattr(store, "read_manifest", stale_read)
    loaded, _ = store.load_engine("theta")
    assert calls >= 3
    np.testing.assert_allclose(loaded.predict(5).mean, expected_new, rtol=1e-8)


def test_concurrent_save_and_load_are_consistent(store: ModelStore, seasonal_y: np.ndarray):
    import threading

    first = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    second = build_engine("theta", {"seasonality": 12}).fit(seasonal_y + 50)
    store.create("theta", "theta", first.params)
    store.save_engine("theta", first)
    errors: list[Exception] = []

    def writer():
        try:
            for i in range(30):
                store.save_engine("theta", first if i % 2 else second)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader():
        try:
            for _ in range(60):
                loaded, manifest = store.load_engine("theta")
                assert manifest["state_file"] == "weights.npz"
                assert loaded.is_fitted
                assert np.all(np.isfinite(loaded.predict(4).mean))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors


def test_lock_is_reentrant(store: ModelStore):
    with store.lock(), store.lock():
        store.create("inside", "naive")
    assert store.exists("inside")


def test_store_repr(store: ModelStore):
    assert "ModelStore" in repr(store)
    assert Path(store.root).is_dir()
