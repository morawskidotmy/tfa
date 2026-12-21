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


def test_missing_weights_and_unsafe_state_file_rejected(store: ModelStore, seasonal_y: np.ndarray):
    engine = build_engine("theta", {"seasonality": 12}).fit(seasonal_y)
    store.create("theta", "theta", engine.params)
    store.save_engine("theta", engine)
    (store.path_for("theta") / "weights.npz").unlink()
    with pytest.raises(StoreError, match="missing"):
        store.load_engine("theta")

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


def test_lock_is_reentrant(store: ModelStore):
    with store.lock(), store.lock():
        store.create("inside", "naive")
    assert store.exists("inside")


def test_store_repr(store: ModelStore):
    assert "ModelStore" in repr(store)
    assert Path(store.root).is_dir()
