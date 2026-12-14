from __future__ import annotations

import pytest

from tfa import catalog
from tfa.models import build_engine, resolve_engine_name


def test_catalog_is_large_and_unique():
    assert len(catalog.CATALOG) >= 70
    ids = [model.id for model in catalog.CATALOG]
    assert len(ids) == len(set(ids))
    assert "builtin" in catalog.backends()
    assert {"hf", "neuralforecast", "statsforecast", "darts"} <= set(catalog.backends())


def test_every_builtin_is_runnable_and_instantiable():
    for entry in catalog.BUILTIN_MODELS:
        assert entry.backend == "builtin"
        assert entry.runnable
        engine = build_engine(entry.id, entry.params)
        assert engine.name == entry.id
        assert resolve_engine_name(entry.id) == entry.id


def test_papers_with_code_foundation_models_are_present():
    expected = {
        "chronos-3-large",
        "timestral-209m",
        "t0-gamma",
        "simons-297m",
        "toto-2.0-2.5b",
        "tirex-2",
        "pathfm-300m",
        "patchtst-fm-r1",
        "timer-s1",
        "chronos-2",
        "tirex",
        "timesfm-2.5",
        "moirai-2.0-r-small",
        "toto-open-base-1.0",
        "tempopfn",
        "tabpfn-ts",
        "timebraid-2.5b",
        "kairos-50m",
        "yinglong-300m",
        "sundial-base-128m",
        "reverso-small",
    }
    present = {model.id for model in catalog.FOUNDATION_MODELS}
    assert expected <= present
    assert all(model.family == "foundation" for model in catalog.FOUNDATION_MODELS)
    assert all(model.requires == "hf" for model in catalog.FOUNDATION_MODELS)


def test_foundation_models_have_checkpoint_metadata():
    for model in catalog.FOUNDATION_MODELS:
        assert model.paper
        assert model.year
        if model.hf_id:
            assert "/" in model.hf_id


def test_aliases_and_display_names_resolve():
    assert catalog.resolve("ets").id == "holt_winters"
    assert catalog.resolve("HW").id == "holt_winters"
    assert catalog.resolve("Chronos-3 (Large)").id == "chronos-3-large"
    assert catalog.resolve("chronos").id == "chronos-3-large"
    assert catalog.resolve("toto").id == "toto-open-base-1.0"
    assert catalog.resolve("nope") is None
    with pytest.raises(KeyError):
        catalog.get("definitely-not-a-real-model")


def test_search_filters():
    assert catalog.search("chronos")
    assert all(
        "chronos" in (m.id + m.label + m.description).lower() for m in catalog.search("chronos")
    )
    assert all(m.backend == "builtin" for m in catalog.search("", backend="builtin"))
    assert all(m.family == "foundation" for m in catalog.search("", family="foundation"))
    assert catalog.search("nonexistent-keyword-xyz") == []
    assert len(catalog.families()) >= 5


def test_deep_and_stats_models_are_registered():
    assert catalog.resolve("patchtst").backend == "neuralforecast"
    assert catalog.resolve("autoarima").backend == "statsforecast"
    assert catalog.resolve("bats").backend == "darts"
    assert catalog.resolve("patchtst").klass == "PatchTST"
    assert catalog.resolve("autoarima").klass == "AutoARIMA"
