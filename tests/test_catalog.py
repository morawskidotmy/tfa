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
    assert catalog.resolve(["theta"]) is None
    assert catalog.resolve({"x": 1}) is None
    assert catalog.resolve(123) is None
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


def test_foundation_families_have_size_variants():
    by_family: dict[str, list] = {}
    for model in catalog.FOUNDATION_MODELS:
        by_family.setdefault(model.family_id or "", []).append(model)

    chronos3 = by_family["chronos-3"]
    assert {model.variant for model in chronos3} == {"tiny", "mini", "small", "base", "large"}
    assert {model.params_count for model in chronos3} == {
        24_742_254,
        46_430_990,
        155_645_134,
        473_358_766,
        1_507_479_406,
    }
    assert len(by_family["toto"]) == 7
    assert {m.params_count for m in by_family["toto"]} >= {4_144_448, 2_454_281_792}
    assert len(by_family["moirai"]) == 9
    assert len(by_family["timestral"]) == 4
    assert len(by_family["chronos-t5"]) == 5
    assert len(by_family["chronos-bolt"]) == 4
    assert len(by_family["yinglong"]) == 4
    assert len(by_family["pathfm"]) == 3
    assert all(model.family == "foundation" for model in catalog.FOUNDATION_MODELS)
    assert all(
        model.params_count is None or model.params_count > 0 for model in catalog.FOUNDATION_MODELS
    )


def test_foundation_family_aliases_and_sizes():
    assert catalog.resolve("chronos-3").id == "chronos-3-large"
    assert catalog.resolve("chronos-3-tiny").params_count == 24_742_254
    assert catalog.resolve("Chronos-3 (Small)").id == "chronos-3-small"
    assert catalog.resolve("toto-2.0-1b").id == "toto-2.0-1b"
    assert catalog.resolve("timesfm-3").id == "timesfm-3.0"
    assert catalog.resolve("moirai-1.1").id == "moirai-1.1-base"
    assert len(catalog.search("chronos-3")) == 5
    assert len(catalog.search("toto-2.0")) >= 6


def test_public_checkpoints_are_mostly_registered():
    with_ids = [model for model in catalog.FOUNDATION_MODELS if model.hf_id]
    without = [model for model in catalog.FOUNDATION_MODELS if not model.hf_id]
    assert len(with_ids) == 64
    assert len(without) == 13
    assert all("/" in model.hf_id for model in with_ids if model.hf_id)


def test_deep_and_stats_models_are_registered():
    assert catalog.resolve("patchtst").backend == "neuralforecast"
    assert catalog.resolve("autoarima").backend == "statsforecast"
    assert catalog.resolve("bats").backend == "darts"
    assert catalog.resolve("patchtst").klass == "PatchTST"
    assert catalog.resolve("autoarima").klass == "AutoARIMA"
