from __future__ import annotations

from pathlib import Path

import pytest

from tfa.modelfile import ModelfileError, parse, parse_file


def test_parse_full_modelfile(tmp_path: Path):
    recipe = tmp_path / "recipe.Modelfile"
    recipe.write_text(
        """
        # a comment
        FROM holt_winters
        PARAM seasonality 12
        PARAMETER seasonal=mul
        PARAM alpha 0.31
        PARAM damped true
        PARAM label "hello # not a comment"
        TARGET sales
        HORIZON 24
        FREQ h
        FILL interpolate
        TRAIN data.csv
        """,
        encoding="utf-8",
    )
    model = parse_file(recipe)
    assert model.base == "holt_winters"
    assert model.params == {
        "seasonality": 12,
        "seasonal": "mul",
        "alpha": 0.31,
        "damped": True,
        "label": "hello # not a comment",
    }
    assert model.target == "sales"
    assert model.horizon == 24
    assert model.freq == "h"
    assert model.train == str((tmp_path / "data.csv").resolve()) or model.train == str(
        tmp_path / "data.csv"
    )
    assert model.fill == "interpolate"


def test_param_values_containing_equals():
    model = parse('FROM theta\nPARAM url "https://x?a=b"\nPARAM key a=b\nPARAM alpha=0.5\n')
    assert model.params["url"] == "https://x?a=b"
    assert model.params["key"] == "a=b"
    assert model.params["alpha"] == 0.5


def test_quoted_directives_are_unquoted():
    model = parse('FROM "theta"\nTARGET "sales"\nFREQ "h"\nFILL "ffill"\n')
    assert model.base == "theta"
    assert model.target == "sales"
    assert model.freq == "h"
    assert model.fill == "ffill"
    model = parse("FROM 'theta'\nTARGET 'sales'\n")
    assert model.base == "theta"
    assert model.target == "sales"


def test_parse_relative_train_is_resolved_against_modelfile(tmp_path: Path):
    recipe = tmp_path / "recipes" / "m"
    recipe.parent.mkdir()
    recipe.write_text("FROM theta\nTRAIN ../data.csv\n", encoding="utf-8")
    parsed = parse_file(recipe)
    assert Path(parsed.train) == (tmp_path / "data.csv")


def test_parse_url_train_is_not_resolved():
    model = parse("FROM theta\nTRAIN https://example.com/x.csv\n", base_dir="/tmp")
    assert model.train == "https://example.com/x.csv"


def test_missing_from_errors():
    with pytest.raises(ModelfileError, match="FROM"):
        parse("PARAM alpha 0.2\n")
    with pytest.raises(ModelfileError, match="FROM needs"):
        parse("FROM\n")


def test_unknown_directive_errors():
    with pytest.raises(ModelfileError, match="unknown directive"):
        parse("FROM theta\nTEMPLATE nope\n")


def test_bad_param_errors():
    with pytest.raises(ModelfileError, match="PARAM needs"):
        parse("FROM theta\nPARAM\n")
    with pytest.raises(ModelfileError, match="PARAM needs"):
        parse("FROM theta\nPARAM alpha\n")


def test_bad_horizon_and_fill():
    with pytest.raises(ModelfileError, match="integer"):
        parse("FROM theta\nHORIZON soon\n")
    with pytest.raises(ModelfileError, match="positive"):
        parse("FROM theta\nHORIZON 0\n")
    with pytest.raises(ModelfileError, match="FILL"):
        parse("FROM theta\nFILL magic\n")


def test_non_finite_params_rejected():
    for token in ("nan", "inf", "-inf", "Infinity"):
        with pytest.raises(ModelfileError, match="non-finite"):
            parse(f"FROM theta\nPARAM alpha {token}\n")


def test_invalid_home_user_paths_are_modelfile_errors():
    with pytest.raises(ModelfileError, match="invalid TRAIN path"):
        parse("FROM theta\nTRAIN ~nosuchuser_tfa_xyz/a.csv\n")
    with pytest.raises(ModelfileError, match="invalid Modelfile path"):
        parse_file("~nosuchuser_tfa_xyz/recipe.Modelfile")


def test_parse_missing_file(tmp_path: Path):
    with pytest.raises(ModelfileError, match="not found"):
        parse_file(tmp_path / "no-such-file")


def test_values_are_typed():
    model = parse(
        "FROM theta\nPARAM a 3\nPARAM b 2.5\nPARAM c false\nPARAM d none\nPARAM e 64,64\n"
    )
    assert model.params["a"] == 3
    assert model.params["b"] == 2.5
    assert model.params["c"] is False
    assert model.params["d"] is None
    assert model.params["e"] == "64,64"
