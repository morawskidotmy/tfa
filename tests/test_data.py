from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfa import data as data_module
from tfa.data import DataError, SeriesData, infer_freq, load_data, normalize_freq


def test_csv_autodetect(csv_path: Path):
    series = load_data(csv_path)
    assert series.targets == ["sales"]
    assert series.time_col == "date"
    assert series.freq == "MS"
    assert series.n == 96
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.frame.index.is_monotonic_increasing
    assert series.values().shape == (96,)


def test_explicit_and_multiple_targets(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D"),
            "sales": np.arange(10.0),
            "orders": np.arange(10.0) * 2,
            "name": [f"x{i}" for i in range(10)],
        }
    )
    path = tmp_path / "multi.csv"
    frame.to_csv(path, index=False)
    series = load_data(path, target="sales,orders")
    assert series.targets == ["sales", "orders"]
    assert set(series.frame.columns) == {"sales", "orders"}
    assert series.values("orders")[2] == pytest.approx(4.0)


def test_target_all(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "a": np.arange(8.0),
            "b": np.arange(8.0) + 10,
            "label": ["x"] * 8,
        }
    )
    path = tmp_path / "all.csv"
    frame.to_csv(path, index=False)
    series = load_data(path, target="all")
    assert series.targets == ["a", "b"]


def test_target_prefers_value_names_and_skips_id(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=12, freq="D"),
            "id": np.arange(1, 13),
            "noise": np.arange(12) * 3.0,
            "sales": np.arange(12) + 100,
        }
    )
    path = tmp_path / "preferred.csv"
    frame.to_csv(path, index=False)
    series = load_data(path)
    assert series.targets == ["sales"]


def test_integer_index_when_no_timestamp():
    series = load_data([1, 2, 3, 4, 5])
    assert series.freq is None
    assert series.time_col is None
    assert series.targets == ["value"]
    assert isinstance(series.index, pd.RangeIndex)
    assert list(series.future_index(3)) == [5, 6, 7]


def test_json_records(tmp_path: Path):
    path = tmp_path / "series.json"
    path.write_text(
        json.dumps(
            [
                {"timestamp": "2024-01-01T00:00:00", "value": 1.0},
                {"timestamp": "2024-01-01T01:00:00", "value": 2.0},
                {"timestamp": "2024-01-01T02:00:00", "value": 3.0},
            ]
        ),
        encoding="utf-8",
    )
    series = load_data(path)
    assert series.targets == ["value"]
    assert series.freq == "h"
    assert series.values().tolist() == [1.0, 2.0, 3.0]


def test_json_columns(tmp_path: Path):
    path = tmp_path / "columns.json"
    path.write_text(
        json.dumps(
            {
                "ds": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "y": [4, 5, 6],
                "volume": [10, 20, 30],
            }
        ),
        encoding="utf-8",
    )
    series = load_data(path, target="y")
    assert series.targets == ["y"]
    assert series.time_col == "ds"
    assert series.freq == "D"


def test_jsonl(tmp_path: Path):
    path = tmp_path / "series.jsonl"
    path.write_text(
        "\n".join(json.dumps({"ts": f"2024-01-0{i + 1}", "y": i}) for i in range(5)),
        encoding="utf-8",
    )
    series = load_data(path)
    assert series.n == 5
    assert series.targets == ["y"]


def test_inline_csv_and_stdin(monkeypatch):
    text = "date,sales\n2024-01-01,1\n2024-01-02,2\n2024-01-03,3"
    inline = load_data(text)
    assert inline.n == 3
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    piped = load_data("-")
    assert piped.n == 3
    assert piped.source == "stdin"


def test_inline_json():
    payload = '{"values": [1, 2, 3], "timestamps": ["2024-01-01", "2024-01-02", "2024-01-03"]}'
    series = load_data(payload)
    assert series.n == 3
    assert series.targets == ["value"]
    records = '[{"timestamp": "2024-01-01", "value": 4}, {"timestamp": "2024-01-02", "value": 5}]'
    assert load_data(records).n == 2


def test_values_payload():
    series = load_data(
        values=[10, 11, 12, 13],
        timestamps=["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00", "2024-01-01 03:00"],
        freq="h",
    )
    assert series.targets == ["value"]
    assert series.freq == "h"
    assert len(series) == 4


def test_epoch_timestamps():
    frame = pd.DataFrame(
        {
            "ts": [1_700_000_000 + i * 3600 for i in range(6)],
            "value": np.arange(6.0),
        }
    )
    series = load_data(frame)
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.index[1] - series.index[0] == pd.Timedelta(hours=1)
    assert series.freq == "h"


def test_missing_policies(tmp_path: Path):
    base = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D"),
            "sales": [1, 2, np.nan, 4, np.nan, 6, 7, 8, 9, 10],
        }
    )
    path = tmp_path / "missing.csv"
    base.to_csv(path, index=False)

    interpolated = load_data(path)
    assert not interpolated.frame.isna().any().any()
    assert interpolated.frame["sales"].iloc[2] == pytest.approx(3.0)
    assert interpolated.warnings

    forwarded = load_data(path, fill="ffill")
    assert forwarded.frame["sales"].iloc[2] == pytest.approx(2.0)
    assert forwarded.frame["sales"].iloc[4] == pytest.approx(4.0)

    zeroed = load_data(path, fill="zero")
    assert zeroed.frame["sales"].iloc[2] == pytest.approx(0.0)

    dropped = load_data(path, fill="drop")
    assert dropped.n == 8

    untouched = load_data(path, fill="none")
    assert untouched.frame.isna().any().any()


def test_missing_values_never_backfilled_from_future(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "sales": [np.nan, np.nan, 3.0, 4.0, 5.0],
        }
    )
    path = tmp_path / "leading.csv"
    frame.to_csv(path, index=False)
    for fill in ("interpolate", "ffill"):
        series = load_data(path, fill=fill)
        assert series.n == 3
        assert series.values().tolist() == [3.0, 4.0, 5.0]
        assert any("dropped" in warning for warning in series.warnings)

    trailing = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="D"),
            "sales": [1.0, 2.0, np.nan, np.nan],
        }
    )
    trailing_path = tmp_path / "trailing.csv"
    trailing.to_csv(trailing_path, index=False)
    for fill in ("interpolate", "ffill"):
        series = load_data(trailing_path, fill=fill)
        # Trailing gaps may carry the last known value forward (never backward).
        assert series.values().tolist() == [1.0, 2.0, 2.0, 2.0]

    multi = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="D"),
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [np.nan, np.nan, 0.5, 0.6],
        }
    )
    series = load_data(multi, target="a,b")
    assert series.n == 2
    assert series.frame["a"].tolist() == [3.0, 4.0]
    assert series.frame["b"].tolist() == [0.5, 0.6]


def test_target_hint_priority_and_explicit_epoch_time_column():
    ohlc = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "open": np.arange(6.0),
            "high": np.arange(6.0) + 1,
            "low": np.arange(6.0) - 1,
            "close": np.arange(6.0) + 0.5,
            "volume": np.arange(6.0) * 100,
        }
    )
    series = load_data(ohlc)
    assert series.targets == ["close"]

    text = "when,v\n" + "".join(f"{1700000000 + i * 3600},{i}\n" for i in range(6))
    epoch = load_data(text, target="v", time_column="when")
    assert isinstance(epoch.index, pd.DatetimeIndex)
    assert epoch.time_col == "when"
    assert epoch.freq == "h"

    from_dict = load_data(
        {"csv": text, "time_column": "when", "freq": "h"},
        target="v",
    )
    assert isinstance(from_dict.index, pd.DatetimeIndex)
    assert from_dict.time_col == "when"
    assert from_dict.freq == "h"


def test_datetime_columns_are_not_numeric_targets():
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "timestamp": pd.date_range("2024-02-01", periods=5, freq="D"),
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    series = load_data(frame)
    assert series.targets == ["a"]
    with pytest.raises(DataError, match="not numeric"):
        load_data(frame, target="timestamp")
    values = load_data(
        values=[1.0, 2.0, 3.0],
        timestamps=pd.Series(pd.date_range("2024-01-01", periods=3, freq="D")),
    )
    assert values.n == 3
    assert isinstance(values.index, pd.DatetimeIndex)


def test_wrapper_predicate_and_table_payload_columns(tmp_path: Path):
    from tfa.data import is_source_wrapper, unwrap_source, wrapper_options

    path = tmp_path / "wrapped.csv"
    path.write_text("date,y\n2024-01-01,1\n2024-01-02,2\n2024-01-03,3\n", encoding="utf-8")
    nested = {
        "source": {"source": str(path), "series": "volume"},
        "market_candidates": 3,
        "target": "y",
    }
    assert is_source_wrapper(nested)
    assert wrapper_options(nested) == {"series": "volume", "candidates": 3}
    assert unwrap_source(nested) == str(path)
    loaded = load_data(nested)
    assert loaded.targets == ["y"]
    assert loaded.n == 3
    assert not is_source_wrapper({"source": "-", "records": [{"y": 1}]})
    assert not is_source_wrapper({"source": str(path), "y": [1, 2]})
    records = load_data({"source": "-", "records": [{"y": 1}, {"y": 2}]})
    assert records.targets == ["y"]
    table = load_data({"source": str(path), "y": [1.0, 2.0, 3.0]})
    assert table.targets == ["y"]

    targets_table = load_data(
        {"date": ["2024-01-01", "2024-01-02", "2024-01-03"], "target": [1.0, 2.0, 3.0]}
    )
    assert targets_table.targets == ["target"]
    assert targets_table.n == 3
    source_target = load_data(
        {"source": "sensor-a", "target": [1.0, 2.0, 3.0], "series": [4.0, 5.0, 6.0]}
    )
    assert source_target.n == 3


def test_market_default_fill_is_ffill_and_used_by_resample():
    index = pd.date_range("2026-01-01", periods=3, freq="D")
    frame = pd.DataFrame({"price": [0.2, 0.4, 0.6]}, index=index)
    frame.attrs["market"] = {"provider": "kalshi", "title": "Test", "series_kind": "price"}
    frame.attrs["target"] = "price"
    series = load_data(frame, freq="12h", resample=True)
    assert series.meta["fill"] == "ffill"
    assert series.frame["price"].iloc[0] == pytest.approx(0.2)
    assert series.frame["price"].iloc[1] == pytest.approx(0.2)
    assert series.frame["price"].iloc[2] == pytest.approx(0.4)


def test_records_payload_honors_target_metadata():
    series = load_data(
        {
            "records": [
                {"timestamp": "2024-01-01", "sales": 1.0, "orders": 10.0},
                {"timestamp": "2024-01-02", "sales": 2.0, "orders": 20.0},
                {"timestamp": "2024-01-03", "sales": 3.0, "orders": 30.0},
            ],
            "target": "orders",
        }
    )
    assert series.targets == ["orders"]
    assert series.values().tolist() == [10.0, 20.0, 30.0]


def test_malformed_values_payload_raises_data_error():
    with pytest.raises(DataError, match="invalid values payload"):
        load_data({"values": {"a": [1, 2], "b": [3]}})
    with pytest.raises(DataError, match="values must be a sequence"):
        load_data(values=5)


def test_invalid_path_expansion_and_huge_json_int():
    with pytest.raises(DataError, match="invalid data path"):
        load_data("~nosuchuser_tfa_xyz/a.csv")
    with pytest.raises(DataError, match="invalid JSON"):
        load_data('{"y": ' + "9" * 5000 + "}")


def test_json_recursion_errors_become_data_errors(tmp_path: Path, monkeypatch):
    import tfa.data as data_module

    def raise_recursion(*args, **kwargs):
        raise RecursionError("too deep")

    monkeypatch.setattr(data_module.json, "loads", raise_recursion)
    with pytest.raises(DataError, match="invalid JSON"):
        load_data('{"y": [1, 2]}')
    path = tmp_path / "x.jsonl"
    path.write_text('{"y": 1}\n{"y": 2}\n', encoding="utf-8")
    with pytest.raises(DataError, match="invalid JSONL"):
        load_data(path)


def test_deep_payload_nesting_is_clean_error():
    payload: object = {"values": [1.0, 2.0, 3.0]}
    for _ in range(25):
        payload = {"data": payload}
    with pytest.raises(DataError, match="too deep"):
        load_data(payload)


def test_wrapper_and_payload_fill_options(tmp_path: Path):
    path = tmp_path / "missing.csv"
    path.write_text(
        "date,y\n2024-01-01,1\n2024-01-02,\n2024-01-03,3\n2024-01-04,\n",
        encoding="utf-8",
    )
    zeroed = load_data({"source": str(path), "fill": "zero"})
    assert zeroed.values().tolist() == [1.0, 0.0, 3.0, 0.0]
    csv_text = path.read_text(encoding="utf-8")
    dropped = load_data({"csv": csv_text, "fill": "drop"})
    assert dropped.values().tolist() == [1.0, 3.0]
    forwarded = load_data({"source": str(path), "fill": "ffill"})
    assert forwarded.values().tolist() == [1.0, 1.0, 3.0, 3.0]


def test_nested_wrapper_depth_limit(tmp_path: Path):
    path = tmp_path / "wrapped.csv"
    path.write_text("date,y\n2024-01-01,1\n2024-01-02,2\n", encoding="utf-8")
    nested: object = str(path)
    for _ in range(5):
        nested = {"source": nested, "target": "y"}
    loaded = load_data(nested)
    assert loaded.targets == ["y"]
    too_deep: object = str(path)
    for _ in range(25):
        too_deep = {"source": too_deep}
    with pytest.raises(DataError, match="nesting is too deep"):
        load_data(too_deep)


def test_source_key_payloads_and_wrappers(tmp_path: Path):
    payload = load_data({"source": "sensor-a", "y": [1.0, 2.0, 3.0]})
    assert payload.targets == ["y"]
    assert payload.n == 3
    records = load_data({"source": "sensor-a", "records": [{"y": 1.0}, {"y": 2.0}]})
    assert records.targets == ["y"]
    assert records.n == 2
    path = tmp_path / "wrapped.csv"
    path.write_text("date,y\n2024-01-01,1\n2024-01-02,2\n", encoding="utf-8")
    wrapped = load_data({"source": str(path), "target": "y"})
    assert wrapped.targets == ["y"]
    assert wrapped.n == 2


def test_data_source_errors_are_clean(tmp_path: Path, monkeypatch):
    with pytest.raises(DataError, match="not a file"):
        load_data(tmp_path)
    import urllib.error

    def fail_urlopen(*args, **kwargs):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr("tfa.data.urllib.request.urlopen", fail_urlopen)
    with pytest.raises(DataError, match="could not download"):
        load_data("https://example.com/sales.csv")


def test_single_record_json_and_inline_jsonl(tmp_path: Path):
    one = '{"timestamp": "2024-01-01", "y": 1}'
    path = tmp_path / "one.json"
    path.write_text(one, encoding="utf-8")
    from_file = load_data(path)
    assert from_file.n == 1
    assert from_file.targets == ["y"]
    inline = load_data(one)
    assert inline.n == 1
    assert inline.targets == ["y"]
    scalar_values = load_data(values={"y": 1}, timestamps=["2024-01-01"])
    assert scalar_values.n == 1
    assert scalar_values.targets == ["y"]

    jsonl = '{"timestamp": "2024-01-01", "y": 1}\n{"timestamp": "2024-01-02", "y": 2}\n'
    from_inline = load_data(jsonl)
    assert from_inline.n == 2
    assert from_inline.targets == ["y"]
    assert from_inline.freq == "D"


def test_single_column_csv_file_and_inline(tmp_path: Path):
    text = "value\n1\n2\n3\n4\n"
    path = tmp_path / "single.csv"
    path.write_text(text, encoding="utf-8")
    from_file = load_data(path)
    assert from_file.targets == ["value"]
    assert from_file.n == 4
    assert isinstance(from_file.index, pd.RangeIndex)
    inline = load_data(text)
    assert inline.targets == ["value"]
    assert inline.values().tolist() == [1.0, 2.0, 3.0, 4.0]


def test_target_all_is_case_insensitive():
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "sales": np.arange(8.0),
            "orders": np.arange(8.0) * 2,
        }
    )
    series = load_data(frame, target="ALL")
    assert series.targets == ["sales", "orders"]


def test_datetime_index_time_column_and_values_custom_name():
    index = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=4, freq="D"), name="timestamp")
    frame = pd.DataFrame({"price": [0.2, 0.3, 0.4, 0.5]}, index=index)
    series = load_data(frame, time_column="timestamp", target="price")
    assert series.time_col == "timestamp"
    assert series.n == 4

    values = load_data(
        values=[1.0, 2.0, 3.0, 4.0],
        timestamps=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        time_column="ts",
        target="sales",
    )
    assert values.time_col == "ts"
    assert values.targets == ["sales"]
    assert isinstance(values.index, pd.DatetimeIndex)


def test_dict_values_with_timestamps_keep_dates():
    stamps = pd.date_range("2024-01-01", periods=4, freq="D")
    series = load_data(values={"sales": [1.0, 2.0, 3.0, 4.0]}, timestamps=stamps)
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.freq == "D"
    assert series.targets == ["sales"]
    with pytest.raises(DataError, match="timestamps length"):
        load_data(values={"sales": [1.0, 2.0]}, timestamps=stamps)


def test_mixed_timezone_and_fractional_epoch_timestamps(tmp_path: Path):
    mixed = pd.DataFrame(
        {
            "date": [
                "2024-01-01T00:00:00+01:00",
                "2024-01-01T01:00:00+01:00",
                "2024-07-01T00:00:00+02:00",
                "2024-07-01T01:00:00+02:00",
                "2024-07-01T02:00:00+02:00",
            ],
            "sales": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    path = tmp_path / "mixed.csv"
    mixed.to_csv(path, index=False)
    series = load_data(path)
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.index.tz is not None
    assert series.n == 5

    stamps = [1700000000.5, 1700003600.5, 1700007200.5, 1700010800.5]
    fractional = load_data(values=[1.0, 2.0, 3.0, 4.0], timestamps=stamps)
    assert isinstance(fractional.index, pd.DatetimeIndex)
    assert fractional.n == 4

    ns_stamps = [1700000000000000000 + i * 3600000000000 for i in range(4)]
    nanoseconds = load_data(values=[1.0, 2.0, 3.0, 4.0], timestamps=ns_stamps)
    assert nanoseconds.index[0].year == 2023
    assert nanoseconds.index[0].month == 11
    assert nanoseconds.freq == "h"


def test_timestamp_collision_is_clean_error():
    with pytest.raises(DataError, match="collides"):
        load_data(
            values={"timestamp": [1.0, 2.0], "sales": [3.0, 4.0]},
            timestamps=pd.date_range("2024-01-01", periods=2, freq="D"),
        )


def test_infinite_values_are_treated_as_missing(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="D"),
            "sales": [1.0, np.inf, -np.inf, 4.0],
        }
    )
    path = tmp_path / "inf.csv"
    frame.to_csv(path, index=False)
    series = load_data(path)
    assert np.all(np.isfinite(series.values()))
    assert series.values().tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert any("infinite" in warning for warning in series.warnings)


def test_duplicate_timestamps_keep_last(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "sales": [1, 9, 3],
        }
    )
    path = tmp_path / "dupes.csv"
    frame.to_csv(path, index=False)
    series = load_data(path)
    assert series.n == 2
    assert series.frame["sales"].iloc[0] == 9
    assert any("duplicate" in warning for warning in series.warnings)


def test_irregular_sampling_warning():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-08"]),
            "value": [1, 2, 3, 4],
        }
    )
    series = load_data(frame)
    assert any("irregular" in warning for warning in series.warnings)


def test_frequency_inference():
    assert infer_freq(pd.date_range("2024-01-01", periods=10, freq="min")) == "min"
    assert infer_freq(pd.date_range("2024-01-01", periods=10, freq="h")) == "h"
    assert infer_freq(pd.date_range("2024-01-01", periods=10, freq="D")) == "D"
    assert infer_freq(pd.date_range("2024-01-01", periods=10, freq="MS")) == "MS"
    assert infer_freq(pd.date_range("2024-01-31", periods=10, freq="ME")) == "ME"
    quarters = pd.date_range("2020-01-01", periods=8, freq="QS")
    years = pd.date_range("2015-01-01", periods=8, freq="YS")
    assert infer_freq(quarters) == "QS-JAN"
    assert infer_freq(years) == "YS-JAN"
    quarter_series = load_data(pd.DataFrame({"date": quarters, "y": np.arange(8.0)}))
    assert list(quarter_series.future_index(2)) == [
        pd.Timestamp("2022-01-01"),
        pd.Timestamp("2022-04-01"),
    ]
    year_series = load_data(pd.DataFrame({"date": years, "y": np.arange(8.0)}))
    assert list(year_series.future_index(2)) == [
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2024-01-01"),
    ]
    assert infer_freq(pd.RangeIndex(5)) is None
    assert normalize_freq("H") == "h"
    assert normalize_freq("M") == "ME"
    with pytest.raises(DataError):
        normalize_freq("definitely-not-a-freq")


def test_future_index_preserves_weekly_and_monthly_phase():
    mondays = pd.date_range("2024-01-01", periods=6, freq="7D")
    weekly = load_data(pd.DataFrame({"date": mondays, "sales": np.arange(6.0)}))
    assert weekly.freq == "7D"
    future = weekly.future_index(3)
    assert all(stamp.weekday() == 0 for stamp in future)
    assert list(future) == list(mondays[-1] + pd.to_timedelta([7, 14, 21], unit="D"))

    fifteenths = [pd.Timestamp("2024-01-15") + pd.DateOffset(months=i) for i in range(6)]
    monthly = load_data(pd.DataFrame({"date": fifteenths, "sales": np.arange(6.0)}))
    future = monthly.future_index(3)
    assert [stamp.day for stamp in future] == [15, 15, 15]
    assert list(future) == [
        pd.Timestamp("2024-07-15"),
        pd.Timestamp("2024-08-15"),
        pd.Timestamp("2024-09-15"),
    ]


def test_resample_respects_fill_policy(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="D"),
            "sales": [1.0, 2.0, 3.0],
        }
    )
    path = tmp_path / "resample.csv"
    frame.to_csv(path, index=False)
    untouched = load_data(path, freq="6h", resample=True, fill="none")
    assert untouched.frame.isna().any().any()
    filled = load_data(path, freq="6h", resample=True, fill="interpolate")
    assert not filled.frame.isna().any().any()
    dropped = load_data(path, freq="6h", resample=True, fill="drop")
    assert not dropped.frame.isna().any().any()
    assert dropped.n < untouched.n


def test_future_index_datetime_and_resample(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=10, freq="D"),
            "value": np.arange(10.0),
        }
    )
    path = tmp_path / "resample.csv"
    frame.to_csv(path, index=False)
    series = load_data(path, freq="W", resample=True)
    assert series.freq == "W-SUN"
    assert series.n < 10
    future = series.future_index(3)
    assert len(future) == 3
    assert all(future > series.index[-1])


def test_constant_target_warning():
    series = load_data(pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "y": 7}))
    assert any("constant" in warning for warning in series.warnings)


def test_source_type_and_summary(csv_path: Path):
    series = load_data(csv_path)
    summary = series.summary()
    assert summary["rows"] == 96
    assert summary["targets"] == ["sales"]
    assert "str" not in summary
    assert summary["source_type"] == "csv"


def test_dataframe_and_series_inputs():
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="D"),
            "y": np.arange(6.0),
        }
    )
    assert load_data(frame).n == 6
    assert load_data(frame["y"]).targets == ["y"]


def test_url_csv_and_json(monkeypatch):
    csv_bytes = b"date,sales\n2024-01-01,1\n2024-01-02,2\n2024-01-03,3\n"

    def fake_download(url: str):
        if url.endswith(".json"):
            return json.dumps([{"date": "2024-01-01", "y": 1}]).encode(), "application/json"
        return csv_bytes, "text/csv"

    monkeypatch.setattr(data_module, "_download", fake_download)
    csv_series = load_data("https://example.com/sales.csv")
    assert csv_series.n == 3
    assert csv_series.source == "https://example.com/sales.csv"
    json_series = load_data("https://example.com/sales.json")
    assert json_series.n == 1
    assert json_series.targets == ["y"]


def test_parquet_missing_extra(tmp_path: Path, monkeypatch):
    path = tmp_path / "x.parquet"
    path.write_bytes(b"not-parquet")
    monkeypatch.setattr(
        pd, "read_parquet", lambda *a, **k: (_ for _ in ()).throw(ImportError("missing"))
    )
    with pytest.raises(DataError, match="pyarrow"):
        load_data(path)


@pytest.mark.parametrize(
    "payload,message",
    [
        ({"csv": ""}, "empty"),
        ({}, "no rows"),
        ({"csv": "a,b\nx,y\n"}, "numeric"),
    ],
)
def test_invalid_payloads(payload, message):
    with pytest.raises(DataError, match=message):
        load_data(payload)


def test_invalid_arguments(csv_path: Path):
    with pytest.raises(DataError, match="no data source"):
        load_data(None)
    with pytest.raises(DataError, match="not found"):
        load_data("/tmp/definitely-not-here-123.csv")
    with pytest.raises(DataError, match="not found"):
        load_data(csv_path, target="nope")
    with pytest.raises(DataError, match="fill"):
        load_data(csv_path, fill="magic")
    with pytest.raises(DataError, match="frequency"):
        load_data(csv_path, freq="nope")


def test_values_invalid_target(csv_path: Path):
    series = load_data(csv_path)
    with pytest.raises(DataError):
        series.values("other")
    assert isinstance(series, SeriesData)
