from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfa.runtime import Runtime
from tfa.store import ModelStore

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def monthly_frame() -> pd.DataFrame:
    n = 96
    index = pd.date_range("2016-01-01", periods=n, freq="MS")
    t = np.arange(n)
    values = 100 + 0.6 * t + 12 * np.sin(2 * np.pi * t / 12) + 0.15 * t * np.sin(2 * np.pi * t / 12)
    values = values + np.random.default_rng(7).normal(0, 1.5, n)
    return pd.DataFrame({"date": index, "sales": values.round(3)})


@pytest.fixture
def daily_frame() -> pd.DataFrame:
    n = 120
    index = pd.date_range("2024-01-01", periods=n, freq="D")
    t = np.arange(n)
    values = (
        50 + 0.25 * t + 6 * np.sin(2 * np.pi * t / 7) + np.random.default_rng(9).normal(0, 0.8, n)
    )
    return pd.DataFrame({"date": index, "sales": values.round(3)})


@pytest.fixture
def csv_path(tmp_path: Path, monthly_frame: pd.DataFrame) -> Path:
    path = tmp_path / "series.csv"
    monthly_frame.to_csv(path, index=False)
    return path


@pytest.fixture
def daily_csv(tmp_path: Path, daily_frame: pd.DataFrame) -> Path:
    path = tmp_path / "daily.csv"
    daily_frame.to_csv(path, index=False)
    return path


@pytest.fixture
def store(tmp_path: Path) -> ModelStore:
    return ModelStore(tmp_path / "models")


@pytest.fixture
def runtime(store: ModelStore) -> Runtime:
    return Runtime(store)


@pytest.fixture
def seasonal_y(monthly_frame: pd.DataFrame) -> np.ndarray:
    return monthly_frame["sales"].to_numpy(dtype=float)
