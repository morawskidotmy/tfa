"""Optional adapters: foundation models and third-party forecasting libraries.

None of these imports happen at module import time, so ``tfa`` stays fully
usable with just numpy/pandas/scipy.  Missing extras produce actionable errors
that name the exact install command.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..catalog import CatalogModel
from .base import BaseEngine, Forecast, ModelError


class OptionalBackendError(ModelError):
    pass


def _missing(package: str, extra: str, model: str) -> OptionalBackendError:
    return OptionalBackendError(
        f"{model} needs the optional '{package}' backend. Install it with:\n"
        f"  uv pip install 'tfa[{extra}]'   (or pip install 'tfa[{extra}]')\n"
        f"then re-run the command."
    )


class _AdapterEngine(BaseEngine):
    """Shared behavior for engines that are refit from data on every fit."""

    supports_finetune = False
    implemented = True
    catalog_id: str | None = None

    def __init__(self, **params: Any) -> None:
        params.setdefault("horizon", 24)
        super().__init__(**params)
        self._backend = None

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["catalog_id"] = self.catalog_id
        info["optional"] = True
        return info

    def to_state(self) -> dict[str, Any]:
        # Adapters are not serialized; their checkpoints live upstream.
        state = super().to_state()
        return {
            k: v for k, v in state.items() if isinstance(v, (np.ndarray, int, float, bool, str))
        }

    def finetune(self, y, epochs: int | None = None, lr: float | None = None, **kwargs) -> dict:
        self.fit(y, **kwargs)
        return {"engine": self.name, "epochs": 0, "loss": 0.0}


class HFEngine(_AdapterEngine):
    name = "hf"
    family = "foundation"

    @classmethod
    def default_params(cls) -> dict:
        return {
            "hf_id": None,
            "context": 0,
            "num_samples": 20,
            "device": "cpu",
            "horizon": 24,
        }

    @property
    def hf_id(self) -> str | None:
        return self.params.get("hf_id")

    def _load_pipeline(self):
        if self._backend is not None:
            return self._backend
        hf_id = self.hf_id
        if not hf_id:
            raise OptionalBackendError(
                f"{self.name}: no public checkpoint is registered for this catalog entry.\n"
                f"Point it at one with: PARAM hf_id <huggingface-repo-id>"
            )
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise _missing("torch/transformers", "hf", self.name) from exc

        errors: list[str] = []
        lower = hf_id.lower()
        if "chronos" in lower:
            try:  # pragma: no cover - optional dependency
                from chronos import ChronosPipeline

                self._backend = (
                    "chronos",
                    ChronosPipeline.from_pretrained(
                        hf_id, device_map=self.params.get("device", "cpu")
                    ),
                )
                return self._backend
            except Exception as exc:  # noqa: BLE001
                errors.append(f"chronos: {exc}")
        if "timesfm" in lower:
            try:  # pragma: no cover - optional dependency
                import timesfm

                model = timesfm.TimesFm(
                    hparams=timesfm.TimesFmHparams(
                        backend="cpu",
                        per_core_batch_size=1,
                        horizon_len=int(self.params["horizon"]),
                    ),
                    checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=hf_id),
                )
                self._backend = ("timesfm", model)
                return self._backend
            except Exception as exc:  # noqa: BLE001
                errors.append(f"timesfm: {exc}")
        try:  # pragma: no cover - optional dependency
            from transformers import pipeline

            pipe = pipeline(
                "time-series-forecasting",
                model=hf_id,
                trust_remote_code=True,
                device=-1 if str(self.params.get("device", "cpu")) == "cpu" else 0,
            )
            self._backend = ("hf", pipe)
            return self._backend
        except Exception as exc:  # noqa: BLE001
            errors.append(f"transformers: {exc}")
        raise OptionalBackendError(
            f"{self.name}: could not load {hf_id}. Tried chronos/timesfm/transformers.\n"
            + "\n".join(f"  - {e}" for e in errors)
            + "\nInstall the optional stack with: uv pip install 'tfa[hf]'"
        )

    def _context(self, y: np.ndarray) -> np.ndarray:
        length = int(self.params.get("context") or 0)
        if length <= 0:
            length = min(y.size, 1024)
        return np.asarray(y[-length:], float)

    def _fit(self, y: np.ndarray) -> None:
        self.context_ = self._context(y)
        self._load_pipeline()
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        fitted[1:] = y[:-1]
        self.fitted_ = fitted

    def _samples(self, horizon: int) -> np.ndarray | None:
        kind, backend = self._load_pipeline()
        context = np.asarray(self.context_, float)
        if kind == "chronos":  # pragma: no cover - optional dependency
            import torch

            tensor = torch.tensor(context, dtype=torch.float32).reshape(1, -1)
            forecast = backend.predict(
                tensor,
                prediction_length=horizon,
                num_samples=int(self.params.get("num_samples") or 20),
            )
            arr = forecast.detach().cpu().numpy()
            arr = np.asarray(arr, float)
            return arr.reshape(-1, horizon)
        if kind == "timesfm":  # pragma: no cover - optional dependency
            point, _ = backend.forecast([context], freq=[0])
            return np.asarray(point, float).reshape(-1, horizon)
        if kind == "hf":  # pragma: no cover - optional dependency
            out = backend(context.tolist(), prediction_length=horizon)
            if isinstance(out, list) and out:
                first = out[0]
                if isinstance(first, dict):
                    for key in ("mean", "prediction", "forecast"):
                        if key in first:
                            return np.asarray(first[key], float).reshape(1, -1)
                    if "quantiles" in first:
                        return np.asarray(first["quantiles"], float).reshape(-1, horizon)
            arr = np.asarray(out, float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr
        return None

    def predict(self, horizon: int) -> Forecast:
        if not self._fitted:
            raise ModelError(f"{self.name}: model is not fitted")
        samples = self._samples(horizon)
        if samples is None or samples.size == 0:
            return super().predict(horizon)
        samples = np.nan_to_num(samples, nan=0.0)
        mean = samples.mean(axis=0)
        return Forecast(
            mean=mean[:horizon],
            lower80=np.quantile(samples, 0.1, axis=0)[:horizon],
            upper80=np.quantile(samples, 0.9, axis=0)[:horizon],
            lower95=np.quantile(samples, 0.025, axis=0)[:horizon],
            upper95=np.quantile(samples, 0.975, axis=0)[:horizon],
        )

    def _predict(self, horizon: int) -> np.ndarray:
        samples = self._samples(horizon)
        if samples is None:
            return np.full(horizon, float(self.context_[-1]))
        return np.asarray(samples, float).mean(axis=0)[:horizon]


class NeuralForecastEngine(_AdapterEngine):
    name = "neuralforecast"
    family = "deep"

    @classmethod
    def default_params(cls) -> dict:
        return {"klass": None, "input_size": 0, "freq": 1, "horizon": 24}

    def _make(self):
        try:  # pragma: no cover - optional dependency
            import neuralforecast.models as models
        except ImportError as exc:
            raise _missing("neuralforecast", "neural", self.name) from exc
        klass = self.params.get("klass")
        if not klass or not hasattr(models, klass):
            raise OptionalBackendError(f"{self.name}: unknown NeuralForecast class {klass!r}")
        return getattr(models, klass)

    def _fit(self, y: np.ndarray) -> None:
        cls = self._make()
        try:  # pragma: no cover - optional dependency
            import pandas as pd
            from neuralforecast import NeuralForecast
        except ImportError as exc:
            raise _missing("neuralforecast/pandas", "neural", self.name) from exc
        horizon = int(self.params.get("horizon") or 24)
        input_size = int(self.params.get("input_size") or 0)
        if input_size <= 0:
            m = int(self.params.get("seasonality") or 1)
            input_size = max(2 * horizon, 2 * m, 16)
        model = cls(h=horizon, input_size=input_size)
        frame = pd.DataFrame(
            {"unique_id": np.zeros(y.size, dtype=int), "ds": np.arange(y.size), "y": y}
        )
        nf = NeuralForecast(models=[model], freq=1)
        nf.fit(frame)
        self._nf = nf
        self._klass = cls
        self._history = y.copy()
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        fitted[1:] = y[:-1]
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        import pandas as pd  # pragma: no cover - imported with backend

        trained_h = int(self.params.get("horizon") or 24)
        if horizon > trained_h:
            raise OptionalBackendError(
                f"{self.name}: trained for horizon {trained_h}; retrain with "
                f"`tfa train ... PARAM horizon {horizon}`"
            )
        pred = self._nf.predict()
        column = pred.columns[-1]
        values = pd.to_numeric(pred[column], errors="coerce").to_numpy(dtype=float)
        return values[:horizon]


class StatsForecastEngine(_AdapterEngine):
    name = "statsforecast"
    family = "statistical"

    @classmethod
    def default_params(cls) -> dict:
        return {"klass": None, "season_length": 0, "freq": 1, "horizon": 24}

    def _make(self):
        try:  # pragma: no cover - optional dependency
            import statsforecast.models as models
        except ImportError as exc:
            raise _missing("statsforecast", "stats", self.name) from exc
        klass = self.params.get("klass")
        if not klass or not hasattr(models, klass):
            raise OptionalBackendError(f"{self.name}: unknown StatsForecast class {klass!r}")
        return getattr(models, klass)

    def _fit(self, y: np.ndarray) -> None:
        try:  # pragma: no cover - optional dependency
            import pandas as pd
            from statsforecast import StatsForecast
        except ImportError as exc:
            raise _missing("statsforecast", "stats", self.name) from exc
        cls = self._make()
        season_length = int(self.params.get("season_length") or 0)
        if season_length <= 0:
            season_length = int(self.params.get("seasonality") or 1)
        try:
            model = cls(season_length=season_length) if season_length > 1 else cls()
        except TypeError:
            model = cls()
        frame = pd.DataFrame(
            {"unique_id": np.zeros(y.size, dtype=int), "ds": np.arange(y.size), "y": y}
        )
        sf = StatsForecast(models=[model], freq=1)
        sf.fit(frame)
        self._sf = sf
        self._history = y.copy()
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        fitted[1:] = y[:-1]
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        pred = self._sf.predict(h=horizon)
        column = pred.columns[-1]
        return np.asarray(pred[column], float)[:horizon]


class DartsEngine(_AdapterEngine):
    name = "darts"
    family = "statistical"

    @classmethod
    def default_params(cls) -> dict:
        return {"klass": None, "season_length": 0, "horizon": 24}

    def _fit(self, y: np.ndarray) -> None:
        try:  # pragma: no cover - optional dependency
            import darts.models as models
            from darts import TimeSeries
        except ImportError as exc:
            raise _missing("darts", "darts", self.name) from exc
        klass = self.params.get("klass")
        if not klass or not hasattr(models, klass):
            raise OptionalBackendError(f"{self.name}: unknown darts class {klass!r}")
        kwargs: dict[str, Any] = {}
        season = int(self.params.get("season_length") or 0)
        if season <= 0:
            season = int(self.params.get("seasonality") or 0)
        if season > 1:
            kwargs["seasonal_periods"] = season
        cls = getattr(models, klass)
        if klass == "KalmanForecaster":
            kwargs = {}
        try:
            model = cls(**kwargs)
        except TypeError:
            model = cls()
        series = TimeSeries.from_values(np.asarray(y, float))
        model.fit(series)
        self._model = model
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        fitted[1:] = y[:-1]
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        pred = self._model.predict(horizon)
        return np.asarray(pred.values(), float).reshape(-1)[:horizon]


_ADAPTERS = {
    "hf": HFEngine,
    "neuralforecast": NeuralForecastEngine,
    "statsforecast": StatsForecastEngine,
    "darts": DartsEngine,
}


def build_adapter(entry: CatalogModel, params: dict[str, Any]):
    cls = _ADAPTERS.get(entry.backend)
    if cls is None:
        raise OptionalBackendError(f"no adapter for backend {entry.backend!r}")
    merged = {**entry.params, **params}
    if entry.backend != "hf" and not merged.get("klass"):
        merged["klass"] = entry.klass
    if entry.backend == "hf" and not merged.get("hf_id"):
        merged["hf_id"] = entry.hf_id
    engine = cls(**merged)
    engine.catalog_id = entry.id
    engine.name = entry.id
    engine.family = entry.family
    return engine
