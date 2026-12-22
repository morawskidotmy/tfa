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
    family_id: str | None = None
    requires: str = "hf"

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
        # Adapters are not serialized; their checkpoints live upstream. Keep
        # plain state for cloning, but never stringify backend objects.
        state: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key in {"params", "_backend"}:
                continue
            if key == "_fitted":
                state["fitted"] = bool(value)
            elif isinstance(value, (np.ndarray, str, int, float, bool, type(None))):
                state[key] = value
            elif isinstance(value, (list, tuple)):
                state[key] = list(value)
        return state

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
        if "chronos-3" in lower:
            try:
                from chronos import Chronos3Pipeline

                device = str(self.params.get("device", "cpu"))
                kwargs = {}
                if device != "cpu":
                    kwargs["device_map"] = device
                pipeline_obj = Chronos3Pipeline.from_pretrained(hf_id, **kwargs)
                self._backend = ("chronos", pipeline_obj)
                return self._backend
            except Exception as exc:
                errors.append(f"chronos-3: {exc}")
        if "chronos-bolt" in lower:
            try:
                from chronos import ChronosBoltPipeline

                kwargs = {}
                if str(self.params.get("device", "cpu")) != "cpu":
                    kwargs["device_map"] = self.params["device"]
                pipeline_obj = ChronosBoltPipeline.from_pretrained(hf_id, **kwargs)
                self._backend = ("chronos", pipeline_obj)
                return self._backend
            except Exception as exc:
                errors.append(f"chronos-bolt: {exc}")
        if "chronos-2" in lower:
            try:
                from chronos import Chronos2Pipeline

                kwargs = {}
                if str(self.params.get("device", "cpu")) != "cpu":
                    kwargs["device_map"] = self.params["device"]
                pipeline_obj = Chronos2Pipeline.from_pretrained(hf_id, **kwargs)
                self._backend = ("chronos", pipeline_obj)
                return self._backend
            except Exception as exc:
                errors.append(f"chronos-2: {exc}")
        if "chronos-t5" in lower or ("amazon/chronos" in lower and "bolt" not in lower):
            try:
                from chronos import ChronosPipeline

                kwargs = {}
                if str(self.params.get("device", "cpu")) != "cpu":
                    kwargs["device_map"] = self.params["device"]
                pipeline_obj = ChronosPipeline.from_pretrained(hf_id, **kwargs)
                self._backend = ("chronos", pipeline_obj)
                return self._backend
            except Exception as exc:
                errors.append(f"chronos-t5: {exc}")
        if "timesfm" in lower:
            try:
                import timesfm

                if hasattr(timesfm, "TimesFM_2p5_200M_torch") and (
                    "2.5" in lower or "2p5" in lower
                ):
                    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(hf_id)
                    model.compile(
                        timesfm.ForecastConfig(
                            max_context=512, max_horizon=max(128, int(self.params["horizon"]))
                        )
                    )
                    self._backend = ("timesfm25", model)
                    return self._backend
                if hasattr(timesfm, "TimesFM3Forecaster"):
                    model = timesfm.TimesFM3Forecaster.from_pretrained(hf_id)
                    self._backend = ("timesfm3", model)
                    return self._backend
            except Exception as exc:
                errors.append(f"timesfm: {exc}")
        if "timestral" in lower:
            try:
                from timestral import TimestralForecaster

                model = TimestralForecaster.from_pretrained(hf_id, device="cpu")
                self._backend = ("timestral", model)
                return self._backend
            except Exception as exc:
                errors.append(f"timestral: {exc}")
        if "toto" in lower:
            try:
                from toto2 import Toto2Model

                model = Toto2Model.from_pretrained(hf_id)
                model.eval()
                self._backend = ("toto", model)
                return self._backend
            except Exception as exc:
                errors.append(f"toto: {exc}")
        if "tirex" in lower:
            try:
                from tirex2 import load_model

                model = load_model(hf_id, device="cpu")
                self._backend = ("tirex", model)
                return self._backend
            except Exception as exc:
                errors.append(f"tirex: {exc}")
        try:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                trust_remote_code=True,
                local_files_only=False,
            )
            self._backend = ("sundial", model)
            return self._backend
        except Exception as exc:
            errors.append(f"sundial/transformers: {exc}")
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
        if kind == "chronos":
            import torch

            if "3" in str(self.hf_id).lower() or "chronos-2" in str(self.hf_id).lower():
                tensor = torch.tensor(context, dtype=torch.float32).reshape(1, 1, -1)
            else:
                tensor = torch.tensor(context, dtype=torch.float32).reshape(1, -1)
            if "bolt" in str(self.hf_id).lower() or "chronos-t5" in str(self.hf_id).lower():
                forecast = backend.predict(tensor, prediction_length=horizon)
            else:
                forecast = backend.predict(
                    tensor,
                    prediction_length=horizon,
                )
            arr = (
                forecast.detach().cpu().numpy()
                if hasattr(forecast, "detach")
                else np.asarray(forecast, float)
            )
            arr = np.asarray(arr, float)
            arr = arr.reshape(-1, horizon)
            return arr
        if kind == "timesfm25":
            point, quantiles = backend.forecast(horizon, [context])
            point = np.asarray(point, float).reshape(-1, horizon)
            quantiles = np.asarray(quantiles, float)
            if quantiles.size:
                quantiles = quantiles.reshape(
                    -1, horizon, quantiles.size // max(1, point.shape[0] * horizon)
                )
                quantiles = quantiles[0]
                if quantiles.shape[0] == horizon:
                    rows = quantiles.T
                    if rows.shape[1] == horizon:
                        return np.vstack([point, rows])
            return point
        if kind == "timesfm3":
            out = backend.predict(context, horizon=horizon, return_quantiles=True)
            if out.quantiles is not None:
                quantiles = np.asarray(out.quantiles, float)
                if quantiles.ndim == 2:
                    quantiles = quantiles.reshape(horizon, -1)
                    rows = np.vstack([np.asarray(out.forecast, float).reshape(1, -1), quantiles.T])
                    if rows.shape[1] == horizon:
                        return rows
                elif quantiles.ndim == 3:
                    quantiles = quantiles.reshape(-1, horizon, quantiles.shape[-1])
                    quantiles = quantiles[0].T
                    if quantiles.shape[1] == horizon:
                        return np.vstack(
                            [np.asarray(out.forecast, float).reshape(1, -1), quantiles]
                        )
            return np.asarray(out.forecast, float).reshape(1, -1)
        if kind == "timestral":
            out = backend.forecast(context, prediction_length=horizon)
            median = np.asarray(out.median, float).reshape(-1)
            quantiles = np.asarray(getattr(out, "quantiles", []), float)
            if quantiles.size:
                quantiles = np.asarray(quantiles, float)
                if quantiles.ndim == 3:
                    quantiles = quantiles.reshape(quantiles.shape[0], horizon, -1)
                    quantiles = quantiles[0]
                elif quantiles.ndim == 2:
                    quantiles = quantiles.reshape(horizon, -1)
                if quantiles.shape[0] == horizon:
                    # Quantiles are (horizon, quantile_level); transpose to
                    # (quantile, horizon) and retain the median row too.
                    rows = np.asarray(quantiles).T
                    if rows.shape[1] == horizon:
                        return np.vstack([median.reshape(1, -1), rows])
            return median.reshape(1, -1)
        if kind == "toto":
            import torch

            target = torch.tensor(context, dtype=torch.float32).reshape(1, 1, -1)
            patch = 32
            pad = (-target.shape[-1]) % patch
            if pad:
                target = torch.nn.functional.pad(target, (pad, 0))
            mask = torch.ones_like(target, dtype=torch.bool)
            ids = torch.zeros(1, 1, dtype=torch.long)
            quantiles = backend.forecast(
                {"target": target, "target_mask": mask, "series_ids": ids},
                horizon=horizon,
                decode_block_size=768,
                has_missing_values=False,
            )
            arr = quantiles.detach().cpu().numpy()
            arr = np.asarray(arr, float)
            if arr.ndim == 4:
                arr = arr[:, 0, 0, :]
            elif arr.ndim == 3:
                arr = arr[:, 0, :]
            return arr.reshape(-1, horizon)
        if kind == "tirex":
            import torch
            from tirex2 import TimeseriesType

            target = torch.tensor(context, dtype=torch.float32).reshape(1, -1)
            ts = TimeseriesType(target=target, past_covariates=None, future_covariates=None)
            arr = backend.forecast([ts], prediction_length=horizon, output_type="numpy")
            arr = np.asarray(arr, float)
            arr = arr.reshape(-1, horizon)
            return arr
        if kind == "sundial":
            import torch

            tensor = torch.tensor(context, dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                out = backend.generate(
                    inputs=tensor,
                    max_new_tokens=horizon,
                    num_samples=int(self.params.get("num_samples") or 20),
                )
            arr = out.detach().cpu().numpy() if hasattr(out, "detach") else np.asarray(out, float)
            arr = np.asarray(arr, float)
            return arr.reshape(-1, horizon)
        if kind == "hf":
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
        horizon = max(1, int(horizon))
        samples = self._samples(horizon)
        if samples is None or np.asarray(samples).size == 0:
            context = getattr(self, "context_", None)
            if context is not None and len(context) and np.isfinite(float(context[-1])):
                fallback = np.full(horizon, float(context[-1]))
                return Forecast(
                    mean=fallback,
                    lower80=fallback.copy(),
                    upper80=fallback.copy(),
                    lower95=fallback.copy(),
                    upper95=fallback.copy(),
                )
            raise ModelError(f"{self.name}: backend returned no samples")
        samples = np.asarray(samples, dtype=float)
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        elif samples.ndim != 2:
            samples = samples.reshape(samples.shape[0], -1)
        samples = np.where(np.isfinite(samples), samples, 0.0)
        if samples.shape[1] < horizon:
            samples = np.pad(samples, ((0, 0), (0, horizon - samples.shape[1])), mode="edge")
        samples = samples[:, :horizon]
        mean = samples.mean(axis=0)
        lower80 = np.quantile(samples, 0.1, axis=0)
        upper80 = np.quantile(samples, 0.9, axis=0)
        lower95 = np.quantile(samples, 0.025, axis=0)
        upper95 = np.quantile(samples, 0.975, axis=0)
        if not all(
            np.all(np.isfinite(array)) for array in (mean, lower80, upper80, lower95, upper95)
        ):
            raise ModelError(f"{self.name}: produced a non-finite forecast")
        if self._nonnegative:
            mean = np.maximum(mean, 0.0)
            lower80 = np.maximum(lower80, 0.0)
            upper80 = np.maximum(upper80, 0.0)
            lower95 = np.maximum(lower95, 0.0)
            upper95 = np.maximum(upper95, 0.0)
        return Forecast(
            mean=mean,
            lower80=lower80,
            upper80=upper80,
            lower95=lower95,
            upper95=upper95,
        )

    def _predict(self, horizon: int) -> np.ndarray:
        samples = self._samples(horizon)
        if samples is None or np.asarray(samples).size == 0:
            context = getattr(self, "context_", None)
            if context is not None and len(context) and np.isfinite(float(context[-1])):
                return np.full(horizon, float(context[-1]))
            raise ModelError(f"{self.name}: backend returned no samples")
        samples = np.asarray(samples, dtype=float)
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        elif samples.ndim != 2:
            samples = samples.reshape(samples.shape[0], -1)
        samples = np.where(np.isfinite(samples), samples, 0.0)
        if samples.shape[1] < horizon:
            samples = np.pad(samples, ((0, 0), (0, horizon - samples.shape[1])), mode="edge")
        return samples[:, :horizon].mean(axis=0)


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
        self.trained_horizon_ = horizon
        self._history = y.copy()
        fitted = np.empty_like(y)
        fitted[0] = y[0]
        fitted[1:] = y[:-1]
        self.fitted_ = fitted

    def _predict(self, horizon: int) -> np.ndarray:
        import pandas as pd  # pragma: no cover - imported with backend

        trained_h = int(getattr(self, "trained_horizon_", None) or self.params.get("horizon") or 24)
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
