"""Backtest-weighted ensembles and automatic model selection."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..metrics import backtest, mase
from .base import BaseEngine, ModelError
from .utils import resolve_seasonality

DEFAULT_CANDIDATES = (
    "seasonal_naive",
    "theta",
    "holt_winters",
    "arima",
    "prophet",
    "ridge",
)


class EnsembleEngine(BaseEngine):
    name = "ensemble"
    family = "ensemble"

    @classmethod
    def default_params(cls) -> dict:
        return {
            "seasonality": 0,
            "candidates": "",
            "mode": "ensemble",
            "holdout": 0,
            "epochs": 0,
        }

    # -- candidate handling -----------------------------------------------
    def _candidate_names(self) -> list[str]:
        raw = str(self.params.get("candidates") or "")
        names = [piece.strip() for piece in raw.split(",") if piece.strip()]
        if not names:
            names = list(DEFAULT_CANDIDATES)
        seen: list[str] = []
        for name in names:
            from . import resolve_engine_name

            canonical = resolve_engine_name(name)
            if canonical in {"ensemble", "auto"}:
                continue
            if canonical not in seen:
                seen.append(canonical)
        return seen

    def _candidate_params(self, m: int) -> dict[str, Any]:
        params: dict[str, Any] = {"seasonality": m}
        for key in ("epochs", "lr", "hidden", "fang"):
            value = self.params.get(key)
            if value not in (None, "", 0):
                params[key] = value
        return params

    # -- fit ---------------------------------------------------------------
    def _fit(self, y: np.ndarray) -> None:
        from . import build_engine

        n = y.size
        m = resolve_seasonality(y, self.params.get("seasonality"))
        self.seasonality_ = int(m)
        names = self._candidate_names()
        if not names:
            names = ["seasonal_naive"]
        if m > 1 and "sarima" not in names:
            names.append("sarima")
        holdout = int(self.params.get("holdout") or 0)
        if holdout <= 0:
            holdout = int(min(24, max(3, n // 5)))
        holdout = max(2, min(holdout, n // 2))
        train, truth = y[:-holdout], y[-holdout:]
        params = self._candidate_params(m)

        scored: list[tuple[str, float]] = []
        windows = max(1, int(self.params.get("windows") or 3))
        for name in names:
            score: float | None = None
            if windows > 1:
                try:
                    # Rolling-origin scoring is far less noisy than a single
                    # holdout and keeps `auto` from over-fitting one window.
                    report = backtest(
                        lambda n=name: build_engine(n, params),
                        y,
                        horizon=holdout,
                        windows=windows,
                        seasonality=m,
                        step=holdout,
                    )
                    if report.get("mase") is not None:
                        score = float(report["mase"])
                except Exception:  # noqa: BLE001 - fall through to the holdout
                    score = None
            if score is None:
                try:
                    engine = build_engine(name, params)
                    engine.fit(train)
                    pred = engine.predict(holdout).mean
                    score = mase(truth, pred, train, m)
                except Exception:  # noqa: BLE001 - auto mode must survive weak candidates
                    continue
                if not np.isfinite(score):
                    score = float(np.mean(np.abs(truth - pred)))
            scored.append((name, float(score)))

        if not scored:
            engine = build_engine("seasonal_naive", params)
            engine.fit(y)
            self.engines_ = [engine]
            self.candidate_names_ = ["seasonal_naive"]
            self.candidate_params_ = [params]
            self.candidate_scores_ = [1.0]
            self.weights_ = np.ones(1)
            self.fitted_ = engine.fitted_
            self.mode_ = "fallback"
            return

        mode = str(self.params.get("mode", "ensemble")).lower()
        if mode == "best":
            best = min(scored, key=lambda item: item[1])
            picked = [best]
        else:
            picked = scored

        names_out: list[str] = []
        scores_out: list[float] = []
        engines: list[BaseEngine] = []
        for name, score in picked:
            try:
                engine = build_engine(name, params)
                engine.fit(y)
            except Exception:  # noqa: BLE001
                continue
            names_out.append(name)
            scores_out.append(score)
            engines.append(engine)

        if not engines:
            engine = build_engine("naive", params)
            engine.fit(y)
            engines = [engine]
            names_out = ["naive"]
            scores_out = [1.0]

        scores = np.asarray(scores_out, float)
        scores[~np.isfinite(scores)] = np.nanmax(scores[np.isfinite(scores)], initial=1.0)
        if mode == "best":
            weights = np.ones(len(engines))
        else:
            floor = max(float(np.nanmedian(scores)) * 0.05, 1e-3)
            inv = 1.0 / np.maximum(scores, floor)
            weights = inv / inv.sum()
        self.engines_ = engines
        self.candidate_names_ = names_out
        self.candidate_scores_ = [float(s) for s in scores]
        self.candidate_params_ = [params for _ in engines]
        self.weights_ = np.asarray(weights, float)
        self.mode_ = mode

        length = min(len(engine.fitted_) for engine in engines)
        fitted = np.vstack([np.asarray(engine.fitted_[-length:], float) for engine in engines])
        averaged = np.average(fitted, axis=0, weights=self.weights_)
        self.fitted_ = np.concatenate([y[: n - length], averaged])

    # -- forecasting -------------------------------------------------------
    def _predict(self, horizon: int) -> np.ndarray:
        if not self.engines_:
            raise ModelError("ensemble: no fitted candidates")
        forecasts = []
        for engine in self.engines_:
            try:
                forecasts.append(engine.predict(horizon).mean)
            except Exception:  # noqa: BLE001
                forecasts.append(np.full(horizon, np.nan))
        matrix = np.vstack(forecasts)
        weights = np.asarray(self.weights_, float)
        mask = np.isfinite(matrix)
        weighted = np.nansum(matrix * weights[:, None], axis=0)
        denom = np.sum(mask * weights[:, None], axis=0)
        result = np.full(horizon, np.nan)
        valid = denom > 0
        result[valid] = weighted[valid] / denom[valid]
        if not np.any(np.isfinite(result)):
            raise ModelError("ensemble: all candidates failed to forecast")
        return result

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "mode": getattr(self, "mode_", None),
                "candidates": getattr(self, "candidate_names_", []),
                "weights": np.asarray(self.weights_).round(4).tolist()
                if hasattr(self, "weights_")
                else [],
            }
        )
        return info

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        engines = list(getattr(self, "engines_", []))
        if not engines:
            return False
        clones = [engine.clone() for engine in engines]
        for clone in clones:
            if not clone.absorb(values):
                return False
        self.engines_ = clones
        self.n_obs_ = int(values.size)
        self._refresh_nonnegative(values)
        return True

    # -- nested persistence -------------------------------------------------
    def to_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for key, value in self.__dict__.items():
            if key in {"params", "engines_", "candidate_params_"}:
                continue
            if key == "_fitted":
                state["fitted"] = bool(value)
            elif isinstance(value, np.ndarray):
                state[key] = value.copy()
            elif isinstance(value, (str, int, float, bool, type(None))):
                state[key] = value
            elif isinstance(value, (list, tuple)):
                state[key] = [
                    item.copy() if isinstance(item, np.ndarray) else item for item in value
                ]
            else:
                state[key] = str(value)
        for i, engine in enumerate(getattr(self, "engines_", [])):
            for key, value in engine.to_state().items():
                state[f"cand{i}::{key}"] = value
            state[f"cand{i}::__params"] = json.dumps(engine.params)
        state["candidate_params_"] = [
            dict(params) for params in getattr(self, "candidate_params_", [])
        ]
        return state

    def load_state(self, state: dict[str, Any]) -> BaseEngine:
        from . import build_engine

        self.candidate_names_ = list(state.get("candidate_names_", []))
        self.candidate_params_ = list(state.get("candidate_params_", []))
        engines: list[BaseEngine] = []
        for i, name in enumerate(self.candidate_names_):
            prefix = f"cand{i}::"
            sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            raw_params = sub.pop("__params", "{}")
            try:
                params = json.loads(raw_params) if isinstance(raw_params, str) else raw_params
            except (TypeError, json.JSONDecodeError):
                params = {}
            engine = build_engine(name, params or {})
            engine.load_state(sub)
            engines.append(engine)
        self.engines_ = engines
        for key, value in state.items():
            if "::" in key:
                continue
            self._validate_state_key(key)
            if key == "fitted":
                self._fitted = bool(value)
            elif isinstance(value, np.ndarray):
                setattr(self, key, value.copy())
            else:
                setattr(self, key, value)
        for key in ("weights_", "resid_", "fitted_"):
            if key in state:
                setattr(self, key, np.asarray(state[key], float).copy())
        return self


class AutoEngine(EnsembleEngine):
    name = "auto"
    family = "ensemble"

    @classmethod
    def default_params(cls) -> dict:
        return {
            "seasonality": 0,
            "candidates": "",
            "mode": "best",
            "holdout": 0,
            "epochs": 0,
        }
