"""A small, dependency-free autoregressive MLP with Adam and fine-tuning."""

from __future__ import annotations

import numpy as np

from .base import BaseEngine, ModelError, _as_series
from .regression import auto_lags


class _Adam:
    def __init__(self, params: list[np.ndarray], lr: float):
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(params, grads, strict=True)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            m_hat = self.m[i] / (1 - b1**self.t)
            v_hat = self.v[i] / (1 - b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


def _parse_hidden(value, lags: int) -> list[int]:
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", ",").split(",") if p.strip()]
        hidden = [int(p) for p in parts] or [64, 64]
    elif isinstance(value, (list, tuple)):
        hidden = [int(v) for v in value] or [64, 64]
    else:
        hidden = [64, 64]
    return [max(1, min(int(h), 512)) for h in hidden][:4]


class MLPEngine(BaseEngine):
    name = "mlp"
    family = "neural"

    @classmethod
    def default_params(cls) -> dict:
        return {
            "lags": 0,
            "hidden": "64,64",
            "epochs": 150,
            "lr": 0.01,
            "batch_size": 64,
            "seed": 7,
        }

    # -- architecture ------------------------------------------------------
    def _build(self, n_inputs: int, hidden: list[int]) -> None:
        self.sizes_ = [int(n_inputs), *hidden, 1]
        rng = np.random.default_rng(int(self.params.get("seed") or 7))
        weights = []
        for i in range(len(self.sizes_) - 1):
            fan_in, fan_out = self.sizes_[i], self.sizes_[i + 1]
            scale = np.sqrt(2.0 / max(1, fan_in))
            weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            weights.append(np.zeros(fan_out))
        self.weights_ = np.concatenate([w.reshape(-1) for w in weights])

    def _unpack(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        ws, bs, idx = [], [], 0
        sizes = self.sizes_
        for i in range(len(sizes) - 1):
            fan_in, fan_out = sizes[i], sizes[i + 1]
            size = fan_in * fan_out
            ws.append(self.weights_[idx : idx + size].reshape(fan_in, fan_out))
            idx += size
            bs.append(self.weights_[idx : idx + fan_out])
            idx += fan_out
        return ws, bs

    @staticmethod
    def _forward(
        X: np.ndarray, ws: list[np.ndarray], bs: list[np.ndarray]
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        acts = [X]
        pre = []
        for i, (w, b) in enumerate(zip(ws, bs, strict=True)):
            z = acts[-1] @ w + b
            if i < len(ws) - 1:
                pre.append(z)
                acts.append(np.maximum(z, 0.0))
            else:
                return z[:, 0], acts, pre
        raise ModelError("mlp: empty network")

    def _grads(
        self, X: np.ndarray, target: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        ws, bs = self._unpack()
        pred, acts, pre = self._forward(X, ws, bs)
        diff = pred - target
        loss = float(np.mean(diff * diff))
        delta = (2.0 * diff / max(1, X.shape[0]))[:, None]
        gws: list[np.ndarray] = [np.zeros(0)] * len(ws)
        gbs: list[np.ndarray] = [np.zeros(0)] * len(bs)
        for i in range(len(ws) - 1, -1, -1):
            gws[i] = acts[i].T @ delta
            gbs[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ ws[i].T) * (pre[i - 1] > 0)
        return gws, gbs, loss

    # -- training ----------------------------------------------------------
    def _windows(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.lags_
        X = np.column_stack([y[p - i - 1 : y.size - i - 1] for i in range(p)])
        return X, y[p:]

    def _train(self, X: np.ndarray, target: np.ndarray, epochs: int, lr: float) -> float:
        ws, bs = self._unpack()
        adam_target = ws + bs
        opt = _Adam(adam_target, lr)
        m = X.shape[0]
        batch_size = max(1, min(int(self.params.get("batch_size") or 64), m))
        rng = np.random.default_rng(int(self.params.get("seed") or 7))
        loss = float("nan")
        for _ in range(max(1, epochs)):
            if batch_size >= m:
                batches = [np.arange(m)]
            else:
                order = rng.permutation(m)
                batches = [order[i : i + batch_size] for i in range(0, m, batch_size)]
            for batch in batches:
                gws, gbs, loss = self._grads(X[batch], target[batch])
                opt.step(adam_target, [*gws, *gbs])
            _, _, loss = self._grads(X, target)
        self.loss_ = float(loss)
        return float(loss)

    def _fit_impl(
        self, y: np.ndarray, warm_start: bool, epochs: int | None = None, lr: float | None = None
    ) -> None:
        if y.size < 5:
            raise ModelError("mlp: need at least 5 observations")
        lags = int(self.params.get("lags") or 0)
        if lags <= 0:
            lags = auto_lags(y)
        self.lags_ = int(max(1, min(lags, max(1, y.size - 4))))
        hidden = _parse_hidden(self.params.get("hidden"), self.lags_)
        self.hidden_ = hidden
        expected = (
            self.lags_ * hidden[0]
            + hidden[0]
            + sum(hidden[i] * hidden[i + 1] + hidden[i + 1] for i in range(len(hidden) - 1))
            + hidden[-1]
            + 1
        )
        warm = (
            warm_start
            and hasattr(self, "weights_")
            and getattr(self, "sizes_", None) == [self.lags_, *hidden, 1]
        )
        if not warm or self.weights_.size != expected:
            self._build(self.lags_, hidden)

        X, target = self._windows(y)
        if not warm:
            self.x_mean_ = X.mean(axis=0)
            self.x_std_ = X.std(axis=0)
            self.x_std_[self.x_std_ < 1e-12] = 1.0
            self.y_mean_ = float(target.mean())
            self.y_std_ = float(target.std()) or 1.0
        Xs = (X - self.x_mean_) / self.x_std_
        ys = (target - self.y_mean_) / self.y_std_
        if epochs is None:
            configured = self.params.get("epochs")
            epochs = 150 if configured is None else configured
        epochs = max(1, int(epochs))
        lr_value = lr if lr is not None else self.params.get("lr")
        lr = float(0.01 if lr_value is None else lr_value)
        self.lr_ = lr
        self.epochs_done_ = int(epochs)
        self._train(Xs, ys, epochs, lr)

        fitted = np.empty_like(y)
        fitted[: self.lags_] = y[: self.lags_]
        pred, _, _ = self._forward(Xs, *self._unpack())
        fitted[self.lags_ :] = pred * self.y_std_ + self.y_mean_
        self.fitted_ = fitted
        self.history_ = y[-self.lags_ :].copy()

    def _fit(self, y: np.ndarray) -> None:
        self._fit_impl(y, warm_start=False)

    def finetune(self, y, epochs: int | None = None, lr: float | None = None, **kwargs) -> dict:
        values = _as_series(y)
        self.n_obs_ = int(values.size)
        self._nonnegative = bool(values.size and np.all(values >= 0))
        self._fit_impl(values, warm_start=True, epochs=epochs, lr=lr)
        self._fitted = True
        resid = values - self.fitted_
        self.resid_ = resid[np.isfinite(resid)]
        return {"engine": self.name, "epochs": self.epochs_done_, "loss": self.loss_}

    def _predict(self, horizon: int) -> np.ndarray:
        ws, bs = self._unpack()
        history = list(np.asarray(self.history_, float))
        p = self.lags_
        out = np.empty(horizon)
        for h in range(horizon):
            window = np.asarray(history[-p:][::-1], float)
            z = (window - self.x_mean_) / self.x_std_
            pred, _, _ = self._forward(z.reshape(1, -1), ws, bs)
            value = float(pred[0]) * self.y_std_ + self.y_mean_
            out[h] = value
            history.append(value)
        return out

    def absorb(self, y) -> bool:
        values = np.asarray(y, float).reshape(-1)
        if values.size < self.lags_:
            return False
        self._nonnegative = bool(values.size and np.all(values >= 0))
        self.history_ = values[-self.lags_ :].copy()
        self.n_obs_ = int(values.size)
        return True
