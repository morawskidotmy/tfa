"""Model catalog.

The catalog is the "registry" ``tfa pull`` and ``tfa run`` resolve against.  It
has three layers:

* ``builtin``        — implemented in this repository with numpy/pandas only.
* ``hf``             — time-series foundation models with published checkpoints
                       (runs through the optional ``transformers`` extra).
* ``neuralforecast``, ``statsforecast``, ``darts`` — well-known architectures
                       exposed through their upstream libraries (optional extras).

The foundation-model section follows the Papers with Code *Time-series
forecasting* task page, which currently ranks models on GIFT-Eval, BOOM,
BOOMLET, TIME, fev-bench, QuitoBench and the classic ETTh/Weather/Electricity/
Traffic/Exchange/ILI benchmarks.  ``hf_id`` is only filled in when a public
checkpoint is known; entries without one are still selectable and can be pointed
at a local/Hugging Face checkpoint with ``PARAM hf_id <repo-id>``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

PWC_TASK = "https://paperswithcode.co/tasks/time-series-forecasting"


@dataclass(frozen=True)
class CatalogModel:
    id: str
    description: str
    family: str = "statistical"
    backend: str = "builtin"
    klass: str | None = None
    params: dict = field(default_factory=dict)
    paper: str | None = None
    year: int | None = None
    hf_id: str | None = None
    benchmarks: tuple[str, ...] = ()
    requires: str | None = None
    tags: tuple[str, ...] = ()
    display: str | None = None

    @property
    def label(self) -> str:
        return self.display or self.id

    @property
    def runnable(self) -> bool:
        return self.backend == "builtin"


def _slug(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9.+_-]+", "-", text)
    return re.sub(r"-+", "-", text).strip("-")


# ---------------------------------------------------------------------------
# 1. Natively implemented engines (no extra dependencies)
# ---------------------------------------------------------------------------

BUILTIN_MODELS: list[CatalogModel] = [
    CatalogModel(
        "naive",
        "Random-walk / last-value forecast. The baseline every model must beat.",
        family="baseline",
        tags=("baseline", "fast"),
        display="Naive (last value)",
    ),
    CatalogModel(
        "mean",
        "Forecast the historical mean. Strong on stationary, low-variance series.",
        family="baseline",
        tags=("baseline", "fast"),
        display="Mean",
    ),
    CatalogModel(
        "drift",
        "Random walk with drift: last value plus the average historical slope.",
        family="baseline",
        tags=("baseline", "trend"),
        display="Drift",
    ),
    CatalogModel(
        "seasonal_naive",
        "Repeat the last observed season. Tough baseline for strongly seasonal data.",
        family="baseline",
        params={"seasonality": 0},
        tags=("baseline", "seasonality"),
        display="Seasonal naive",
    ),
    CatalogModel(
        "ses",
        "Simple exponential smoothing with an optimised level parameter.",
        family="exponential-smoothing",
        tags=("smoothing", "fast"),
        display="SES",
    ),
    CatalogModel(
        "holt",
        "Double exponential smoothing (level + trend), parameters optimised by SSE.",
        family="exponential-smoothing",
        tags=("smoothing", "trend"),
        display="Holt",
    ),
    CatalogModel(
        "holt_winters",
        "Triple exponential smoothing / ETS(A,A,A) or ETS(A,A,M) with additive or "
        "multiplicative seasonality.",
        family="exponential-smoothing",
        params={"seasonality": 0, "trend": "add", "seasonal": "add"},
        tags=("smoothing", "seasonality", "trend"),
        display="Holt-Winters",
    ),
    CatalogModel(
        "theta",
        "Theta method (Assimakopoulos–Nikolopoulos): SES blended with a theta line, "
        "with optional classical seasonal decomposition.",
        family="theta",
        params={"seasonality": 0, "theta": 2.0},
        paper="https://doi.org/10.1016/S0169-2070(00)00065-0",
        year=2000,
        benchmarks=("M3", "M4"),
        tags=("smoothing", "seasonality", "competition"),
        display="Theta (STM)",
    ),
    CatalogModel(
        "croston",
        "Croston's method for intermittent demand (optimised smoothing variant).",
        family="intermittent-demand",
        paper="https://doi.org/10.1057/jors.1972.50",
        year=1972,
        tags=("intermittent",),
        display="Croston",
    ),
    CatalogModel(
        "arima",
        "ARIMA(p,d,q) with Hannan–Rissanen estimation, automatic order search and "
        "analytic forecast intervals.",
        family="arima",
        params={"p": -1, "d": -1, "q": -1},
        tags=("statistical", "autoregressive"),
        display="ARIMA",
    ),
    CatalogModel(
        "sarima",
        "Seasonal ARIMA: seasonal differencing plus ARIMA on the deseasonalised series.",
        family="arima",
        params={"p": -1, "d": -1, "q": -1, "seasonality": 0, "seasonal_d": 1},
        tags=("statistical", "seasonality"),
        display="SARIMA",
    ),
    CatalogModel(
        "prophet",
        "Prophet-style additive model: linear trend plus Fourier seasonality fitted "
        "by ridge regression.",
        family="regression",
        params={"seasonality": 0, "fourier": 3, "changepoints": 0},
        paper="https://doi.org/10.1080/00031305.2017.1380080",
        year=2017,
        tags=("regression", "seasonality", "trend"),
        display="Prophet-style",
    ),
    CatalogModel(
        "ar",
        "Autoregressive linear model on lagged values (OLS).",
        family="regression",
        params={"lags": 0},
        tags=("regression", "autoregressive"),
        display="Linear AR",
    ),
    CatalogModel(
        "ridge",
        "Ridge-regularised autoregression; more stable than OLS on short series.",
        family="regression",
        params={"lags": 0, "alpha": 1.0},
        tags=("regression", "autoregressive"),
        display="Ridge AR",
    ),
    CatalogModel(
        "mlp",
        "Autoregressive MLP trained with Adam in numpy. Recursive multi-step "
        "forecasts, supports continued fine-tuning on new data.",
        family="neural",
        params={
            "lags": 0,
            "hidden": "64,64",
            "epochs": 150,
            "lr": 0.01,
            "batch_size": 64,
        },
        tags=("neural", "finetunable", "multistep"),
        display="MLP",
    ),
    CatalogModel(
        "ensemble",
        "Backtest-weighted ensemble of theta, Holt-Winters, ARIMA, Prophet-style, "
        "ridge and seasonal naive.",
        family="ensemble",
        params={"seasonality": 0, "weights": "mase"},
        tags=("ensemble", "auto"),
        display="Ensemble",
    ),
    CatalogModel(
        "auto",
        "Automatic model selection: backtests a candidate zoo on a rolling origin "
        "and keeps the best (or the inverse-MASE ensemble).",
        family="ensemble",
        params={"seasonality": 0, "candidates": "", "mode": "best"},
        tags=("auto", "ensemble"),
        display="Auto",
    ),
]


# ---------------------------------------------------------------------------
# 2. Foundation models from the Papers with Code task / GIFT-Eval leaderboard
# ---------------------------------------------------------------------------

_FOUNDATION: list[dict] = [
    dict(
        id="chronos-3-large",
        display="Chronos-3 (Large)",
        year=2026,
        paper="https://paperswithcode.co/paper/134545",
        description="Chronos-3: language-steerable time-series foundation model. "
        "Current #1 on GIFT-Eval, TIME and fev-bench.",
        benchmarks=("GIFT-Eval", "TIME", "fev-bench"),
        hf_id=None,
        tags=("zero-shot", "language-steerable"),
    ),
    dict(
        id="timestral-209m",
        display="Timestral-209M",
        year=2026,
        paper="https://paperswithcode.co/paper/2610.37585",
        description="Mistral's Timestral time-series foundation models; 209M parameter "
        "checkpoint ranked #2 on GIFT-Eval.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot",),
    ),
    dict(
        id="t0-gamma",
        display="t0-gamma",
        year=2026,
        paper="https://paperswithcode.co/paper/2609.24559",
        description="t0: in-context time-series foundation model with contextual "
        "conditioning; gamma variant.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "in-context"),
    ),
    dict(
        id="simons-297m",
        display="Simons-297M",
        year=2026,
        paper="https://paperswithcode.co/paper/133409",
        description="Simons open time-series foundation models (25M–297M) from Abel AI Lab.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "open"),
    ),
    dict(
        id="simons-178m",
        display="Simons-178M",
        year=2026,
        paper="https://paperswithcode.co/paper/133409",
        description="Simons open time-series foundation model, 178M parameters.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "open"),
    ),
    dict(
        id="simons-60m",
        display="Simons-60M",
        year=2026,
        paper="https://paperswithcode.co/paper/133409",
        description="Simons open time-series foundation model, 60M parameters.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "open"),
    ),
    dict(
        id="simons-25m",
        display="Simons-25M",
        year=2026,
        paper="https://paperswithcode.co/paper/133409",
        description="Simons open time-series foundation model, 25M parameters.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "open"),
    ),
    dict(
        id="toto-2.0-2.5b",
        display="Toto-2.0-2.5B",
        year=2026,
        paper="https://paperswithcode.co/paper/2605.20119",
        description="Toto 2.0: 2.5B-parameter scaling-era forecaster. Leads BOOM and BOOMLET.",
        benchmarks=("GIFT-Eval", "BOOM", "BOOMLET"),
        hf_id=None,
        tags=("zero-shot", "scaling"),
    ),
    dict(
        id="tirex-2",
        display="TiRex-2",
        year=2026,
        paper="https://paperswithcode.co/paper/2607.01204",
        description="TiRex-2: xLSTM-based foundation model generalised to multivariate "
        "data and streaming updates.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "streaming", "multivariate"),
    ),
    dict(
        id="pathfm-300m",
        display="PathFM-300M",
        year=2026,
        paper="https://paperswithcode.co/paper/2610.22358",
        description="PathFM: fast generative forecasting of multivariate trajectories.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "generative", "multivariate"),
    ),
    dict(
        id="patchtst-fm-r1",
        display="PatchTST-FM-r1",
        year=2026,
        paper="https://paperswithcode.co/paper/2602.06909",
        description="PatchTST foundation-model baseline; a deconstructed generic "
        "transformer that is surprisingly strong zero-shot.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "transformer"),
    ),
    dict(
        id="timer-s1",
        display="Timer-S1",
        year=2026,
        paper="https://paperswithcode.co/paper/2603.04791",
        description="Billion-scale serial-scaling time-series foundation model.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "transformer"),
    ),
    dict(
        id="chronos-2",
        display="Chronos-2",
        year=2025,
        paper="https://paperswithcode.co/paper/2510.15821",
        description="Chronos-2: universal univariate-to-multivariate forecaster built on "
        "a group-attention architecture.",
        benchmarks=("GIFT-Eval",),
        hf_id="amazon/chronos-2",
        tags=("zero-shot", "multivariate"),
    ),
    dict(
        id="flowstate-r1.1",
        display="FlowState-r1.1",
        year=2025,
        paper="https://paperswithcode.co/paper/2508.05287",
        description="FlowState: sampling-rate-invariant state-space forecaster.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "state-space"),
    ),
    dict(
        id="tirex",
        display="TiRex",
        year=2025,
        paper="https://paperswithcode.co/paper/2505.23719",
        description="TiRex: xLSTM zero-shot forecaster for long and short horizons.",
        benchmarks=("GIFT-Eval",),
        hf_id="NX-AI/TiRex",
        tags=("zero-shot", "xlstm"),
    ),
    dict(
        id="timesfm-2.5",
        display="TimesFM-2.5",
        year=2025,
        paper="https://paperswithcode.co/paper/2310.10688",
        description="Google TimesFM 2.5 decoder-only foundation model for time series.",
        benchmarks=("GIFT-Eval",),
        hf_id="google/timesfm-2.5-200m-pytorch",
        tags=("zero-shot", "decoder-only"),
    ),
    dict(
        id="ttm-r3",
        display="TTM-R3",
        year=2024,
        paper="https://paperswithcode.co/paper/2401.03955",
        description="IBM Tiny Time Mixers R3: small pre-trained mixers for zero/few-shot "
        "forecasting.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "tiny", "finetunable"),
    ),
    dict(
        id="moirai-2.0-r-small",
        display="Moirai 2.0 R-Small",
        year=2025,
        paper="https://paperswithcode.co/paper/2511.11698",
        description="Moirai 2.0: when less is more — compact universal forecaster.",
        benchmarks=("GIFT-Eval",),
        hf_id="Salesforce/moirai-2.0-R-small",
        tags=("zero-shot", "universal"),
    ),
    dict(
        id="toto-open-base-1.0",
        display="Toto Open Base 1.0",
        year=2025,
        paper="https://paperswithcode.co/paper/2505.14766",
        description="Datadog Toto open base model, trained with an observability focus.",
        benchmarks=("GIFT-Eval",),
        hf_id="Datadog/Toto-Open-Base-1.0",
        tags=("zero-shot", "observability"),
    ),
    dict(
        id="tempopfn",
        display="TempoPFN",
        year=2025,
        paper="https://paperswithcode.co/paper/2510.25502",
        description="TempoPFN: synthetic pre-training of linear RNNs for zero-shot forecasting.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "linear-rnn"),
    ),
    dict(
        id="tabpfn-ts",
        display="TabPFN-TS",
        year=2025,
        paper="https://paperswithcode.co/paper/2501.02945",
        description="TabPFN applied to time series through simple feature engineering.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "tabular"),
    ),
    dict(
        id="timebraid-2.5b",
        display="TimeBraid-2.5B",
        year=2026,
        paper="https://paperswithcode.co/paper/2609.29792",
        description="TimeBraid: unifying time series and language for understanding and "
        "forecasting.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "language"),
    ),
    dict(
        id="kairos-50m",
        display="Kairos-50M",
        year=2025,
        paper="https://paperswithcode.co/paper/2509.25826",
        description="Kairos: adaptive, parameter-efficient time-series foundation model.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "efficient"),
    ),
    dict(
        id="yinglong-300m",
        display="YingLong 300M",
        year=2025,
        paper="https://paperswithcode.co/paper/2506.11029",
        description="YingLong: delayed chain-of-thought output scaling for forecasting.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "large"),
    ),
    dict(
        id="sundial-base-128m",
        display="Sundial Base 128M",
        year=2025,
        paper="https://paperswithcode.co/paper/2502.00816",
        description="Sundial: generative time-series foundation model family.",
        benchmarks=("GIFT-Eval",),
        hf_id="thuml/sundial-base-128m",
        tags=("zero-shot", "generative"),
    ),
    dict(
        id="reverso-small",
        display="Reverso-Small",
        year=2026,
        paper="https://paperswithcode.co/paper/2602.17634",
        description="Reverso: efficient reversible foundation models for zero-shot forecasting.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "efficient"),
    ),
    dict(
        id="intern-s2-preview-397b",
        display="Intern-S2-Preview-397B",
        year=2026,
        paper="https://paperswithcode.co/paper/2608.13505",
        description="Intern-S2 scientific agentic foundation model, evaluated on GIFT-Eval.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "agentic"),
    ),
    dict(
        id="tabpfn-3.5",
        display="TabPFN-3.5",
        year=2026,
        paper="https://paperswithcode.co/paper/2609.17895",
        description="TabPFN-3.5 technical report; tabular foundation model also evaluated "
        "on forecasting tasks.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "tabular"),
    ),
    dict(
        id="tabsil-1.5",
        display="TabSil 1.5",
        year=2026,
        paper="https://paperswithcode.co/paper/134703",
        description="TabSil 1.5: reproducible tabular foundation model from published methods.",
        benchmarks=("GIFT-Eval",),
        hf_id=None,
        tags=("zero-shot", "tabular"),
    ),
    dict(
        id="chronos-t5-large",
        display="Chronos-T5 (Large)",
        year=2024,
        paper="https://arxiv.org/abs/2403.07815",
        description="Original Chronos T5-based foundation model; a solid local baseline.",
        benchmarks=("GIFT-Eval",),
        hf_id="amazon/chronos-t5-large",
        tags=("zero-shot",),
    ),
    dict(
        id="timesfm-1.0",
        display="TimesFM-1.0",
        year=2024,
        paper="https://arxiv.org/abs/2310.10688",
        description="Original Google TimesFM 200M decoder-only forecaster.",
        benchmarks=("GIFT-Eval",),
        hf_id="google/timesfm-1.0-200m-pytorch",
        tags=("zero-shot",),
    ),
]

FOUNDATION_MODELS = [
    CatalogModel(
        id=entry["id"],
        display=entry.get("display"),
        description=entry["description"],
        family="foundation",
        backend="hf",
        klass="hf",
        params={"hf_id": entry.get("hf_id")},
        paper=entry.get("paper"),
        year=entry.get("year"),
        hf_id=entry.get("hf_id"),
        benchmarks=tuple(entry.get("benchmarks", ("GIFT-Eval",))),
        requires="hf",
        tags=tuple(entry.get("tags", ())),
    )
    for entry in _FOUNDATION
]


# ---------------------------------------------------------------------------
# 3. Classic deep architectures (optional backends)
# ---------------------------------------------------------------------------

_DEEP = [
    (
        "patchtst",
        "PatchTST",
        2023,
        "https://arxiv.org/abs/2211.14730",
        "Patch-based transformer; strong long-horizon baseline.",
    ),
    (
        "itransformer",
        "iTransformer",
        2024,
        "https://arxiv.org/abs/2310.06625",
        "Inverted transformer that attends across variates.",
    ),
    (
        "timesnet",
        "TimesNet",
        2023,
        "https://arxiv.org/abs/2210.02186",
        "Temporal 2D-variation modelling with inception blocks.",
    ),
    (
        "dlinear",
        "DLinear",
        2023,
        "https://arxiv.org/abs/2205.13504",
        "Decomposition + linear layers; famously hard to beat.",
    ),
    (
        "autoformer",
        "Autoformer",
        2021,
        "https://arxiv.org/abs/2106.13008",
        "Auto-correlation decomposition transformer.",
    ),
    (
        "fedformer",
        "FEDformer",
        2022,
        "https://arxiv.org/abs/2201.12740",
        "Frequency-enhanced decomposed transformer.",
    ),
    (
        "informer",
        "Informer",
        2021,
        "https://arxiv.org/abs/2012.07436",
        "ProbSparse attention for long sequence forecasting.",
    ),
    (
        "nbeats",
        "N-BEATS",
        2020,
        "https://arxiv.org/abs/1905.10437",
        "Pure MLP basis-expansion stacks.",
    ),
    (
        "nhits",
        "N-HiTS",
        2023,
        "https://arxiv.org/abs/2201.12886",
        "Hierarchical interpolation multi-rate MLP.",
    ),
    (
        "tft",
        "TFT",
        2021,
        "https://arxiv.org/abs/1912.09363",
        "Temporal fusion transformer with variable selection.",
    ),
    (
        "deepar",
        "DeepAR",
        2017,
        "https://arxiv.org/abs/1704.04110",
        "Autoregressive probabilistic RNN.",
    ),
    ("lstm", "LSTM", 1997, "https://doi.org/10.1162/neco.1997.9.8.1735", "Autoregressive LSTM."),
    ("gru", "GRU", 2014, "https://arxiv.org/abs/1406.1078", "Gated recurrent unit forecaster."),
    ("tcn", "TCN", 2018, "https://arxiv.org/abs/1803.01271", "Temporal convolutional network."),
    (
        "tsmixer",
        "TSMixer",
        2023,
        "https://arxiv.org/abs/2303.06053",
        "All-MLP mixer for multivariate forecasting.",
    ),
]

NEURAL_MODELS = [
    CatalogModel(
        id=name,
        display=display,
        description=desc,
        family="deep",
        backend="neuralforecast",
        klass=display,
        params={"input_size": 0},
        paper=paper,
        year=year,
        benchmarks=("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic", "ILI"),
        requires="neural",
        tags=("deep", "trainable"),
    )
    for name, display, year, paper, desc in _DEEP
]


# ---------------------------------------------------------------------------
# 4. Statistical families exposed through statsforecast
# ---------------------------------------------------------------------------

_STATS = [
    ("autoarima", "AutoARIMA", "Automatic ARIMA order selection with drift and seasonality."),
    ("autoets", "AutoETS", "Automatic ETS model selection (error/trend/seasonal)."),
    ("autotheta", "AutoTheta", "Automatic theta-model selection."),
    ("mstl", "MSTL", "Multiple seasonal-trend decomposition with LOESS + ETS."),
    (
        "tbats",
        "TBATS",
        "Exponential smoothing with Box-Cox, ARMA errors and trigonometric seasonality.",
    ),
    ("adida", "ADIDA", "Aggregate-disaggregate intermittent demand approach."),
    ("imapa", "IMAPA", "Multiple aggregation prediction algorithm for intermittent demand."),
    ("tsb", "TSB", "Teunter–Syntetos–Babai intermittent-demand smoothing."),
    ("windowaverage", "WindowAverage", "Rolling-window mean forecast."),
    ("seasonalwindowaverage", "SeasonalWindowAverage", "Seasonal rolling-window mean forecast."),
]

STATS_MODELS = [
    CatalogModel(
        id=name,
        display=display,
        description=desc,
        family="statistical",
        backend="statsforecast",
        klass=display,
        params={"season_length": 0},
        paper="https://github.com/Nixtla/statsforecast",
        requires="stats",
        tags=("statistical", "fast"),
    )
    for name, display, desc in _STATS
]


# ---------------------------------------------------------------------------
# 5. Darts-only models
# ---------------------------------------------------------------------------

DARTS_MODELS = [
    CatalogModel(
        id="bats",
        display="BATS",
        description="Box-Cox ARMA trend seasonal model.",
        family="statistical",
        backend="darts",
        klass="BATS",
        params={"season_length": 0},
        paper="https://doi.org/10.1016/j.ijforecast.2011.06.002",
        year=2011,
        requires="darts",
        tags=("statistical", "seasonality"),
    ),
    CatalogModel(
        id="exponential_smoothing",
        display="ExponentialSmoothing",
        description="Darts exponential smoothing with automatic seasonal period detection.",
        family="exponential-smoothing",
        backend="darts",
        klass="ExponentialSmoothing",
        params={"season_length": 0},
        requires="darts",
        tags=("smoothing",),
    ),
    CatalogModel(
        id="kalman_forecaster",
        display="KalmanForecaster",
        description="Darts Kalman-filter forecaster with state-space dynamic regression.",
        family="state-space",
        backend="darts",
        klass="KalmanForecaster",
        requires="darts",
        tags=("state-space",),
    ),
]


CATALOG: list[CatalogModel] = [
    *BUILTIN_MODELS,
    *FOUNDATION_MODELS,
    *NEURAL_MODELS,
    *STATS_MODELS,
    *DARTS_MODELS,
]

BY_ID: dict[str, CatalogModel] = {m.id: m for m in CATALOG}

ALIASES: dict[str, str] = {
    "last": "naive",
    "randomwalk": "naive",
    "random-walk": "naive",
    "rw": "naive",
    "average": "mean",
    "seasonal": "seasonal_naive",
    "seasonalnaive": "seasonal_naive",
    "snaive": "seasonal_naive",
    "hw": "holt_winters",
    "holt-winters": "holt_winters",
    "holtwinters": "holt_winters",
    "ets": "holt_winters",
    "theta2": "theta",
    "stm": "theta",
    "auto-theta": "autotheta",
    "autoarima": "autoarima",
    "auto-arima": "autoarima",
    "auto-ets": "autoets",
    "linear": "ar",
    "linear-ar": "ar",
    "ridgear": "ridge",
    "prophet-lite": "prophet",
    "chronos": "chronos-3-large",
    "chronos3": "chronos-3-large",
    "chronos2": "chronos-2",
    "timesfm": "timesfm-2.5",
    "toto": "toto-open-base-1.0",
    "toto2": "toto-2.0-2.5b",
    "moirai": "moirai-2.0-r-small",
    "ttm": "ttm-r3",
    "sundial": "sundial-base-128m",
    "patchtst-fm": "patchtst-fm-r1",
    "n-beats": "nbeats",
    "n-hits": "nhits",
    "temporal-fusion-transformer": "tft",
}


def _normalize(name: str) -> str:
    return _slug(name.replace(" ", "-"))


@lru_cache(maxsize=512)
def resolve(name: str) -> CatalogModel | None:
    """Resolve a user supplied model name to a catalog entry (or ``None``)."""
    if not name:
        return None
    key = _normalize(name)
    if key in BY_ID:
        return BY_ID[key]
    if key in ALIASES:
        return BY_ID.get(ALIASES[key])
    # display-label match, e.g. "Chronos-3 (Large)"
    for model in CATALOG:
        if model.display and _normalize(model.display) == key:
            return model
    # tolerate suffixes such as ``-ft`` / ``-zero-shot`` on leaderboard names
    trimmed = re.sub(r"-(ft|zero-shot|pretrained|small|base)$", "", key)
    if trimmed != key:
        for model in CATALOG:
            if _normalize(model.id) == trimmed or (
                model.display and _normalize(model.display) == trimmed
            ):
                return model
    return None


def get(name: str) -> CatalogModel:
    model = resolve(name)
    if model is None:
        raise KeyError(name)
    return model


def search(
    query: str = "", family: str | None = None, backend: str | None = None
) -> list[CatalogModel]:
    q = query.lower().strip()
    result = []
    for model in CATALOG:
        if family and model.family != family:
            continue
        if backend and model.backend != backend:
            continue
        if q:
            haystack = " ".join(
                [model.id, model.label, model.description, model.family, model.backend, *model.tags]
            ).lower()
            if q not in haystack:
                continue
        result.append(model)
    return result


def families() -> list[str]:
    return sorted({m.family for m in CATALOG})


def backends() -> list[str]:
    return sorted({m.backend for m in CATALOG})
