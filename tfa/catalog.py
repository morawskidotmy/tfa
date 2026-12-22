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
    family_id: str | None = None
    params_count: int | None = None
    variant: str | None = None
    note: str | None = None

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

_FOUNDATION_FAMILIES: list[dict] = [
    {
        "key": "chronos-3",
        "label": "Chronos-3",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/134545",
        "description": "Chronos-3: language-steerable time-series foundation model. Current #1 on "
        "GIFT-Eval, TIME and fev-bench.",
        "benchmarks": ("GIFT-Eval", "TIME", "fev-bench"),
        "tags": ("zero-shot", "language-steerable"),
        "variants": [
            {
                "slug": "tiny",
                "label": "Tiny",
                "hf_id": "amazon/chronos-3-tiny",
                "params": 24_742_254,
            },
            {
                "slug": "mini",
                "label": "Mini",
                "hf_id": "amazon/chronos-3-mini",
                "params": 46_430_990,
            },
            {
                "slug": "small",
                "label": "Small",
                "hf_id": "amazon/chronos-3-small",
                "params": 155_645_134,
            },
            {
                "slug": "base",
                "label": "Base",
                "hf_id": "amazon/chronos-3-base",
                "params": 473_358_766,
            },
            {
                "slug": "large",
                "label": "Large",
                "hf_id": "amazon/chronos-3-large",
                "params": 1_507_479_406,
            },
        ],
    },
    {
        "key": "chronos-2",
        "label": "Chronos-2",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2510.15821",
        "description": "Chronos-2: universal univariate-to-multivariate forecaster built on a "
        "group-attention architecture.",
        "benchmarks": ("GIFT-Eval", "BOOM", "BOOMLET"),
        "tags": ("zero-shot", "multivariate"),
        "variants": [
            {
                "slug": "119m",
                "label": "119M",
                "id": "chronos-2",
                "hf_id": "amazon/chronos-2",
                "params": 119_477_664,
            },
        ],
    },
    {
        "key": "chronos-t5",
        "label": "Chronos-T5",
        "year": 2024,
        "paper": "https://arxiv.org/abs/2403.07815",
        "description": "Original Chronos T5-based foundation model; a solid local baseline.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot",),
        "variants": [
            {
                "slug": "tiny",
                "label": "Tiny",
                "hf_id": "amazon/chronos-t5-tiny",
                "params": 8_394_496,
            },
            {
                "slug": "mini",
                "label": "Mini",
                "hf_id": "amazon/chronos-t5-mini",
                "params": 20_456_192,
            },
            {
                "slug": "small",
                "label": "Small",
                "hf_id": "amazon/chronos-t5-small",
                "params": 46_154_240,
            },
            {
                "slug": "base",
                "label": "Base",
                "hf_id": "amazon/chronos-t5-base",
                "params": 201_374_976,
            },
            {
                "slug": "large",
                "label": "Large",
                "hf_id": "amazon/chronos-t5-large",
                "params": 708_963_328,
            },
        ],
    },
    {
        "key": "chronos-bolt",
        "label": "Chronos-Bolt",
        "year": 2024,
        "paper": "https://arxiv.org/abs/2403.07815",
        "description": "Chronos-Bolt: faster, patched Chronos variants with the same zero-shot API.",
        "benchmarks": ("BOOM", "BOOMLET", "fev-bench"),
        "tags": ("zero-shot", "fast"),
        "variants": [
            {
                "slug": "tiny",
                "label": "Tiny",
                "hf_id": "amazon/chronos-bolt-tiny",
                "params": 8_652_672,
            },
            {
                "slug": "mini",
                "label": "Mini",
                "hf_id": "amazon/chronos-bolt-mini",
                "params": 21_236_096,
            },
            {
                "slug": "small",
                "label": "Small",
                "hf_id": "amazon/chronos-bolt-small",
                "params": 47_718_016,
            },
            {
                "slug": "base",
                "label": "Base",
                "hf_id": "amazon/chronos-bolt-base",
                "params": 205_292_928,
            },
        ],
    },
    {
        "key": "timesfm",
        "label": "TimesFM",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2310.10688",
        "description": "Google TimesFM decoder-only foundation model family.",
        "benchmarks": ("GIFT-Eval", "BOOM", "fev-bench"),
        "tags": ("zero-shot", "decoder-only"),
        "variants": [
            {
                "slug": "1.0-200m",
                "label": "1.0 (200M)",
                "id": "timesfm-1.0",
                "hf_id": "google/timesfm-1.0-200m-pytorch",
                "params": 200_000_000,
            },
            {
                "slug": "2.0-500m",
                "label": "2.0 (500M)",
                "id": "timesfm-2.0-500m",
                "hf_id": "google/timesfm-2.0-500m-pytorch",
                "params": 498_828_960,
            },
            {
                "slug": "2.5-200m",
                "label": "2.5 (200M)",
                "id": "timesfm-2.5",
                "hf_id": "google/timesfm-2.5-200m-pytorch",
                "params": 231_289_280,
            },
            {
                "slug": "3.0",
                "label": "3.0",
                "id": "timesfm-3.0",
                "hf_id": "google/timesfm-3.0-pytorch",
                "params": 330_710_976,
            },
        ],
    },
    {
        "key": "moirai",
        "label": "Moirai",
        "year": 2024,
        "paper": "https://paperswithcode.co/paper/2511.11698",
        "description": "Salesforce Moirai universal forecasting family, including 1.0, 1.1, 2.0 and "
        "mixture-of-experts variants.",
        "benchmarks": ("GIFT-Eval", "BOOM", "fev-bench"),
        "tags": ("zero-shot", "universal"),
        "variants": [
            {
                "slug": "1.0-small",
                "label": "1.0 Small",
                "hf_id": "Salesforce/moirai-1.0-R-small",
                "params": 13_827_528,
            },
            {
                "slug": "1.0-base",
                "label": "1.0 Base",
                "hf_id": "Salesforce/moirai-1.0-R-base",
                "params": 91_357_728,
            },
            {
                "slug": "1.0-large",
                "label": "1.0 Large",
                "hf_id": "Salesforce/moirai-1.0-R-large",
                "params": 310_970_624,
            },
            {
                "slug": "1.1-small",
                "label": "1.1 Small",
                "hf_id": "Salesforce/moirai-1.1-R-small",
                "params": 13_827_528,
            },
            {
                "slug": "1.1-base",
                "label": "1.1 Base",
                "hf_id": "Salesforce/moirai-1.1-R-base",
                "params": 91_357_728,
            },
            {
                "slug": "1.1-large",
                "label": "1.1 Large",
                "hf_id": "Salesforce/moirai-1.1-R-large",
                "params": 310_970_624,
            },
            {
                "slug": "2.0-r-small",
                "label": "2.0 R-Small",
                "id": "moirai-2.0-r-small",
                "hf_id": "Salesforce/moirai-2.0-R-small",
                "params": 11_387_208,
            },
            {
                "slug": "moe-small",
                "label": "MoE Small",
                "hf_id": "Salesforce/moirai-moe-1.0-R-small",
                "params": 117_099_528,
            },
            {
                "slug": "moe-base",
                "label": "MoE Base",
                "hf_id": "Salesforce/moirai-moe-1.0-R-base",
                "params": 935_361_504,
            },
        ],
    },
    {
        "key": "toto",
        "label": "Toto",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2605.20119",
        "description": "Datadog Toto family: 1.0 open base plus the 2.0 scaling-era checkpoints.",
        "benchmarks": ("GIFT-Eval", "BOOM", "BOOMLET"),
        "tags": ("zero-shot", "scaling"),
        "variants": [
            {
                "slug": "2.0-4m",
                "label": "2.0 (4M)",
                "hf_id": "Datadog/Toto-2.0-4m",
                "params": 4_144_448,
            },
            {
                "slug": "2.0-22m",
                "label": "2.0 (22M)",
                "hf_id": "Datadog/Toto-2.0-22m",
                "params": 21_915_584,
            },
            {
                "slug": "2.0-313m",
                "label": "2.0 (313M)",
                "hf_id": "Datadog/Toto-2.0-313m",
                "params": 312_684_608,
            },
            {
                "slug": "2.0-1b",
                "label": "2.0 (1B)",
                "hf_id": "Datadog/Toto-2.0-1B",
                "params": 1_041_033_024,
            },
            {
                "slug": "2.0-2.5b",
                "label": "2.0 (2.5B)",
                "id": "toto-2.0-2.5b",
                "hf_id": "Datadog/Toto-2.0-2.5B",
                "params": 2_454_281_792,
            },
            {
                "slug": "2.0-2.5b-ft",
                "label": "2.0 (2.5B FT)",
                "id": "toto-2.0-2.5b-ft",
                "hf_id": "Datadog/Toto-2.0-2.5B-FT",
                "params": 2_454_281_792,
            },
            {
                "slug": "open-base-1.0",
                "label": "Open Base 1.0",
                "id": "toto-open-base-1.0",
                "hf_id": "Datadog/Toto-Open-Base-1.0",
                "params": 151_306_080,
            },
        ],
    },
    {
        "key": "tirex",
        "label": "TiRex",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2505.23719",
        "description": "NX-AI TiRex xLSTM forecasters, including the streaming/multivariate TiRex-2 "
        "checkpoints.",
        "benchmarks": ("GIFT-Eval", "fev-bench"),
        "tags": ("zero-shot", "xlstm"),
        "variants": [
            {"slug": "1.0", "label": "1.0", "id": "tirex", "hf_id": "NX-AI/TiRex", "params": None},
            {
                "slug": "1.1-gifteval",
                "label": "1.1 GIFT-Eval",
                "hf_id": "NX-AI/TiRex-1.1-gifteval",
                "params": None,
            },
            {
                "slug": "2.0",
                "label": "2.0",
                "id": "tirex-2",
                "hf_id": "NX-AI/TiRex-2",
                "params": 82_501_744,
            },
            {
                "slug": "2.0-fevbench",
                "label": "2.0 fev-bench",
                "id": "tirex-2-fevbench",
                "hf_id": "NX-AI/TiRex-2-fevbench",
                "params": 82_501_744,
            },
            {
                "slug": "2.0-gifteval-zs",
                "label": "2.0 GIFT-Eval zero-shot",
                "id": "tirex-2-gifteval-zs",
                "hf_id": "NX-AI/TiRex-2-gifteval-zs",
                "params": 82_501_744,
            },
            {
                "slug": "2.0-gifteval-pretrain",
                "label": "2.0 GIFT-Eval pretrain",
                "id": "tirex-2-gifteval-pretrain",
                "hf_id": "NX-AI/TiRex-2-gifteval-pretrain",
                "params": 82_501_744,
            },
        ],
    },
    {
        "key": "timestral",
        "label": "Timestral",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2610.37585",
        "description": "Mistral's Timestral time-series foundation models, from 5M to 209M parameters.",
        "benchmarks": ("GIFT-Eval", "TIME", "fev-bench"),
        "tags": ("zero-shot",),
        "variants": [
            {"slug": "5m", "label": "5M", "hf_id": "mistralai/Timestral-5M", "params": 5_208_960},
            {
                "slug": "28m",
                "label": "28M",
                "hf_id": "mistralai/Timestral-28M",
                "params": 27_821_184,
            },
            {
                "slug": "123m",
                "label": "123M",
                "hf_id": "mistralai/Timestral-123M",
                "params": 122_606_720,
            },
            {
                "slug": "209m",
                "label": "209M",
                "id": "timestral-209m",
                "hf_id": "mistralai/Timestral-209M",
                "params": 209_312_256,
            },
        ],
    },
    {
        "key": "simons",
        "label": "Simons",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/133409",
        "description": "Simons open time-series foundation models from Abel AI Lab (25M–297M).",
        "benchmarks": ("GIFT-Eval", "TIME", "fev-bench"),
        "tags": ("zero-shot", "open"),
        "variants": [
            {"slug": "25m", "label": "25M", "hf_id": None, "params": 25_000_000},
            {"slug": "60m", "label": "60M", "hf_id": None, "params": 60_000_000},
            {"slug": "178m", "label": "178M", "hf_id": None, "params": 178_000_000},
            {"slug": "297m", "label": "297M", "hf_id": None, "params": 297_000_000},
        ],
    },
    {
        "key": "sundial",
        "label": "Sundial",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2502.00816",
        "description": "Sundial generative time-series foundation model family.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "generative"),
        "variants": [
            {
                "slug": "base-128m",
                "label": "Base (128M)",
                "id": "sundial-base-128m",
                "hf_id": "thuml/sundial-base-128m",
                "params": 128_329_680,
            },
        ],
    },
    {
        "key": "ttm",
        "label": "TTM",
        "year": 2024,
        "paper": "https://paperswithcode.co/paper/2401.03955",
        "description": "IBM Tiny Time Mixers: small pre-trained mixers for zero/few-shot forecasting.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "tiny", "finetunable"),
        "variants": [
            {
                "slug": "r1",
                "label": "R1",
                "hf_id": "ibm-granite/granite-timeseries-ttm-r1",
                "params": 805_280,
            },
            {
                "slug": "r2",
                "label": "R2",
                "hf_id": "ibm-granite/granite-timeseries-ttm-r2",
                "params": 805_280,
            },
            {
                "slug": "r3",
                "label": "R3",
                "id": "ttm-r3",
                "hf_id": "ibm-granite/granite-timeseries-ttm-r3",
                "params": 1_414_514,
            },
            {
                "slug": "r3-ft",
                "label": "R3 Fine-tuned",
                "id": "ttm-r3-ft",
                "hf_id": "ibm-granite/granite-timeseries-ttm-r3",
                "params": 1_414_514,
            },
        ],
    },
    {
        "key": "patchtst-fm",
        "label": "PatchTST-FM",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2602.06909",
        "description": "PatchTST foundation-model checkpoints; a deconstructed generic transformer that is "
        "strong zero-shot.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "transformer"),
        "variants": [
            {
                "slug": "r1",
                "label": "R1",
                "id": "patchtst-fm-r1",
                "hf_id": "ibm-granite/granite-timeseries-patchtst-fm-r1",
                "params": 257_895_552,
            },
            {
                "slug": "r2",
                "label": "R2",
                "id": "patchtst-fm-r2",
                "hf_id": "ibm-granite/granite-timeseries-patchtst-fm-r2",
                "params": 384_600_208,
            },
        ],
    },
    {
        "key": "flowstate",
        "label": "FlowState",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2508.05287",
        "description": "FlowState: sampling-rate-invariant state-space forecaster.",
        "benchmarks": ("GIFT-Eval", "fev-bench"),
        "tags": ("zero-shot", "state-space"),
        "variants": [
            {
                "slug": "r1",
                "label": "R1",
                "hf_id": "ibm-granite/granite-timeseries-flowstate-r1",
                "params": 9_069_312,
            },
            {
                "slug": "r1.1",
                "label": "R1.1",
                "id": "flowstate-r1.1",
                "hf_id": None,
                "params": None,
            },
        ],
    },
    {
        "key": "tabpfn",
        "label": "TabPFN",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2501.02945",
        "description": "Tabular foundation models evaluated for time-series forecasting with simple "
        "features.",
        "benchmarks": ("GIFT-Eval", "fev-bench"),
        "tags": ("zero-shot", "tabular"),
        "variants": [
            {"slug": "ts", "label": "TS", "id": "tabpfn-ts", "hf_id": None, "params": None},
            {"slug": "ts-3", "label": "TS-3", "id": "tabpfn-ts-3", "hf_id": None, "params": None},
            {"slug": "3.5", "label": "3.5", "id": "tabpfn-3.5", "hf_id": None, "params": None},
            {
                "slug": "tabsil-1.5",
                "label": "TabSil 1.5",
                "id": "tabsil-1.5",
                "hf_id": "aiden-jeon/tabsil-1-5",
                "params": None,
            },
        ],
    },
    {
        "key": "kairos",
        "label": "Kairos",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2509.25826",
        "description": "Kairos: adaptive, parameter-efficient time-series foundation model.",
        "benchmarks": ("GIFT-Eval", "TIME"),
        "tags": ("zero-shot", "efficient"),
        "variants": [
            {
                "slug": "50m",
                "label": "50M",
                "id": "kairos-50m",
                "hf_id": None,
                "params": 50_000_000,
            },
        ],
    },
    {
        "key": "reverso",
        "label": "Reverso",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2602.17634",
        "description": "Reverso: efficient reversible foundation models for zero-shot forecasting.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "efficient"),
        "variants": [
            {
                "slug": "small",
                "label": "Small",
                "id": "reverso-small",
                "hf_id": None,
                "params": None,
            },
        ],
    },
    {
        "key": "yinglong",
        "label": "YingLong",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2506.11029",
        "description": "YingLong: delayed chain-of-thought output scaling for forecasting.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "large"),
        "variants": [
            {"slug": "6m", "label": "6M", "hf_id": "qcw2333/YingLong_6m", "params": 7_319_566},
            {"slug": "50m", "label": "50M", "hf_id": "qcw2333/YingLong_50m", "params": 36_264_718},
            {
                "slug": "110m",
                "label": "110M",
                "hf_id": "qcw2333/YingLong_110m",
                "params": 120_466_958,
            },
            {
                "slug": "300m",
                "label": "300M",
                "id": "yinglong-300m",
                "hf_id": "qcw2333/YingLong_300m",
                "params": 310_067_470,
            },
        ],
    },
    {
        "key": "pathfm",
        "label": "PathFM",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2610.22358",
        "description": "PathFM: fast generative forecasting of multivariate trajectories.",
        "benchmarks": ("GIFT-Eval", "TIME", "fev-bench"),
        "tags": ("zero-shot", "generative", "multivariate"),
        "variants": [
            {
                "slug": "75m",
                "label": "75M",
                "hf_id": "autogluon/pathfm-chaotic-75m",
                "params": 73_636_529,
            },
            {
                "slug": "125m",
                "label": "125M",
                "hf_id": "autogluon/pathfm-125m",
                "params": 124_985_665,
            },
            {
                "slug": "300m",
                "label": "300M",
                "id": "pathfm-300m",
                "hf_id": "autogluon/pathfm-300m",
                "params": 294_980_257,
            },
        ],
    },
    {
        "key": "timebraid",
        "label": "TimeBraid",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2609.29792",
        "description": "TimeBraid: unifying time series and language for understanding and forecasting.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "language"),
        "variants": [
            {
                "slug": "2.5b",
                "label": "2.5B",
                "id": "timebraid-2.5b",
                "hf_id": "XinyueWangg/TimeBraid-2.5B",
                "params": 2_497_200_576,
            },
        ],
    },
    {
        "key": "timer-s1",
        "label": "Timer-S1",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2603.04791",
        "description": "Billion-scale serial-scaling time-series foundation model (8.3B parameters).",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "transformer"),
        "variants": [
            {
                "slug": "8.3b",
                "label": "8.3B",
                "id": "timer-s1",
                "hf_id": "thuml/Timer-S1",
                "params": 8_303_654_176,
            },
        ],
    },
    {
        "key": "t0",
        "label": "t0",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2609.24559",
        "description": "t0: in-context time-series foundation model with contextual conditioning.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "in-context"),
        "variants": [
            {"slug": "gamma", "label": "Gamma", "id": "t0-gamma", "hf_id": None, "params": None},
            {"slug": "beta", "label": "Beta", "id": "t0-beta", "hf_id": None, "params": None},
        ],
    },
    {
        "key": "intern-s2",
        "label": "Intern-S2",
        "year": 2026,
        "paper": "https://paperswithcode.co/paper/2608.13505",
        "description": "Intern-S2 scientific agentic foundation model, evaluated on GIFT-Eval.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "agentic"),
        "variants": [
            {
                "slug": "397b",
                "label": "Preview 397B",
                "id": "intern-s2-preview-397b",
                "hf_id": None,
                "params": 397_000_000_000,
            },
        ],
    },
    {
        "key": "tempopfn",
        "label": "TempoPFN",
        "year": 2025,
        "paper": "https://paperswithcode.co/paper/2510.25502",
        "description": "TempoPFN: synthetic pre-training of linear RNNs for zero-shot forecasting.",
        "benchmarks": ("GIFT-Eval",),
        "tags": ("zero-shot", "linear-rnn"),
        "variants": [
            {
                "slug": "base",
                "label": "Base",
                "id": "tempopfn",
                "hf_id": "AutoML-org/TempoPFN",
                "params": None,
            },
        ],
    },
]


FOUNDATION_MODELS = [
    CatalogModel(
        id=str(variant.get("id") or f"{family['key']}-{variant['slug']}"),
        display=f"{family['label']} ({variant['label']})",
        description=family["description"],
        family="foundation",
        backend="hf",
        klass="hf",
        params={"hf_id": variant.get("hf_id")},
        paper=family["paper"],
        year=family["year"],
        hf_id=variant.get("hf_id"),
        benchmarks=tuple(family["benchmarks"]),
        requires="hf",
        tags=tuple(family["tags"]),
        family_id=family["key"],
        params_count=variant.get("params"),
        variant=variant["slug"],
    )
    for family in _FOUNDATION_FAMILIES
    for variant in family["variants"]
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
    "chronos-3": "chronos-3-large",
    "chronos2": "chronos-2",
    "chronos-bolt": "chronos-bolt-base",
    "chronos-t5": "chronos-t5-large",
    "timesfm": "timesfm-2.5",
    "timesfm-2.0": "timesfm-2.0-500m",
    "timesfm-3": "timesfm-3.0",
    "moirai-1.0": "moirai-1.0-base",
    "moirai-1.1": "moirai-1.1-base",
    "toto": "toto-open-base-1.0",
    "toto2": "toto-2.0-2.5b",
    "toto-2.0": "toto-2.0-2.5b",
    "moirai": "moirai-2.0-r-small",
    "ttm": "ttm-r3",
    "simons": "simons-297m",
    "sundial": "sundial-base-128m",
    "patchtst-fm": "patchtst-fm-r1",
    "flowstate": "flowstate-r1.1",
    "tabpfn": "tabpfn-ts",
    "yinglong": "yinglong-300m",
    "pathfm": "pathfm-300m",
    "t0": "t0-gamma",
    "timer": "timer-s1",
    "n-beats": "nbeats",
    "n-hits": "nhits",
    "temporal-fusion-transformer": "tft",
}


def _normalize(name: str) -> str:
    return _slug(name.replace(" ", "-"))


@lru_cache(maxsize=512)
def _resolve_cached(name: str) -> CatalogModel | None:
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


def resolve(name: str) -> CatalogModel | None:
    """Resolve a user supplied model name to a catalog entry (or ``None``)."""
    if not isinstance(name, str) or not name:
        return None
    return _resolve_cached(name)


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
