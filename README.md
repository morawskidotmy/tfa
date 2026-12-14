# tfa — Time Forecast Anything

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0a9e01.svg)](#development)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)

An **Ollama-style runtime for time-series forecasting**: a local model store, an `ollama`-like CLI, a terminal UI, an NDJSON HTTP API, automatic data parsing, and a live forecasting loop that grades its own predictions and retrains in the background.

```text
$ tfa run auto --data examples/airline.csv --horizon 12
╭──────────────────────────────────────────────────────────────────────────────╮
│ auto:latest  target=passengers  engine=auto  MS  144 points · 1949-01-01 →   │
│ 1960-12-01                                                                   │
│  #   timestamp             forecast      80% interval      95% interval      │
│ ───────────────────────────────────────────────────────────────────────      │
│  1   1961-01-01T00:00:00     452.58   436.69 … 468.46   428.27 … 476.88      │
│  2   1961-02-01T00:00:00     429.17   406.70 … 451.64   394.80 … 463.54      │
│  3   1961-03-01T00:00:00     468.50   440.97 … 496.02   426.41 … 510.59      │
│  4   1961-04-01T00:00:00     503.66   471.88 … 535.43   455.05 … 552.26      │
│  ...                                                                         │
│ range 271.00 … 622.00                                                        │
│ MASE 0.6373 · MAE 20.41 · RMSE 23.80 · sMAPE 4.617% · WAPE 4.057%            │
╰──────────────────────────────────────────────────────────────────────────────╯
```

> [!NOTE]
> Everything runs locally. The native forecasting engines need only `numpy`, `pandas` and `scipy`; the CLI and TUI add `rich` and `textual`. Foundation models and deep-learning libraries are optional extras.

## Highlights

- **Model store with tags** — `theta:latest`, `holt_winters:v2`; manifests and weights are plain files under `~/.tfa`.
- **76-model catalog** — 17 native engines, 31 foundation models, and adapters for `neuralforecast`, `statsforecast` and `darts`.
- **Automatic data parsing** — CSV, TSV, JSON, JSONL, Parquet, Excel, URLs and inline text; detects timestamps, targets, frequency and gaps.
- **Live feedback loop** — score earlier forecasts against new actuals, emit the next forecast immediately, then refit or fine-tune in a background thread and hot-swap the engine.
- **One API for everything** — the CLI, TUI, HTTP daemon and Python client share the same runtime.
- **No schema code** — point at a file and forecast.

## Install

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url> tfa
cd tfa
uv sync
```

This installs the `tfa` executable into the project environment:

```bash
uv run tfa --help
uv run tfa version
```

The examples below use `uv run tfa`; with the environment activated, plain `tfa` works too.

Optional backends and formats:

```bash
uv sync --extra hf        # torch + transformers for foundation models
uv sync --extra neural    # neuralforecast (PatchTST, N-HiTS, TFT, …)
uv sync --extra stats     # statsforecast (AutoARIMA, MSTS, TBATS, …)
uv sync --extra darts     # darts (BATS, Kalman, …)
uv sync --extra parquet   # pyarrow
uv sync --extra excel     # openpyxl
uv sync --extra dev       # pytest + ruff
```

`pip install -e .` works too; the extras are the same (`pip install -e '.[hf]'`).

## Quickstart

```bash
# Browse what is available; --native shows only zero-dependency engines.
uv run tfa catalog
uv run tfa catalog --native
uv run tfa catalog --search chronos

# Inspect a file without writing any schema code.
uv run tfa data examples/airline.csv

# Forecast with a native engine. `run` auto-pulls a catalog model.
uv run tfa run theta --data examples/airline.csv --horizon 12

# Automatic model selection on the same series.
uv run tfa run auto --data examples/airline.csv --horizon 12

# Train, persist, then forecast from the saved model without repeating --data.
uv run tfa train holt_winters --data examples/airline.csv --target passengers \
  --horizon 12 --holdout 0.2
uv run tfa run holt_winters:latest --horizon 24

# Copy, list and remove local models.
uv run tfa cp holt_winters holt_winters:v2
uv run tfa list
uv run tfa rm holt_winters:v2 -y
```

> [!TIP]
> `tfa run` behaves like `ollama run`: if the model is not in the local store, it creates it from the catalog entry and fits it on the data you pass.

`tfa train` saves by default; pass `--no-save` for a throwaway fit. `tfa run` only persists fitted weights when you pass `--save` (and only for a single target).

## Data parsing

`tfa` accepts a path, URL, inline text, list, dict or pandas object and normalises it into a time series.

| Input | Example |
| --- | --- |
| CSV / TSV / TXT | `sales.csv`, `sales.tsv`, `sales.txt` |
| JSON records, columns or arrays | `[{"ds": "2026-01-01", "y": 3}]` |
| JSON payload | `{"values": [1, 2, 3], "timestamps": [...]}` |
| JSONL / NDJSON | one object per line |
| Parquet / Excel | `tfa[parquet]` / `tfa[excel]` extras |
| URL | `https://example.com/sales.csv` |
| Inline CSV | a quoted multiline string passed to `--data` |
| Python objects | list of values, dict, `pandas.Series`, `pandas.DataFrame` |

```bash
# Inline series: no file needed.
tfa run theta --data 'ds,y
2026-01-01,5
2026-01-02,7
2026-01-03,6
2026-01-04,9' --horizon 2

# Several targets are forecast independently through the same recipe.
tfa run theta -d sales.csv -t revenue,orders -n 24
```

What is detected automatically:

- timestamp columns by name (`date`, `timestamp`, `ds`, `time`, `period`, …) and by parseable content;
- the value column from common names (`value`, `y`, `sales`, `demand`, `close`, `traffic`, …), or an explicit `--target col1,col2` / `--target all`;
- epoch seconds and milliseconds;
- a canonical frequency from the observed spacing (`5min`, `h`, `D`, `W`, `MS`, `QS`, `YS`, …);
- duplicate timestamps (last wins), unsorted rows, and gaps (`--fill interpolate|ffill|drop|zero|none`);
- a file without timestamps as an integer-indexed series.

`tfa data` reports the inferred schema, the first rows and any warnings. `--freq` normalises the sampling frequency; resampling to that frequency is available in the Python API via `load_data(..., resample=True)`.

## Market data (Kalshi / Polymarket)

Point `tfa` at a public Kalshi or Polymarket URL and it resolves the market through the official APIs and converts it into the same timestamped numeric series used everywhere else — models, forecasts and the live feedback loop need no changes. Only public, read-only market data is fetched; `tfa` never sends orders.

Supported URL forms:

| Venue | URLs |
| --- | --- |
| Kalshi | `https://kalshi.com/markets/<series>`, `https://kalshi.com/markets/<series>/<slug>`, `https://kalshi.com/markets/<series>/<slug>/<market-ticker>`, `https://kalshi.com/events/<event-ticker>` |
| Kalshi API | `https://api.elections.kalshi.com/trade-api/v2/markets/<ticker>`, `.../events/<event-ticker>`, `.../series/<series-ticker>` |
| Polymarket | `https://polymarket.com/event/<event-slug>`, `https://polymarket.com/event/<event-slug>/<market-slug>`, `https://polymarket.com/market/<market-slug>` |
| Polymarket API | `https://gamma-api.polymarket.com/markets?slug=<slug>`, `https://gamma-api.polymarket.com/events?slug=<slug>`, `https://clob.polymarket.com/prices-history?market=<token-id>` |

What you get:

- **Kalshi** — YES price candlesticks as `price` in `[0, 1]`, plus `volume`, `open_interest`, `yes_bid` and `yes_ask` when the API provides them. Event and series URLs pick the most liquid open market; pass a market ticker in the URL to be explicit. If candlesticks are empty, recent trade history is used as a fallback.
- **Polymarket** — YES token price history from the CLOB as `price` in `[0, 1]`. Public CLOB history has no per-point volume, so Gamma's aggregate `volume`/`liquidity` are reported in the metadata instead.
- A pandas `DatetimeIndex` (UTC) with numeric columns; `price` is the default target. `--target volume` (Kalshi) or `--target open_interest` selects another column.

```bash
# Inspect the resolved series, schema and first rows.
uv run tfa data 'https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc'

# Forecast a market probability directly.
uv run tfa run theta --data 'https://polymarket.com/event/<event-slug>' --horizon 12

# Live polling works like any other source; a full history is fetched each cycle.
uv run tfa live theta --source 'https://kalshi.com/events/<event-ticker>' \
  --interval 60 --duration 600

# Market-specific options (defaults: price, 1000 points, auto interval).
uv run tfa data 'https://kalshi.com/events/<event-ticker>' \
  --market-series volume --market-limit 500 --market-interval 1d
```

From Python the same options are keyword arguments:

```python
from tfa.data import load_data

series = load_data(
    "https://kalshi.com/markets/<series>/<slug>",
    market_series="price",
    market_limit=500,
    market_start="2026-01-01",
)
print(series.frame.tail())
```

Auth and rate limits:

- Public reads normally need no credentials. Kalshi accepts optional RSA credentials via `KALSHI_API_KEY` and `KALSHI_API_SECRET` (PEM file path or PEM text) if a deployment requires signed requests; the optional `cryptography` package is then needed. `POLYMARKET_API_KEY` is only forwarded to the CLOB as `POLY_API_KEY` for gateways that expect it.
- Kalshi documents roughly 10 requests/second per key/IP; Polymarket Gamma/CLOB limits are per endpoint and change over time. Keep `tfa live --interval` at 30 seconds or more, and use `--market-limit` to bound history requests.
- Timeouts default to 15 seconds with two retries on 429/5xx and network errors. Exhausted network errors say so explicitly.

> Market data is provided for research and forecasting only, not financial advice. It is read-only public data and may be delayed, incomplete or revised by the venue.

## Models

### Native engines

These run immediately with no optional dependencies:

| Name | Family | Notes |
| --- | --- | --- |
| `naive`, `mean`, `drift`, `seasonal_naive` | baselines | random walk, historical mean, drift, repeated season |
| `ses`, `holt`, `holt_winters` | exponential smoothing | optimised parameters; additive or multiplicative seasonality |
| `theta` | theta | SES blended with a theta line, optional seasonal decomposition |
| `croston` | intermittent demand | optimised Croston / SBA |
| `arima`, `sarima` | ARIMA | Hannan–Rissanen CSS estimation and automatic order search |
| `prophet` | regression | linear trend, Fourier seasonality, optional changepoints |
| `ar`, `ridge` | regression | autoregressive OLS / ridge |
| `mlp` | neural | numpy MLP trained with Adam, recursive multi-step, fine-tunable |
| `ensemble` | ensemble | inverse-MASE weighted blend of candidate engines |
| `auto` | ensemble | best candidate by holdout MASE |

Every engine returns a point forecast plus 80% and 95% intervals, and is evaluated with MASE, MAE, RMSE, sMAPE and WAPE. `auto` scores `seasonal_naive`, `theta`, `holt_winters`, `arima`, `prophet` and `ridge` on a holdout; override the pool with `--param candidates=theta,holt_winters`.

### Catalog backends

`tfa catalog` lists all 76 entries and labels each with the backend it needs:

| Backend | Entries | Requirement |
| --- | ---: | --- |
| `builtin` | 17 | nothing beyond the core dependencies |
| `hf` | 31 | `tfa[hf]`; checkpoints download on first run |
| `neuralforecast` | 15 | `tfa[neural]` |
| `statsforecast` | 10 | `tfa[stats]` |
| `darts` | 3 | `tfa[darts]` |

The foundation section follows the [Papers with Code *Time-series forecasting* task](https://paperswithcode.co/tasks/time-series-forecasting), including GIFT-Eval, BOOM, BOOMLET, TIME, fev-bench and QuitoBench entries:

`chronos-3-large`, `timestral-209m`, `t0-gamma`, `simons-297m`, `simons-178m`, `simons-60m`, `simons-25m`, `toto-2.0-2.5b`, `tirex-2`, `pathfm-300m`, `patchtst-fm-r1`, `timer-s1`, `chronos-2`, `flowstate-r1.1`, `tirex`, `timesfm-2.5`, `ttm-r3`, `moirai-2.0-r-small`, `toto-open-base-1.0`, `tempopfn`, `tabpfn-ts`, `timebraid-2.5b`, `kairos-50m`, `yinglong-300m`, `sundial-base-128m`, `reverso-small`, `intern-s2-preview-397b`, `tabpfn-3.5`, `tabsil-1.5`, `chronos-t5-large`, `timesfm-1.0`.

Eight entries ship with a public checkpoint (`amazon/chronos-2`, `NX-AI/TiRex`, `google/timesfm-2.5-200m-pytorch`, `Salesforce/moirai-2.0-R-small`, `Datadog/Toto-Open-Base-1.0`, `thuml/sundial-base-128m`, `amazon/chronos-t5-large`, `google/timesfm-1.0-200m-pytorch`). The rest are selectable and can be pointed at any compatible repository:

```dockerfile
FROM chronos-3-large
PARAM hf_id your-org/your-checkpoint
```

```bash
uv run tfa pull chronos-2
uv run tfa run chronos-2 --data sales.csv --horizon 24   # zero-shot
```

Deep-model entries exposed through `neuralforecast`: `patchtst`, `itransformer`, `timesnet`, `dlinear`, `autoformer`, `fedformer`, `informer`, `nbeats`, `nhits`, `tft`, `deepar`, `lstm`, `gru`, `tcn`, `tsmixer`. Through `statsforecast`: `autoarima`, `autoets`, `autotheta`, `mstl`, `tbats`, `adida`, `imapa`, `tsb`, `windowaverage`, `seasonalwindowaverage`. Through `darts`: `bats`, `exponential_smoothing`, `kalman_forecaster`.

> [!WARNING]
> Catalog entries without a public checkpoint are registration-only until you provide `PARAM hf_id`. `tfa pull` prints a warning instead of pretending a download happened.

## Modelfile

Recipes are declarative, like Ollama's:

```dockerfile
# sales-24h.Modelfile
FROM holt_winters

PARAM seasonality 24
PARAM seasonal mul

TARGET sales
HORIZON 24
FREQ h
FILL interpolate
TRAIN sales.csv
```

```bash
tfa create sales-24h -f sales-24h.Modelfile
tfa run sales-24h --horizon 12
```

| Directive | Purpose |
| --- | --- |
| `FROM` | Base catalog model or engine name (required) |
| `PARAM name value` / `PARAM name=value` | Override any engine parameter; also the escape hatch for adapter options such as `hf_id`, `input_size`, `klass` |
| `TARGET` | Value column |
| `HORIZON` | Default forecast horizon |
| `FREQ` | Sampling frequency |
| `FILL` | `interpolate`, `ffill`, `drop`, `zero` or `none` |
| `TRAIN` / `DATA` | Training file or URL, resolved relative to the Modelfile |

Comments start with `#`. `tfa create --no-train` registers the recipe without fitting; `-d/--data`, `-t/--target`, `-n/--horizon` and `--param` override the file at creation time. Model names are normalised to `name:latest` unless you pass a tag.

## Live forecasting

The live loop watches a growing file or URL. On every change it:

1. **scores** the predictions it made earlier against the newly arrived actuals;
2. **absorbs** the new observations and emits the next forecast immediately;
3. **refits or fine-tunes in a background thread** on the full updated series and hot-swaps the new engine in for the next cycle.

```bash
tfa live theta --source live.csv --interval 5 --horizon 12
```

```text
» initial forecast  sales +4  gen 0
#   timestamp             forecast     80% interval     95% interval
1   2026-12-14T23:00:00     105.10   97.78 … 112.42   93.91 … 116.29
...
✓ scored 2 prediction(s) on 2 new row(s)
   live: MASE 1.107 · MAE 3.36 · RMSE 3.625 · 80% coverage 100.00% · 95% coverage 100.00%
   2026-12-14T23:00:00  actual 109.82  predicted 105.10  error -4.72
» update #1 (+2 rows)  sales +4  gen 0
   next: 2026-12-15T01:00:00 → 109.82 [102.50…117.14] …
⚙ training in background: 51 rows, generation 0…
✔ trained in 0.51s  generation 1  loss 28.58
   live: MASE 1.107 · MAE 3.36 · RMSE 3.625 · 80% coverage 100.00% · 95% coverage 100.00%
```

- `naive`, `mean`, `drift`, `seasonal_naive`, `ses`, `holt`, `holt_winters`, `croston`, `ar`, `ridge`, `mlp`, `ensemble` and `auto` implement **online absorption**, so the first forecast after an update already reflects the new point.
- Other engines keep serving the previous fit until the background trainer finishes; the swap is atomic and bumps the generation counter.
- Predictions emitted during training are scored when their timestamps arrive, so the reported live metrics remain honest.
- `--retrain-interval 30` debounces training on fast sources; `--no-retrain` disables training; `--no-save` leaves the store untouched; `--no-fit-initial` reuses stored weights; `--duration` and `--max-updates` bound a run.
- `--emit always` also emits forecast events when the file has not changed.

Run the included feed in one terminal and the loop in another:

```bash
uv run python examples/live_feed.py examples/live.csv &
uv run tfa live auto --source examples/live.csv --interval 2
```

> [!IMPORTANT]
> The CLI and TUI watch the source on the machine where they run. Point the daemon at a URL if the data lives elsewhere.

## CLI reference

```text
tfa run MODEL        forecast (auto-pull; --no-fit, --no-eval, --save)
tfa train MODEL      fit or fine-tune and persist (--holdout, --epochs, --lr, --finetune, --no-save)
tfa live MODEL       live loop (--interval, --retrain-interval, --no-retrain, --duration, --max-updates)
tfa create NAME -f   build a model from a Modelfile (--no-train, --force)
tfa pull MODEL       register a catalog model (--force)
tfa list / ls        local models and holdout MASE
tfa ps               running forecast/train/live sessions
tfa show MODEL       manifest, params, metrics, engine details, Modelfile
tfa rm MODEL -y      remove a model
tfa cp SRC DST       copy a model
tfa catalog          browse all 76 models (--search, --family, --backend, --native)
tfa data SOURCE      inspect auto-parsed data (-t, --freq, --time-column, --fill, --market-*)
tfa serve            HTTP daemon (--host 127.0.0.1 --port 11435)
tfa tui              terminal UI (-d, -m)
tfa version
```

Global options: `-H/--host` to send commands to a running daemon instead of running in-process (`TFA_HOST` does the same via the environment). `TFA_HOME` relocates the store. Most data-producing commands accept `--json`; data flags are `-d/--data`, `-t/--target`, `-n/--horizon`, `--freq`, `--time-column`, `--fill` and repeatable `--param KEY=VALUE`. Kalshi/Polymarket URLs also accept `--market-series`, `--market-limit`, `--market-start`, `--market-end`, `--market-interval` and `--market-outcome`.

## HTTP API

```bash
tfa serve --host 127.0.0.1 --port 11435
```

| Method | Endpoint | Response |
| --- | --- | --- |
| GET | `/` | health and version |
| GET | `/api/version`, `/api/tags`, `/api/ps`, `/api/catalog` | discovery |
| POST | `/api/show`, `/api/delete`, `/api/copy` | model management |
| DELETE | `/api/delete` | model management |
| POST | `/api/pull`, `/api/create` | NDJSON progress stream |
| POST | `/api/forecast`, `/api/train`, `/api/inspect` | JSON |
| POST | `/api/live` | NDJSON stream of feedback, forecast and training events |

```bash
curl -s localhost:11435/api/forecast -d '{
  "model": "auto",
  "source": "examples/airline.csv",
  "target": "passengers",
  "horizon": 12
}' | jq '.values, .metrics'
```

Requests accept `model` (or `name`) plus data as `source`, `data`, `csv` or `values`; if the model was trained with a source, it can be omitted. Useful flags include `fit`, `evaluate`, `save`, `history`, `fill`, `freq` and `time_column`. `/api/live` accepts `interval`, `retrain`, `retrain_interval`, `epochs`, `lr`, `emit`, `max_updates` and `duration`, and emits `ready`, `feedback`, `forecast`, `training`, `trained`, `error` and `stopped` events.

The Python client wraps the same API:

```python
from tfa.client import Client

client = Client("127.0.0.1:11435")
print(client.forecast("auto", "sales.csv", horizon=12)["values"])
for event in client.live("theta", "live.csv", horizon=6, retrain=True):
    print(event["event"])
```

`Client` also exposes `version`, `health`, `tags`, `ps`, `catalog`, `show`, `pull`, `create`, `delete`, `copy`, `train` and `inspect`.

## TUI

```bash
tfa tui
tfa tui --data examples/airline.csv --model auto
```

- **Models** sidebar: select a local model, pull a catalog entry, refresh.
- **Forecast** tab: data source, model, target and horizon; one-key run; interval table and sparkline.
- **Live** tab: start and stop the feedback loop with a streaming log of feedback, forecasts and background training.
- **Catalog** tab: search all entries by name, family or backend and pull one.
- **Log** tab: errors and diagnostics.

Bindings: `r` run, `t` train, `l` toggle live, `ctrl+r` refresh, `q` quit. The TUI reads the local store and calls the runtime in-process.

## Store layout

```text
~/.tfa/
└── models/
    └── theta/
        └── latest/
            ├── manifest.json     # params, metrics, data summary, timestamps
            ├── weights.npz       # engine state, when serialisable
            └── Modelfile         # when created from a recipe
```

Manifests and weights are written atomically (`tmp` + `os.replace`) and guarded by an in-process lock. `manifest.json` is the source of truth; `weights.npz` is loaded lazily. Tags are plain directories, so `theta:latest` and `theta:v2` coexist.

## Architecture

```text
CLI / TUI ─────────────┐
                       ├── Runtime ── data.py (auto parsing)
HTTP daemon / client ──┘      │
                              ├── catalog.py (builtins + PWC + adapters)
                              ├── store.py (manifests, weights, tags)
                              ├── models/*.py
                              │     builtin numpy engines
                              │     adapters: hf / neuralforecast / statsforecast / darts
                              └── live.py
                                    FeedbackTracker  (score earlier forecasts)
                                    absorb()         (instant online update)
                                    trainer thread   (refit / fine-tune + hot swap)
```

- `tfa/models/` — engines with a common `fit / predict / absorb / finetune / to_state` protocol.
- `tfa/runtime.py` — resolution, auto-pull, one-shot forecast, train/eval, sessions.
- `tfa/live.py` — polling, file signatures, feedback scoring, background trainer.
- `tfa/server.py` — threaded standard-library HTTP server with NDJSON streaming.
- `tfa/render.py`, `tfa/tui.py` — Rich/Textual presentation.
- `tfa/client.py` — HTTP client used by the CLI when `--host`/`TFA_HOST` is set.

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Ruff is configured for Python 3.10 with `E`, `F`, `I`, `UP`, `B` and `SIM`; pytest uses `testpaths = ["tests"]` and asyncio auto mode.

## Notes and limits

- Native engines, and the current adapter protocol, are univariate; multi-target runs fit one engine per column.
- Holdout metrics can be empty on very short series; point forecasts still work.
- ARIMA uses conditional-sum-of-squares (Hannan–Rissanen style) estimation with a small automatic order search, not exact MLE.
- Foundation entries without a public checkpoint stay catalog-only until you set `PARAM hf_id …`.
- Live sources are watched on the host running the CLI or daemon; pass a URL for remote data.
- Defaults: store `~/.tfa`, daemon `127.0.0.1:11435`, horizon 12, poll interval 2s.

---

Licensed under AGPL-3.0 — see [LICENSE](LICENSE).
