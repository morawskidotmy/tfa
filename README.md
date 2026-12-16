# tfa — Time Forecast Anything

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0a9e01.svg)](#development)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)

An **Ollama-style runtime for time-series forecasting**: a local model store, an `ollama`-like CLI, a terminal UI, an NDJSON HTTP API, automatic data parsing, and a live forecasting loop that grades its own predictions and retrains in the background.

```text
$ tfa run auto --data examples/retail_daily.csv --horizon 14 --chart spark
╭──────────────────────────────────────────────────────────────────────────────╮
│ auto:latest  target=revenue  engine=auto  D  730 points · 2024-01-01 →       │
│ 2025-12-30                                                                   │
│  #   timestamp             forecast        80% interval        95% interval  │
│ ───────────────────────────────────────────────────────────────────────────  │
│  1   2025-12-31T00:00:00    2,736.4   2,447.5 … 3,025.2   2,294.6 … 3,178.1  │
│  2   2026-01-01T00:00:00    2,894.2   2,485.6 … 3,302.7   2,269.4 … 3,518.9  │
│  3   2026-01-02T00:00:00    3,140.0   2,639.6 … 3,640.3   2,374.8 … 3,905.2  │
│  4   2026-01-03T00:00:00    3,552.8   2,975.0 … 4,130.5   2,669.2 … 4,436.3  │
│  ...                                                                         │
│ history ▂▃▂▄▃▂▁▁▂▂▃▃▁▁▂▂▄▄▃▁▁▂▂▂▃▃▁▂▂▂▂▃▃▂▁▃▆▄█▆▅▂▄▄▄▆▆▄▃▄▅▅▆▆▄▃  forecast   │
│ ▂▃▅█▆▂▁▂▃▅█▆▂▁                                                               │
│ range 1,674.9 … 4,346.1                                                      │
│ MASE 0.7881 · MAE 155.00 · RMSE 172.26 · sMAPE 5.35% · WAPE 5.254%           │
╰──────────────────────────────────────────────────────────────────────────────╯
```

> [!NOTE]
> Everything runs locally. The native forecasting engines need only `numpy`, `pandas` and `scipy`; the CLI and TUI add `rich`, `textual`, [`termgraph`](https://github.com/mkaz/termgraph) and [`plotille`](https://github.com/tammoippen/plotille). Foundation models and deep-learning libraries are optional extras.

## Highlights

- **Model store with tags** — `theta:latest`, `holt_winters:v2`; manifests and weights are plain files under `~/.tfa`.
- **122-model catalog** — 17 native engines, 77 foundation-model checkpoints across 24 families, and adapters for `neuralforecast`, `statsforecast` and `darts`.
- **Automatic data parsing** — CSV, TSV, JSON, JSONL, Parquet, Excel, URLs and inline text; detects timestamps, targets, frequency and gaps.
- **Live feedback loop** — score earlier forecasts against new actuals, emit the next forecast immediately, then refit or fine-tune in a background thread and hot-swap the engine.
- **One API for everything** — the CLI, TUI, HTTP daemon and Python client share the same runtime.
- **Terminal-native charts** — braille line charts with a readable time axis (default), Unicode sparklines and [`termgraph`](https://github.com/mkaz/termgraph) bars (`--chart bars|both|spark|none`) in the CLI, and adaptive charts in the TUI.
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
uv sync --extra hf        # torch + transformers + chronos-forecasting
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
uv run tfa data examples/retail_daily.csv

# Forecast with a native engine. `run` auto-pulls a catalog model.
uv run tfa run theta --data examples/retail_daily.csv --horizon 14

# Automatic model selection on the same series.
uv run tfa run auto --data examples/retail_daily.csv --horizon 14

# Train, persist, then forecast from the saved model without repeating --data.
uv run tfa train holt_winters --data examples/retail_daily.csv --target revenue \
  --horizon 14 --holdout 0.2
uv run tfa run holt_winters:latest --horizon 24

# Copy, list and remove local models.
uv run tfa cp holt_winters holt_winters:v2
uv run tfa list
uv run tfa rm holt_winters:v2 -y
```

> [!TIP]
> `tfa run` behaves like `ollama run`: if the model is not in the local store, it creates it from the catalog entry and fits it on the data you pass.

`tfa train` saves by default; pass `--no-save` for a throwaway fit. `tfa run` only persists fitted weights when you pass `--save` (and only for a single target).

## Bundled datasets

The `examples/` directory contains a few deterministic, realistic series to exercise different model classes. They are synthetic but shaped like real workloads:

| File | Shape | Good for |
| --- | --- | --- |
| `retail_daily.csv` | 730 days, revenue/orders/marketing/promo, weekly + annual + promo effects | `auto`, `holt_winters`, regression, multi-target runs |
| `web_traffic_hourly.csv` | 1,080 hours, sessions/signups/latency, daily + weekly cycles, incident spikes | hourly seasonality, anomaly-aware evaluation |
| `intermittent_demand.csv` | 240 days with ~80% zeros and lumpy spikes | `croston`, intermittent-demand metrics |
| `airline.csv` | classic 144-month AirPassengers series | comparing against textbook baselines |
| `live_feed.py` | appends one synthetic observation at a time | the live feedback loop |

```bash
uv run tfa data examples/retail_daily.csv
uv run tfa run auto -d examples/retail_daily.csv -t revenue -n 14
uv run tfa run croston -d examples/intermittent_demand.csv -t demand -n 14
uv run tfa live auto --source examples/live.csv --interval 2
```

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
| Kalshi | `https://kalshi.com/perps/<perps-ticker>`, `https://kalshi.com/markets/<series>`, `https://kalshi.com/markets/<series>/<slug>`, `https://kalshi.com/markets/<series>/<slug>/<market-ticker>`, `https://kalshi.com/events/<event-ticker>` |
| Kalshi API | `https://api.elections.kalshi.com/trade-api/v2/markets/<ticker>`, `.../events/<event-ticker>`, `.../series/<series-ticker>`, `https://external-api.kalshi.com/trade-api/v2/margin/markets/<perps-ticker>`, `.../margin/trades?ticker=<perps-ticker>` |
| Polymarket | `https://polymarket.com/event/<event-slug>`, `https://polymarket.com/event/<event-slug>/<market-slug>`, `https://polymarket.com/market/<market-slug>` |
| Polymarket API | `https://gamma-api.polymarket.com/markets?slug=<slug>`, `https://gamma-api.polymarket.com/events?slug=<slug>`, `https://data-api.polymarket.com/v2/prices-history?tokenId=<token-id>` |

What you get:

- **Kalshi** — YES price candlesticks as `price` in `[0, 1]`, plus `volume`, `open_interest`, `yes_bid` and `yes_ask` when the API provides them. A single market URL forecasts that contract. An event URL (including nested pages like `/markets/<series>/<slug>/<event-ticker>`) returns the highest-implied-probability active contracts as separate candidate price series (three by default, `--market-candidates N` to change), so `tfa run` draws one timeline per candidate. Live mode defaults to the current leader; `--target` selects a different candidate. Series URLs still select the most-liquid open contract. If candlesticks are empty, recent trades are used as a fallback; contracts with neither are skipped with a `note:` instead of failing the whole event.
- **Kalshi perps** — `/perps/<ticker>` pages (and `/margin/markets/...` API URLs) resolve through the read-only margin/perps API. Perps have no expiry, so event/series tickers are omitted. `price` is **USD per contract**, not a probability, plus `volume`, `open_interest`, `bid` and `ask`; metadata labels `market_type: perpetual`, the underlying ticker, contract size and the current mark price. `/markets/<ticker>` and `/events/<ticker>` links for a perps ticker fall back to the same API.
- **Polymarket** — YES token price history from the data-api as `price` in `[0, 1]`. Public price history has no per-point volume, so Gamma's aggregate `volume`/`liquidity` are reported in the metadata instead.
- A pandas `DatetimeIndex` (UTC) with numeric columns; `price` is the default target. `--target volume` (Kalshi) or `--target open_interest` selects another column.

The data-api accepts absolute ranges of at most 15 days and expects epoch seconds, so `tfa` sends `start`/`end` for short windows and switches to `interval=max` (full history) for longer ones. Polymarket's old `clob.polymarket.com/prices-history` endpoint is retired (HTTP 410); old URLs are accepted as input but rewritten to the data-api.

```bash
# Inspect the resolved series, schema and first rows.
uv run tfa data 'https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc'

# Perps pages work the same way; price is USD per contract.
uv run tfa data 'https://kalshi.com/perps/kxgoldperp'

# A Kalshi event URL shows the most-traded active candidate markets as
# separate price histories, with one timeline graph per candidate.
uv run tfa run auto \
  --data 'https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28' \
  --horizon 12

# Ask for five candidates instead of the default three.
uv run tfa run auto --data 'https://kalshi.com/events/<event-ticker>' \
  --market-candidates 5 --horizon 12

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

# Event URLs keep the three most likely contracts by default.
event = load_data("https://kalshi.com/events/<event-ticker>")
print(event.targets)

# Ask for every active contract, or for a specific count.
every = load_data("https://kalshi.com/events/<event-ticker>", market_candidates="all")
five = load_data("https://kalshi.com/events/<event-ticker>", market_candidates=5)
```

Auth and rate limits:

- Public reads need no credentials. Kalshi accepts optional RSA credentials via `KALSHI_API_KEY` and `KALSHI_API_SECRET` (PEM file path or PEM text) if a deployment requires signed requests; the optional `cryptography` package is then needed.
- Kalshi documents roughly 10 requests/second per key/IP; Polymarket Gamma/Data limits are per endpoint and change over time. Keep `tfa live --interval` at 30 seconds or more, and use `--market-limit` to bound history requests.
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
| `auto` | ensemble | best candidate by rolling-origin MASE |

Every engine returns a point forecast plus 80% and 95% intervals, and is evaluated with MASE, MAE, RMSE, sMAPE and WAPE. `auto` scores `seasonal_naive`, `theta`, `holt_winters`, `arima`, `prophet` and `ridge` with three rolling-origin backtests (override the pool with `--param candidates=theta,holt_winters`, or the window count with `--param windows=1`); `ensemble` blends the same candidates with inverse-MASE weights. Seasonality is inferred from the ACF (24 for hourly, 7 for daily, 12 for monthly) unless you pin `PARAM seasonality`, and non-negative series never receive negative point or lower-bound forecasts.

### Catalog backends

`tfa catalog` lists all 122 entries and labels each with the backend it needs:

| Backend | Entries | Requirement |
| --- | ---: | --- |
| `builtin` | 17 | nothing beyond the core dependencies |
| `hf` | 77 | `tfa[hf]`; checkpoints download on first run |
| `neuralforecast` | 15 | `tfa[neural]` |
| `statsforecast` | 10 | `tfa[stats]` |
| `darts` | 3 | `tfa[darts]` |

The foundation section follows the [Papers with Code *Time-series forecasting* task](https://paperswithcode.co/tasks/time-series-forecasting), including GIFT-Eval, BOOM, BOOMLET, TIME, fev-bench and QuitoBench entries. Families are expanded into their real size/variant checkpoints, so `tfa catalog --search chronos-3` shows Tiny, Mini, Small, Base and Large, and `--search toto` shows 4M, 22M, 313M, 1B, 2.5B and 2.5B-FT.

| Family | Variants |
| --- | --- |
| Chronos-3 | Tiny 24.7M, Mini 46.4M, Small 155.6M, Base 473.4M, Large 1.5B |
| Chronos-2 | 119M |
| Chronos-T5 | Tiny, Mini, Small, Base, Large |
| Chronos-Bolt | Tiny, Mini, Small, Base |
| TimesFM | 1.0 200M, 2.0 500M, 2.5 200M, 3.0 |
| Moirai | 1.0 Small/Base/Large, 1.1 Small/Base/Large, 2.0 R-Small, MoE Small/Base |
| Toto | 2.0 4M/22M/313M/1B/2.5B/2.5B-FT, Open Base 1.0 |
| Timestral | 5M, 28M, 123M, 209M |
| Simons | 25M, 60M, 178M, 297M |
| TiRex | 1.0, 1.1 GIFT-Eval, 2.0, 2.0 fev-bench, 2.0 GIFT-Eval zero-shot/pretrain |
| TTM | R1, R2, R3, R3 fine-tuned |
| PatchTST-FM | R1, R2 |
| FlowState | R1, R1.1 |
| YingLong | 6M, 50M, 110M, 300M |
| PathFM | 75M, 125M, 300M |
| TabPFN | TS, TS-3, 3.5, TabSil 1.5 |
| Others | Sundial Base 128M, Timer-S1 8.3B, Kairos 50M, Reverso-Small, TimeBraid-2.5B, t0 gamma/beta, TempoPFN, Intern-S2-Preview 397B |

64 of the 77 foundation entries ship with a public checkpoint (for example `amazon/chronos-3-*`, `amazon/chronos-t5-*`, `Salesforce/moirai-*`, `Datadog/Toto-*`, `mistralai/Timestral-*`, `google/timesfm-*`, `NX-AI/TiRex-*`, `qcw2333/YingLong_*`). The other 13 are leaderboard entries whose weights are not public yet and stay selectable so you can point them at a repository when one appears:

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
PARAM seasonal add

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
2. **forecasts immediately with the weights that are currently loaded** — the old model is not mutated;
3. **starts training a replacement in a background thread** on the full updated series, overlapping with the forecast;
4. **swaps the replacement in** when it is ready and bumps the generation counter.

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
» update #1 (+2 rows)  sales +4  gen 0  (old weights forecasting, replacement training)
   next: 2026-12-15T01:00:00 → 105.10 [97.78…112.42] …
⚙ training in background: 51 rows, generation 0…
✔ trained in 0.51s  generation 1  swapped=true
   live: MASE 1.107 · MAE 3.36 · RMSE 3.625 · 80% coverage 100.00% · 95% coverage 100.00%
```

- The update event carries the **previous generation** and the old forecast; the `trained` event carries the new generation and `swapped: true`. The next update is served by the new engine.
- Predictions emitted during training are scored when their timestamps arrive, so the reported live metrics remain honest.
- `--retrain-interval 30` debounces training on fast sources; `--no-retrain` disables training; `--no-save` leaves the store untouched; `--no-fit-initial` reuses stored weights; `--duration` and `--max-updates` bound a run.
- `--emit always` also emits forecast events when the file has not changed.
- For market sources the CLI charts **every** candidate on each forecast, not just the one the active engine scores: event title, shared probability axis and one line per contract. `--market-candidates N` controls how many contracts are tracked, so a live event view never collapses to a single person.

```bash
# Live probability chart for a nominee event, re-fetched every 30 seconds.
uv run tfa live theta \
  --source 'https://kalshi.com/markets/kxpresnomd/democratic-primary-winner/kxpresnomd-28' \
  --market-candidates 4 --interval 30
```

Run the included feed in one terminal and the loop in another:

```bash
uv run python examples/live_feed.py examples/live.csv &
uv run tfa live auto --source examples/live.csv --interval 2
```

> [!IMPORTANT]
> The CLI and TUI watch the source on the machine where they run. Point the daemon at a URL if the data lives elsewhere.

## CLI reference

```text
tfa run MODEL        forecast (auto-pull; --no-fit, --no-eval, --save, --chart line|bars|both|spark|none)
tfa train MODEL      fit or fine-tune and persist (--holdout, --epochs, --lr, --finetune, --no-save)
tfa live MODEL       live loop (--interval, --retrain-interval, --no-retrain, --duration, --max-updates)
tfa create NAME -f   build a model from a Modelfile (--no-train, --force)
tfa pull MODEL       register a catalog model (--force)
tfa list / ls        local models and holdout MASE
tfa ps               running forecast/train/live sessions
tfa show MODEL       manifest, params, metrics, engine details, Modelfile
tfa rm MODEL -y      remove a model
tfa cp SRC DST       copy a model
tfa catalog          browse all 122 models (--search, --family, --backend, --native)
tfa data SOURCE      inspect auto-parsed data (-t, --freq, --time-column, --fill, --market-*)
tfa serve            HTTP daemon (--host 127.0.0.1 --port 11435)
tfa tui              terminal UI (-d, -m)
tfa version
```

Global options: `-H/--host` to send commands to a running daemon instead of running in-process (`TFA_HOST` does the same via the environment). `TFA_HOME` relocates the store. Most data-producing commands accept `--json`; data flags are `-d/--data`, `-t/--target`, `-n/--horizon`, `--freq`, `--time-column`, `--fill` and repeatable `--param KEY=VALUE`. Kalshi/Polymarket URLs also accept `--market-series`, `--market-limit`, `--market-start`, `--market-end`, `--market-interval`, `--market-outcome` and `--market-candidates`.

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
  "source": "examples/retail_daily.csv",
  "target": "revenue",
  "horizon": 12
}' | jq '.values, .metrics'
```

Requests accept `model` (or `name`) plus data as `source`, `data`, `csv` or `values`; if the model was trained with a source, it can be omitted. Useful flags include `fit`, `evaluate`, `save`, `history`, `fill`, `freq` and `time_column`. Kalshi/Polymarket sources also accept `market_series`, `market_limit`, `market_start`, `market_end`, `market_interval`, `market_outcome` and `market_candidates`. `/api/live` accepts `interval`, `retrain`, `retrain_interval`, `epochs`, `lr`, `emit`, `max_updates` and `duration`, and emits `ready`, `feedback`, `forecast`, `training`, `trained`, `error` and `stopped` events.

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
tfa tui --data examples/retail_daily.csv --model auto
```

- **Models** sidebar: select a local model, pull a catalog entry, refresh.
- **Forecast** tab: data source, model, target and horizon; one-key run; an adaptive braille chart (line + forecast tail) above the interval table. The chart re-renders when the terminal is resized.
- **Live** tab: start and stop the feedback loop; a live chart of the current forecast (or all market candidates) plus a streaming log of feedback, forecasts and background training.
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
                                    old engine        (serves next forecast)
                                    trainer thread   (fit replacement + swap)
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
