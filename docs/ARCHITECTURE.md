# Architecture

## Repository layout

One installable package (`wintrader`) instead of loose top-level `src/ingest`, `src/features`
folders: imports stay unambiguous (`wintrader.ingest`, not a global `ingest`), and tests,
notebooks and the CLI all import the same code.

```
configs/default.yaml        every parameter (feeds, lags, features, CV, costs)
src/wintrader/
  config.py                 pydantic models for the YAML
  ingest/                   DOWNLOAD
    base.py                   retry + backoff, rate limiter, HTTP client, Job protocol
    runner.py                 incremental run, failure isolation, provisional-row guard
    exchange.py               ccxt: OHLCV, funding, open interest, long/short ratio
    daily.py                  on-chain, sentiment, macro (pure parsers + jobs)
  store/                    PERSIST
    base.py                   storage contract: event_time / available_time / ingested_at / source
    parquet.py                Parquet backend (immutable history, atomic writes)
    pit.py                    point_in_time_join - the only sanctioned way to combine datasets
  quality.py                gaps, duplicates, outliers, bad bars, stale feeds -> report
  data/ohlcv.py             raw bars -> causal, gap-flagged model grid
  features/                 FEATURES (see "Feature pipeline" below)
    registry.py               FeatureSpec / FeatureRegistry / FeatureSet (name, group, timeframe, lookback)
    indicators.py             causal primitives (EMA, ATR, RSI, supertrend, fracdiff, Hurst, ...)
    trend.py momentum.py volatility.py volume.py structure.py returns.py   price groups
    derivatives.py external.py cross_asset.py calendar.py                  groups needing other data
    inputs.py                 FeatureInputs: bars + stored series, and how to truncate them
    build.py                  assembly, multi-timeframe resample + align, registry
  regime.py                 volatility / trend regime (rolling percentile, no fitting)
  targets.py                forward return, dead-zone direction, triple barrier, forward vol
  cv.py                     purged, embargoed walk-forward splits
  models/                   LightGBM: calibrated P(up), conformal quantiles, volatility
  backtest.py               fees, slippage, funding
  pipeline.py               walk-forward evaluation, live forecast
  leakage.py                assert_causal - truncation-invariance check for any feature
  cli.py                    ingest | quality | evaluate | forecast
sql/timescale_schema.sql    schema for the TimescaleDB backend (not yet wired in)
tests/                      leakage, alignment, gaps, ingest, CV, backtest
notebooks/                  exploration only; nothing here is imported by the package
(planned) src/wintrader/serve/   FastAPI service
```

## Data flow

```mermaid
flowchart LR
    subgraph Sources [Free sources, no API key]
        A[Binance / Bybit via ccxt<br/>OHLCV 15m-1w]
        B[Binance futures<br/>funding, OI, long/short]
        C[blockchain.info, DefiLlama<br/>on-chain]
        D[alternative.me<br/>Fear and Greed]
        E[Yahoo Finance<br/>macro]
    end
    Sources --> J[Jobs<br/>retry, rate limit,<br/>incremental since last event]
    J --> R[Runner<br/>drop rows not yet available,<br/>isolate failures]
    R --> S[(Store<br/>event_time, available_time,<br/>ingested_at, source)]
    S --> Q[Quality report<br/>gaps, duplicates,<br/>outliers, stale]
    S --> P[point_in_time_join<br/>on available_time]
    P --> F[Features<br/>causal, tested]
    F --> M[Models<br/>purged walk-forward]
    M --> BT[Backtest<br/>after costs]
    M --> API[Serve<br/>planned]
```

## The point-in-time rule

Every stored row has two times. `event_time` is what the value describes; `available_time`
is the earliest moment it could have been known. They differ by seconds for a funding
rate and by days for an on-chain daily statistic. Joining on `event_time` would hand the
model numbers before they existed.

| Dataset | event_time | available_time |
|---|---|---|
| OHLCV bar | bar open | open + timeframe (bar close) |
| Funding rate | settlement time | same instant |
| Open interest, long/short ratio | exchange stamp T | T + period (conservative: finality at T is undocumented) |
| BTC active addresses, hash rate | day, 00:00 UTC | + 60h (config) |
| Stablecoin supply | day, 00:00 UTC | + 24h (config) |
| Fear and Greed | day, 00:00 UTC | + 2h (config) |
| Macro daily close | session date, 00:00 UTC | + 24h, i.e. next UTC midnight (config) |

Lags are deliberately pessimistic: a value that arrives late costs a little freshness, a
value that arrives early is look-ahead bias.

Three further guards:

1. **No provisional rows.** The runner drops any row whose `available_time` is in the
   future (a forming bar, today's still-changing daily value).
2. **Immutable history.** Existing event times are never overwritten, so a provider's
   later revision cannot rewrite what the model "knew" in the past. `overwrite=True`
   exists for deliberate repairs only.
3. **Stale values expire.** `point_in_time_join(max_age=...)` turns a dead feed into NaN
   instead of carrying its last value forward forever.

Known limit: a backfill downloads history as the provider shows it *today*, so
revisions made before the first ingest are already baked in. From the first run onward
the store is a true point-in-time record.

## Feature pipeline

Each group is one module with one function that writes into a `FeatureSet`; every
feature it adds is registered with its group, timeframe, lookback and source. Groups
and all their windows are switched in `configs/default.yaml` (`features.groups`).

| Group | Module | Contents |
|---|---|---|
| trend | `trend.py` | EMA/SMA distance and spreads (in ATRs), MACD, ADX/DI, Ichimoku, Supertrend |
| momentum | `momentum.py` | RSI (several lengths), Stochastic RSI, ROC, Williams %R, CCI |
| volatility | `volatility.py` | ATR%, Bollinger %B/width, Keltner position, squeeze, realised / Parkinson / Garman-Klass vol |
| volume | `volume.py` | OBV z-score, VWAP deviation, MFI, CMF, volume z-score, relative volume |
| structure | `structure.py` | range position, distance to rolling high/low, confirmed swing pivots, efficiency ratio, Katz fractal dimension, Hurst |
| returns | `returns.py` | log returns at many lags, rolling skew/kurtosis, autocorrelation, fractional differencing |
| derivatives | `derivatives.py` | funding rate, z-scores and rolling sum, spot/perp basis and z-score; open interest and long/short ratio (off by default) |
| external | `external.py` | Fear & Greed, stablecoin supply, BTC active addresses, hash rate, macro closes: changes and z-scores |
| cross_asset | `cross_asset.py` | return, relative strength, beta and correlation vs BTC; BTC/ETH correlation; correlation with Nasdaq and DXY |
| calendar | `calendar.py` | hour / weekday (cyclical), time to next funding |
| regime | `regime.py` | volatility percentile rank and bucket, trend gap and bucket |

Rules the code follows:

- **Stationary by construction.** No raw price is ever a feature. Price distances are
  divided by ATR; everything else is a return, ratio, z-score or bounded oscillator.
  A test multiplies all prices by 1000 and requires every feature to stay the same
  (the fractionally differenced log price is the one deliberate exception).
- **Multi-timeframe.** 4h / 1d / 1w bars are resampled from the base bars (complete
  bars only, weeks start Monday), the price groups are run on them, and the result is
  joined on the higher-TF bar's close time. A base row therefore sees the newest bar
  whose close is at or before its own close - the forming bar is invisible.
- **Other datasets** are transformed on their own grid with trailing windows, then
  attached only through `point_in_time_join` with a maximum age.
- **Traps handled explicitly:** swing pivots are used only `pivot_span` bars after they
  form; Ichimoku's cloud is shifted forward and its lagging span is not used at all.
- **Proof.** `tests/test_leakage.py` rebuilds the whole matrix from only what was
  knowable at several cut points (bars truncated, series truncated by availability
  time) and requires identical values, for every feature of every group and timeframe.

Not available from free keyless data, so not built: buy/sell volume imbalance, BTC
dominance, exchange net flows.

## Targets

`targets.py` produces, per horizon: forward log return, binary up label, a three-class
direction label with a dead zone (neutral when |return| < k x ATR% x sqrt(horizon)),
triple-barrier label with exit return and holding time, and forward realised
volatility. Thresholds use the ATR known at the decision bar. The models currently
train on the binary label; the dead-zone and triple-barrier labels are produced and
tested but not yet used for training.

## Final-test holdout

Everything from `evaluation.holdout_start` (2026-02-14, the last 9 months as of the
data end) is the final test set. `holdout.development_inputs` cuts every input off
before that date, so no holdout price reaches a feature or a label (labels whose
outcome would fall inside it are NaN). `make_dataset`, `evaluate_horizon` and every
research study call `guard_development`, which raises `HoldoutAccessError` on holdout
rows. The only way in is `holdout_access(cfg, purpose)`, which appends to
`results/holdout_access.log`. The CLI has no command that evaluates on the holdout;
`forecast` trains on the newest data (logged) but reports no performance.

Caveat: before the holdout was introduced, the Phase 1-2 walk-forward runs had already
evaluated on those months as part of their aggregate numbers. No study since then has
touched them.

## Research studies

`python -m wintrader research --step <name>` runs on development data and writes
`results/<name>.csv`:

| Step | What it does |
|---|---|
| `snr` | plants a noisy copy of the forward return with a set signal-to-noise ratio and checks detection scales with it |
| `selection` | per-fold filter (near-constant, \|rho\| > 0.95 clusters) + SHAP ranking on an inner validation split; top-N models and stability |
| `ablation` | returns-only base, base + each group, all features; plus naive baselines on the same bars |
| `deadzone` | three-class model on dead-zone labels, calibrated, traded above a threshold chosen on earlier folds only |
| `volatility` | forward realised vol: model vs GARCH(1,1) fitted per fold vs trailing naive |
| `summary` | one table of all traded variants vs baselines with the Deflated Sharpe Ratio |

| `models` | per horizon: naive / random-walk / MA-crossover / reversal / logistic baselines, LightGBM (raw, Platt, isotonic), stacked blend, quantile model; reliability curves |
| `sequence` | GRU with multi-horizon quantile outputs, scored against LightGBM on identical rows |
| `regime` | no regime features vs regime as a feature vs one model per volatility regime |
| `tuning` | Optuna search nested in each fold's fit rows vs default parameters |
| `stable` | SHAP + permutation importance per fold, keeping only features stable across the folds so far |

Selection, calibration and threshold choice are all nested inside the walk-forward:
each sees only rows before the test block it is applied to.

## Modelling layer

One set of models is trained per horizon (`models/`):

| Module | Model | Fitted on fit slice | Fitted on calibration slice |
|---|---|---|---|
| `gbm.py` | LightGBM direction, quantiles, volatility, 3-class dead zone | trees | Platt/isotonic, conformal offset, vol bias |
| `linear.py` | logistic regression | imputer, scaler, coefficients | Platt |
| `sequence.py` | GRU, all horizons at once, quantile + direction heads | feature/return scaling, weights | early stopping, conformal offset, Platt |
| `tuning.py` | Optuna search for LightGBM | inner train / inner validation split | - |

The stacked blend learns its weights only from earlier folds' out-of-fold predictions
whose outcome was already known when the test block began. The GRU is purged by the
longest horizon so one network can serve all horizons; it is adopted only where it
beats LightGBM on both pinball loss and Brier score out of sample.

Every evaluated variant is logged to MLflow (`tracking.py`, local SQLite store) with
its parameters, metrics, a hash of its feature set and a version stamp of the data:

```bash
.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Adding a feed

Implement the `Job` protocol (`dataset`, `group`, `frequency`, `stale_after`,
`fetch(since)`) returning a frame built with `store.stamp(...)`, and append it in
`ingest.build_jobs`. Storage, incremental updates, quality checks and joins then work
unchanged. Reddit/news sentiment and any paid on-chain API plug in this way.

## Storage backends

Parquet is the working backend (one file per dataset under `data/`). `Store` is a
four-method protocol; `sql/timescale_schema.sql` holds the equivalent TimescaleDB
schema for when Docker/PostgreSQL is available.
