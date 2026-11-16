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
  models/gbm.py             LightGBM: calibrated P(up), conformal quantiles, volatility
  backtest.py               fees, slippage, funding, latency, trades, strategy statistics
  pipeline.py               walk-forward predictions and the leakage-canary evaluation
  evaluation/               EVALUATE (see "Evaluation and backtesting engine" below)
    engine.py                 walk-forward runs, sizing, baselines, forecast + strategy rows
    robustness.py             per year / regime, Monte Carlo, sensitivity, Deflated Sharpe
    report.py, assets/        self-contained HTML report
  leakage.py                assert_causal - truncation-invariance check for any feature
  training.py               PRODUCE: validate -> gates -> fit on all data -> register -> promote
  registry.py               MLflow model registry: versions, champion / previous / candidate
  serve/                    SERVE
    service.py                newest closed bar -> features -> logged predictions (+ SHAP)
    api.py                    FastAPI: /predict/{symbol}, /health, /models
  monitor/                  WATCH
    drift.py                  PSI and KS against the reference frozen in the model
    live.py                   prediction log, outcomes, live metrics, paper trading
    alerts.py                 Discord / Telegram
    run.py                    the monitoring job, including automatic rollback
    live_report.py            weekly live report: ledger metrics vs backtest band
  scheduler.py              APScheduler: cycle at bar close, monitor daily, retrain weekly,
                            heartbeat, backup, watchdog
  ops.py, backup.py         run status, self-checks, heartbeat; backup and restore
  ledger.py                 inputs hash; outcomes of live forecasts, written once
  risk.py                   risk-sizing aid from the volatility and range forecast
  cards.py                  model cards generated from the registry
  dashboard/                SHOW (Streamlit, read-only)
    data.py                   frames: forecasts + price bands, cone, indicators, regime, live table
    charts.py                 Plotly figures
    app.py                    the page
  research/                 open studies on development data: snr (sanity), volatility,
                            sizing (volatility-targeted position size)
    archive/                  CLOSED single-asset direction studies and the models only
                              they use; blocked by a config flag (docs/RESEARCH_LOG.md)
  cli.py                    one command per job; the list is in COMMANDS
tests/                      leakage, alignment, gaps, ingest, CV, backtest
notebooks/                  exploration only; nothing here is imported by the package
Dockerfile, docker-compose.yml, docker/   app image, MLflow image, database init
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
    M --> G{Gates}
    G -- pass --> REG[(MLflow registry<br/>champion / previous)]
    G -- fail --> CAND[candidate<br/>not served]
    REG --> API[API + prediction log]
    API --> MON[Monitoring<br/>drift, live vs backtest]
    MON -- worse live --> REG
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
`results/<name>.csv`. Every step except `snr`, `volatility` and `summary` is
single-asset direction tuning, which is **closed**: its code lives in
`research/archive/` and refuses to run unless
`research.allow_single_asset_direction_tuning` is set to true. What was tried and
why it is closed is in `docs/RESEARCH_LOG.md`.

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

The served models are in `models/gbm.py`. The other three rows were only ever used by
the closed studies and live in `research/archive/`:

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

## Evaluation and backtesting engine

`python -m wintrader backtest` runs on development data, writes `results/backtest_*.csv`
and `results/backtest_report.html` (one file, opens offline). `--reuse` rebuilds the
tables and the report from cached predictions in `reports/backtest/` without retraining.

| Part | What it does |
|---|---|
| Windows | every horizon is predicted twice, with a rolling (`cv.max_train_bars`) and an expanding training window, over identical purged + embargoed test blocks |
| Forecast metrics | accuracy, balanced accuracy, F1, AUC, Brier, log loss, ECE; pinball loss and q10-q90 coverage; MAE/RMSE of the median vs a zero forecast; volatility QLIKE/MAE/RMSE vs trailing volatility. Each is paired with its naive baseline and flagged if it does not beat it |
| Simulation | long/short when \|P(up) - 0.5\| exceeds a threshold; unit size or volatility-target size (target / predicted volatility, capped, never levered); each signal held for the horizon as overlapping sub-positions; filled one bar late; taker fee + slippage per side; stored funding rates, signed |
| Strategy metrics | CAGR, Sharpe, Sortino, Calmar, max drawdown, win rate and profit factor over trades, turnover, exposure |
| Baselines | spot buy-and-hold (no funding), volatility-targeted buy-and-hold, MA crossover, reversal, random - same bars, same costs, same latency |
| Robustness | per calendar year; per market regime (trailing 90-day return: bull / sideways / bear); Monte Carlo over trades (reordering for drawdown, bootstrap for return); grid of entry thresholds x fees |
| Multiple testing | Deflated Sharpe Ratio with the trial count = every variant simulated here + every variant of the earlier research studies |

Choices worth knowing:

- **One primary configuration** (`backtest.primary`) carries the verdict. It was fixed
  before any result existed. The threshold/fee/window/sizing grids are sensitivity
  analysis: nothing is selected from them, and each variant still counts as a trial.
- **Funding is signed.** A short receives a positive funding rate. This is realistic
  but less conservative than the flat charge on \|position\| used by the research
  studies; bars without a stored rate still get the flat charge.
- **Buy-and-hold is spot**, so it pays no funding: the harder benchmark.
- **A trade** is a run of bars on one side of the market. With overlapping
  sub-positions there is no cleaner unit; win rate and profit factor depend on it.
- **Monte Carlo treats trades as independent.** Losing streaks that cluster in a
  regime are broken up by the resampling, so its drawdowns are optimistic.
- **Feature importance** in the report is split gain on each fold's training rows:
  what the model used, not evidence that a feature predicts out of sample.

### Execution study (`wintrader research --step execution`)

Question: the backtest shows a small edge before costs that turnover destroys, so
does trading less rescue it? `research/archive/execution.py` leaves models and forecasts
untouched and changes only how a forecast becomes a position: hysteresis (enter at
one threshold, leave at a lower one), a minimum holding period, and a filter that
opens a position only when the median return forecast covers the round-trip cost.
It runs on the cached walk-forward predictions, so nothing is retrained.

- The grid (`research.execution`, 4 threshold pairs x 3 holds x 2 cost filters) was
  fixed before any result. Each combination is a trial; the one that reproduces the
  primary strategy is marked `reference` and not counted twice.
- `nested` is the number to read: per test fold it uses the rule that earned most on
  earlier folds, or stays flat if none earned anything. No hindsight is involved.
- Result (development data, 2026-11-16, `results/execution.csv`): turnover falls by
  up to ten times (BTC 1h: 4,335 to about 440 times capital a year) and the after-cost
  Sharpe rises from -7.1 to -0.7, but **no asset or horizon has a positive nested
  result**. Holding longer than the forecast horizon also dilutes the edge before
  costs. One of 288 new variants beats every baseline (JUP 4h, +1.3% in total), which
  is what chance alone produces; the highest Deflated Sharpe Ratio is 0.0001 over 780
  trials. The trading gates stay failed.
- Cost-aware (dead-zone) labels were already tested in the `deadzone` study with
  thresholds validated on earlier folds: none of its 18 variants beat the baselines.

### Order-flow study (`wintrader research --step orderflow`)

Question: does knowing who was the aggressor add forecasting skill? The `taker_flow`
feed (`ingest/exchange.py`, free, keyless, full history) stores per 1h bar how much
volume was bought by takers, on spot and on the perpetual. The `orderflow` feature
group (`features/orderflow.py`, 15 features) turns that into buy/sell imbalance over
1, 6, 24 and 168 bars, its z-score, trade-size and trade-count z-scores, and the gap
between spot and perpetual imbalance. It is attached by a point-in-time join on the
bar close and is covered by the truncation and future-shock leakage tests.

- Rule fixed before the first run: switch the group on by default only if it lowers
  the Brier score in at least 8 of the 9 asset/horizon cells (BTC, SOL, JUP at 1h,
  4h, 1d), same folds with and without.
- Result (development data, 2026-11-16, `results/orderflow.csv`): Brier is lower in
  **3 of 9** cells and every difference is inside the noise (largest per-fold
  t-statistic 1.5, and that one is in the wrong direction). BTC 1h accuracy moves from
  53.25% to 53.46%, less than one standard error. **The group stays off**
  (`features.groups` does not list it); the feed keeps running so the data is there.
- The 9 runs with order flow are counted as trials (789 in total).

## Production loop

```
bar close ──> ingest ──> features (full history, same code as training)
                              │
                              ├─> champion  ──> prediction log ──> API
                              ├─> previous  ──> shadow log      (rollback comparison)
                              └─> candidate ──> candidate log   (paper tracking only)

daily   ──> monitoring: stale feeds · feature PSI/KS · P(up) PSI · live vs backtest
                        · rollback if the champion is worse live · alerts
weekly  ──> retrain: walk-forward validation ─> gates ─> fit on all data ─> register
                     ─> promote (pass) or keep as candidate (fail)
```

Decisions:

- **Two sets of gates.** Forecast gates (base rate, pinball, calibration, coverage,
  leakage flag) decide promotion; trading gates (baselines after costs, Deflated
  Sharpe) only set the `trading_edge` label. The system's product is a calibrated
  forecast, and a model can be a good forecast without being a profitable strategy.
  The trade-off: a served model is no longer a claim of profitability, so every
  response, the CLI and the dashboard say so when the trading gates failed. The
  thresholds of both sets are unchanged from the single gate set they replace.
- **Three data scopes, never mixed.** Validation behind the gates: development data.
  Production fit: all data (logged, no evaluation). Live scoring: only predictions
  stamped at or after `evaluation.holdout_end`. The holdout window itself is scored by
  nothing until it is released.
- **The prediction log is write-once.** It uses the same store as market data, which
  never overwrites an existing event time, so live performance is computed from what
  the system actually said at the time.
- **No train/serve skew.** Serving builds features with the training code on the full
  stored history; a model refuses to predict if any of its features is missing.
- **Rollback is judged on live data only**, on the same bars for both models, and waits
  for `production.rollback.min_effective_samples` (resolved predictions divided by the
  horizon, because overlapping outcomes are not independent).
- **While the holdout is locked, retraining cannot change the gate verdict** (the
  validation data is frozen); it refreshes the fitted model. Set
  `production.validation_data: all` after releasing the holdout to validate on
  everything.
- **Drift alerts are on the share of drifted features**, with PSI and KS both required:
  slow features move with the market regime and one drifting feature is normal.

## Adding a feed

Implement the `Job` protocol (`dataset`, `group`, `frequency`, `stale_after`,
`fetch(since)`) returning a frame built with `store.stamp(...)`, and append it in
`ingest.build_jobs`. Storage, incremental updates, quality checks and joins then work
unchanged. Reddit/news sentiment and any paid on-chain API plug in this way.

## Storage backends

Parquet is the working backend (one file per dataset under `data/`). `Store` is a
four-method protocol, so another backend can be added without touching the rest.
In Docker, PostgreSQL holds only the MLflow model registry.
