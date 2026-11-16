# Wintrader

Probabilistic crypto forecasting: P(up), return quantiles (q10/q50/q90), volatility and a
regime/confidence label per asset and horizon (1h, 4h, 1d, 1w).

Design and data-flow diagram: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,research,serve,dashboard]"
```

## Use

```bash
.venv\Scripts\python -m wintrader ingest     # download/extend every feed, then quality report
.venv\Scripts\python -m wintrader quality    # quality report only
.venv\Scripts\python -m wintrader evaluate   # walk-forward, out-of-sample, after costs
.venv\Scripts\python -m wintrader research --step models     # see docs/ARCHITECTURE.md for all steps
.venv\Scripts\python -m wintrader backtest   # full evaluation + HTML report (add --reuse to skip training)
.venv\Scripts\python -m wintrader forecast   # forecast from the latest closed bar
.venv\Scripts\python -m pytest               # includes leakage and alignment tests
```

`--only ohlcv derivatives orderflow onchain sentiment macro` limits `ingest`/`quality` to some feed
groups; `--symbols BTC/USDT` limits the assets. All parameters are in `configs/default.yaml`.

Open interest and long/short ratio are only served by Binance for the last 30 days, so
their history builds up from the first run: run `ingest` at least every few weeks
(ideally on a schedule) or those series will have holes.

The `orderflow` feed (taker buy/sell volume per bar, spot and perpetual) is ingested
but its feature group is switched off: on development data it did not improve the
forecasts (see `docs/ARCHITECTURE.md`). Add `orderflow` to `features.groups` to use it.

## Production

Commands (all take `--config` or the `WINTRADER_CONFIG` environment variable):

| Command | What it does |
|---|---|
| `retrain` | walk-forward validation, evaluation gates, fit on all data, register in MLflow, promote if every gate passes |
| `cycle` | one bar-close cycle: ingest, features, predictions for every horizon whose bar just closed (`--no-ingest` to skip the download) |
| `monitor` | feed staleness, feature / prediction / calibration drift, live vs backtest, rollback, alerts |
| `schedule` | runs `cycle` at every bar close, `monitor` daily and `retrain` weekly |
| `serve` | HTTP API (`--with-scheduler` to run the jobs in the same process) |
| `models` | registered versions, their role and gate results |
| `dashboard` | Streamlit dashboard on port 8501 (read-only) |

### Run it with Docker

```bash
cp .env.example .env
```

Set `POSTGRES_PASSWORD` in `.env` (and, optionally, the alert targets), then:

```bash
docker compose build
```

```bash
docker compose up -d db mlflow
```

```bash
docker compose run --rm scheduler ingest
```

```bash
docker compose run --rm scheduler retrain
```

```bash
docker compose up -d
```

The API is on http://localhost:8000 (interactive docs at `/docs`), the dashboard on
http://localhost:8501 and the MLflow UI on http://localhost:5000. All are bound to
localhost and have no authentication: put a reverse proxy with authentication in front
before exposing them.

### Run it without Docker

```bash
.venv\Scripts\python -m wintrader retrain
```

```bash
.venv\Scripts\python -m wintrader serve --with-scheduler
```

Models then live in `mlflow.db` + `mlartifacts/` next to the project.

### Keep live data running on Windows

```bash
powershell -File scripts\install_scheduler_task.ps1
```

This registers a per-user task, "Wintrader Scheduler", that starts
`scripts\run_scheduler.cmd` at logon. The launcher runs `wintrader schedule` and
restarts it a minute after any exit; output goes to `logs\scheduler.log`. Nothing
runs while the PC is asleep or off: price bars are back-filled on the next cycle,
but open interest and long/short ratio older than 30 days are lost. Run only one
scheduler at a time. Remove the task with
`Unregister-ScheduledTask -TaskName "Wintrader Scheduler"`.

### Dashboard

```bash
.venv\Scripts\python -m wintrader dashboard
```

Six tabs: current forecasts per asset and horizon (P(up) and the 10%-90% price band),
candlesticks with the forecast cone, indicator panels per timeframe with the regime
status, live performance next to the backtest, feature importance and the SHAP
contributions of the newest forecast, and the latest backtest report. It only reads:
the store, the registry and the result files. Forecasts from models that failed the
gates are shown but marked as such, and every page carries the notice that these are
probabilistic forecasts, not advice.

### API

`GET /predict/{symbol}?horizon=4h` (symbol as `BTC-USDT` or `BTCUSDT`) returns P(up),
q10/q50/q90 of the log return, forecast volatility, regime, confidence, the top SHAP
contributions to the direction model, the model version and whether it passed the
gates, the bar the forecast was made from (`as_of`) and a `stale` flag.
`GET /health` reports data freshness, registry reachability and the last monitoring
run. `GET /models` lists every registered version.

### Gates, promotion, rollback

- Gates are in `production.gates`, in two sets that answer different questions.
  - `forecast`: is this a trustworthy probabilistic forecast? The model must beat the
    base rate (Brier) and the unconditional quantiles (pinball), be calibrated, cover
    ~80% with q10-q90 and carry no leakage flag. These gates decide promotion.
  - `trading`: does trading the forecast pay? The primary strategy must beat
    buy-and-hold and the naive baselines after costs with a Deflated Sharpe Ratio of
    at least 0.5 across every variant ever tried. These gates never decide promotion;
    they set `trading_edge`.
- A model that passes the forecast gates becomes `champion` (`approved: true`); the old
  champion becomes `previous` and keeps predicting in shadow. If it fails a trading
  gate it is still served, with `trading_edge: false`, the failed gates listed and a
  warning in every response and on the dashboard: a calibrated forecast is not a
  profitable strategy.
- A model that fails a forecast gate is registered as `candidate` and is **not
  served**: `/predict` answers 409 with the list of failed gates. Set
  `serving.serve_unapproved: true` to serve it anyway, marked `approved: false`.
- Monitoring compares the champion's live Brier score with the previous model's on the
  same bars (or with the base rate) and rolls back automatically when it is worse by
  `production.rollback.brier_margin` after enough resolved predictions.
- Gate validation uses development data only while the final-test holdout is locked.
  The production fit uses all data and is recorded in `results/holdout_access.log`.
  Live monitoring scores only predictions made after `evaluation.holdout_end`.

### Alerts

Set `WINTRADER_DISCORD_WEBHOOK`, or `WINTRADER_TELEGRAM_TOKEN` and
`WINTRADER_TELEGRAM_CHAT_ID`, in the environment (`.env` for Docker). Without them
alerts are written to the log only. Alerts fire for stale or failing feeds, feature
drift, a shifted P(up) distribution, live performance worse than the backtest, a
rollback, and a failed scheduled job.

## Leakage rules and where they are enforced

| Rule | Enforced in | Tested by |
|---|---|---|
| The last 9 months are a locked final test set | `holdout.py` (guard + audit log) | `tests/test_holdout.py` |
| Feature selection and trade thresholds are fitted inside each fold | `features/selection.py`, `research/studies.py` | `test_selection_only_ever_sees_the_folds_fit_rows` |
| Datasets are joined on when a value became available, not its event time | `store/pit.py` | `tests/test_store.py` |
| Unfinished bars / provisional daily values are never stored | `ingest/runner.py` | `tests/test_ingest.py` |
| Provider revisions cannot rewrite history | `store/parquet.py` (first write wins) | `test_history_is_immutable...` |
| Feature at bar t uses data up to the close of bar t only | every module in `features/` | truncation invariance over all groups, future-shock test |
| Higher-timeframe features use the last closed bar | `features/build.py::align_to_base` | `test_no_higher_timeframe_bar_leaks_before_its_close` (4h, 1d, 1w) |
| Swing pivots are used only once confirmed | `features/structure.py` | `test_swing_pivot_is_only_known_after_its_right_side_exists` |
| Label thresholds use only the ATR known at decision time | `targets.py` | `test_threshold_uses_only_information_known_at_decision_time` |
| Targets never touch features | `targets.py` (separate frame, `y_` prefix) | `test_targets_are_strictly_future...` |
| Training labels never overlap the test block | `cv.py` (purge = horizon, plus embargo) | `tests/test_cv.py` |
| Calibration fitted inside the training fold only | `cv.py` fit/calib slices, `models/gbm.py` | fold-order assertions |
| A position cannot earn the bar that produced it | `backtest.py` | `test_signal_cannot_profit_from_its_own_bar` |
| An order is filled one bar after its signal | `backtest.py` (`lag`), `backtest.latency_bars` | `test_one_bar_latency_delays_the_first_earning_bar` |
| Position size uses only the forecast of its own bar | `evaluation/engine.py` | `test_model_position_uses_only_its_own_row` |
| Bull/bear/sideways label is known before the bar starts | `evaluation/robustness.py` | `test_market_regime_is_known_before_the_bar_and_labels_trends` |
| Only predictions made after the holdout window are scored live | `holdout.live_only`, `monitor/live.py` | `test_only_predictions_made_after_the_holdout_window_are_scored` |
| A logged forecast cannot be changed afterwards | `store/parquet.py` (first write wins) | `test_prediction_is_logged_once_and_served_with_all_fields` |
| Serving uses exactly the training features | `registry.ModelBundle.predict` | `test_shap_contributions_add_up_to_the_models_log_odds` |
| Too-good results are flagged | `pipeline.py` (`suspected_leakage`) | random-walk canary + planted-leak control |

New feature functions should be checked with `wintrader.leakage.assert_causal`.

## Not built yet

Training on the dead-zone / triple-barrier labels; liquidations, exchange net flows, BTC
dominance and buy/sell volume imbalance (no free keyless source); Reddit/news sentiment;
TimescaleDB backend for market data (the compose database serves MLflow only; market
data and the prediction log are Parquet files on a volume); API authentication.
