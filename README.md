# Wintrader

Open **15m Forward Test.cmd** for the [desktop-only forward trial](docs/FOCUS_15M_FORWARD.md).
Open **15m Shadow Test.cmd** for the [seven-detector desktop study](docs/FOCUS_15M_SHADOW.md).
Choose **4** for daily accuracy, significant moves caught and missed, and false alarms
by coin. Choose **8** for Focus, Range, Pressure, Synchronized, Adaptive threshold,
Unanimous alert and Early checks on the same intervals. Choose **5** for the
earlier four-model comparison and 14-minute warnings. Registered trials resume at Windows
sign-in unless stopped or complete.

See the [offline 15-minute warning backtests](docs/FOCUS_15M_CHECKPOINTS.md)
for earlier and later checks, per-coin results and the daily false-alarm tradeoff.
The [downside study](docs/FOCUS_15M_DOWNSIDE.md) compares drop warnings against
all seven on shared observations and tests per-coin false-alarm limits.

Launch **Preview Forecast Studio.cmd** on Windows. Open [Forecast Studio](http://127.0.0.1:8796/studio)
for live scorecards, price-range replay, movement research, market scanning,
portfolio stress tests and local alerts. See [Studio operations and evaluation](docs/STUDIO.md).
This branch is separate from the installed recorder. Preview uses the desktop
snapshot and never starts a recorder. The installed shortcut still opens the original app.

[Live five-horizon site, launch instructions and replay results](docs/PULSE.md).


Probabilistic crypto forecasting: P(up), return quantiles (q10/q50/q90), volatility and a
regime/confidence label per asset and horizon (1h, 4h, 1d, 1w).

Design and data-flow diagram: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Status: v1.0

- **Registry:** four champions at the December 19 review (BTC 4h, SOL 1h and 4h,
  JUP 1h). BTC 1h rolled back. Check the current aliases with `wintrader models`. Each has
  a card with its version, feature-set hash, data range and gate results:
  [docs/model_cards/MODEL_CARD.md](docs/model_cards/MODEL_CARD.md).
- **No trading edge.** No model beats the baselines after costs. Every served forecast
  says so in the API, the CLI and the dashboard.
- **Research:** 1,628 trials including prospective comparisons, logged in
  [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md). Single-asset direction tuning is closed
  and blocked by `research.allow_single_asset_direction_tuning: false`. Append every
  new experiment and its trial count to that log.
- **Live record:** every served forecast goes into an immutable ledger and its outcome
  is recorded once the horizon has passed; a weekly report compares live results with
  the backtest. See "Live ledger, weekly report and risk tool".
- **Final-test holdout** (2026-02-14 to 2026-11-15): locked, never evaluated.
- **CI:** ruff, mypy and the test suite run on every push (`.github/workflows/ci.yml`).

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
.venv\Scripts\python -m wintrader research --step volatility # most steps are closed: docs/RESEARCH_LOG.md
.venv\Scripts\python -m wintrader backtest   # full evaluation + HTML report (add --reuse to skip training)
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

Set `POSTGRES_PASSWORD` in `.env`, and the Telegram and health-check values described
under "Alerts" below. `.env` is git-ignored: secrets never go into the repository.
On Linux, make the backup folder writable for the container user first:

```bash
mkdir -p backups && sudo chown 1000:1000 backups
```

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

Check that everything is up and what ran last:

```bash
docker compose ps
```

```bash
docker compose exec scheduler python -m wintrader status
```

```bash
docker compose logs --tail 50 scheduler
```

Every service has `restart: unless-stopped`, so the stack comes back by itself after a
crash or a reboot (enable the Docker service at boot: `sudo systemctl enable docker`).
Logs rotate at 10 MB, five files per service. State lives in named volumes
(`market-data`, `results`, `reports`, `db-data`, `mlflow-artifacts`).

> The Docker stack has not yet been run end to end on a machine with Docker; the
> commands above are the intended procedure. See "Operations" for what is tested.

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

This registers a per-user task, "Wintrader Scheduler", that runs `wintrader schedule`
at logon and checks every 15 minutes: if the scheduler is not running (crash, closed
window, the PC woke from sleep) it is started again. The application log is
`logs\wintrader.log` (rotated, five files of 5 MB).

How it runs depends on the Python the `.venv` is built on, and the script picks the
mode itself:

- **python.org Python: no window.** It runs `pythonw.exe` in the background.
- **Microsoft Store Python: a console window.** The Store Python cannot be started from
  Task Scheduler without one. Closing the window stops the scheduler until the next
  15-minute check.

To move to the windowless mode, install Python 3.11 from python.org (per-user is
enough), rebuild the environment on it, then run the install script again:

```bash
%LOCALAPPDATA%\Programs\Python\Python311\python.exe -m venv .venv
```

```bash
.venv\Scripts\python -m pip install -e ".[dev,research,serve,dashboard]"
```

Nothing runs while the PC is asleep or off: price bars are back-filled on the next
cycle and the missed forecasts are logged as missing; open interest and long/short
ratio older than 30 days are lost. Run only one scheduler at a time. Pause it with
`Disable-ScheduledTask -TaskName "Wintrader Scheduler"`; remove it with
`Unregister-ScheduledTask -TaskName "Wintrader Scheduler"`.

### Website (live chart and forecasts)

```bash
.venv\Scripts\python -m wintrader serve
```

Then open http://localhost:8000. Pick a coin at the top; the page shows:

- **Live price and chart.** Taken straight from Binance's public spot price stream in
  your browser (no API key, no account). Candles of 1 minute to 1 day; the dashed lines
  are the forecast range of the period you pick.
- **One card per period (1 hour, 4 hours, 24 hours, 7 days).** The chance the price
  ends up or down, a one-line verdict ("Slight lean up"), the range the price should
  end in 8 times out of 10, the inputs that moved the forecast most, and the model's
  live track record. Models that failed their quality checks are marked experimental.

Forecasts refresh every minute from the forecast log, so they are only as current as
the scheduler: if it is off, the page says the forecasts are paused. The site never
places trades and is not advice.

### Dashboard (detailed views)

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

### Live ledger, weekly report and risk tool

- **Ledger.** A forecast is written when it is issued (decision time, model version,
  a hash of the exact inputs, P(up), quantiles, volatility) and never changed. When
  its horizon has passed, the outcome (realised return, direction, volatility, both
  prices, and the naive volatility forecast as it stood then) is written once to a
  separate `outcomes/...` dataset. Later price revisions do not alter it. Forecasts
  that were never made are in `missed/...`.
- **Weekly live report.** Monday 08:30 UTC, or on demand:

```bash
.venv\Scripts\python -m wintrader live-report
```

  It writes `reports/live/latest.html` (and a dated copy) and sends a summary plus the
  file to Telegram/Discord: forecasts made, live Brier score next to the backtest, a
  calibration curve, q10-q90 coverage and the volatility forecast's error against
  trailing volatility. A model is **flagged** when a live metric falls outside the
  central 95% of the same metric over same-length windows of its walk-forward
  backtest. Nothing is judged below 30 independent forecasts.
- **Risk tool.** `GET /risk/{symbol}?horizon=4h&account=10000&risk_pct=1&stop_mult=2&target_vol=0.3`
  and the dashboard's "Risk sizing" tab: forecast volatility, the 10%-90% range, a
  stop distance (a multiple of forecast volatility) and two position sizes, one for a
  fixed account risk and one for a volatility target. **It is a risk-sizing aid, not
  a trade signal:** it never reports direction, and it only uses models that passed
  the forecast-quality gates. In the walk-forward study, sizing BTC by forecast
  volatility cut drawdowns but lowered the Sharpe ratio (`docs/RESEARCH_LOG.md`).

### Alerts

Set `WINTRADER_TELEGRAM_TOKEN` and `WINTRADER_TELEGRAM_CHAT_ID` (and/or
`WINTRADER_DISCORD_WEBHOOK`) in the environment: `.env` for Docker. Without them alerts
are written to the log only. To get the Telegram values: message @BotFather, send
`/newbot`, copy the token; then message your new bot once and ask @userinfobot for
your chat ID.

| Alert | Raised by | When |
|---|---|---|
| Scheduler not running | watchdog (in the API container and in the scheduler) | no successful cycle for 75 minutes |
| Ingest failure | every cycle | any feed raised an error |
| Stale feed | daily monitoring | a feed delivered nothing new for its `stale_after` |
| Forecast job failure | every cycle | a forecast or any scheduled job raised an error |
| Missed forecasts | first cycle after downtime | bars passed with no forecast |
| Disk above 85% | watchdog | `ops.disk_alert_pct` |
| Database unreachable | watchdog | the model registry does not answer |
| Drift, calibration, rollback | daily monitoring | see "Gates, promotion, rollback" |
| Daily status | 08:00 UTC | always, one message |

The same alert is not repeated within `monitoring.alerts.cooldown_hours` (6).

### Operations: health, downtime, backups

- **Health.** `GET /health` reports whether the scheduler is alive, the last
  successful ingest and forecast run, the last forecast and last retrain per served
  model, missed forecasts, disk use and data freshness. `wintrader status` prints the
  same and exits with code 1 if a self-check fails.
- **External check.** Nothing inside a dead machine can raise an alarm. Create a check
  on healthchecks.io (period 1 hour, grace 15 minutes) and put its ping URL in
  `WINTRADER_HEALTHCHECK_URL`; it is pinged after every successful cycle, and
  healthchecks.io notifies you when the pings stop.
- **After downtime.** The first cycle back-fills the data: every feed resumes from its
  last stored row. Open interest and long/short ratio can only be recovered for the
  last 30 days. Forecasts are never back-filled: bars that passed are written to the
  `missed/...` datasets and counted in `/health`, so the live record only ever holds
  forecasts that were made on time.
- **Backups.** Nightly at 02:30 UTC the scheduler archives the Parquet store
  (market data, forecast log, missed-forecast log), `results/` and `reports/` to
  `ops.backup.dir`, keeping the newest 14. In Docker that is `BACKUP_DIR` on the host,
  where the `backup` service also writes a `pg_dump` of the MLflow database and an
  archive of the model files. Point `BACKUP_DIR` at another disk or a synced folder:
  a backup on the same disk does not survive that disk.

Back up now, then restore into an empty folder to check it:

```bash
.venv\Scripts\python -m wintrader backup
```

```bash
.venv\Scripts\python -m wintrader restore --target restore_test
```

`restore` verifies the archive's checksum first and refuses to overwrite existing
files unless `--force` is given. In Docker, restore the registry with:

```bash
docker compose stop api scheduler dashboard mlflow
```

```bash
docker compose run --rm --entrypoint /scripts/pg_restore.sh backup
```

```bash
docker compose up -d
```

Tested: the file backup and restore (automated round-trip test, and a real run on
this project's data). Not yet tested: the two PostgreSQL scripts, which need Docker.

## Leakage rules and where they are enforced

| Rule | Enforced in | Tested by |
|---|---|---|
| The last 9 months are a locked final test set | `holdout.py` (guard + audit log) | `tests/test_holdout.py` |
| Feature selection and trade thresholds are fitted inside each fold | `research/archive/selection.py`, `research/archive/direction.py` | `test_selection_only_ever_sees_the_folds_fit_rows` |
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

See [breakout direction and alert coverage](docs/BREAKOUT_DIRECTION.md) for the desktop replay.

See the [15-minute focused replay](docs/FOCUS_15M.md) for the false alarm and conditional direction comparisons. Existing defaults remain in place.
The [December miss review](docs/FOCUS_15M_MISSES.md) covers two missed moves,
the per-coin false-alarm limit and the separate five-minute recheck.
The [BTC and SOL drop review](docs/FOCUS_15M_DROPS.md) compares the three
detectors, a one-minute recheck and daily versus cumulative false-alarm limits.
