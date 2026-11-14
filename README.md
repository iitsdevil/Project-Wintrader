# Wintrader

Probabilistic crypto forecasting: P(up), return quantiles (q10/q50/q90), volatility and a
regime/confidence label per asset and horizon (1h, 4h, 1d, 1w).

Design and data-flow diagram: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

## Use

```bash
.venv\Scripts\python -m wintrader ingest     # download/extend every feed, then quality report
.venv\Scripts\python -m wintrader quality    # quality report only
.venv\Scripts\python -m wintrader evaluate   # walk-forward, out-of-sample, after costs
.venv\Scripts\python -m wintrader research --step ablation   # snr | selection | ablation | deadzone | volatility | summary
.venv\Scripts\python -m wintrader forecast   # forecast from the latest closed bar
.venv\Scripts\python -m pytest               # includes leakage and alignment tests
```

`--only ohlcv derivatives onchain sentiment macro` limits `ingest`/`quality` to some feed
groups; `--symbols BTC/USDT` limits the assets. All parameters are in `configs/default.yaml`.

Open interest and long/short ratio are only served by Binance for the last 30 days, so
their history builds up from the first run: run `ingest` at least every few weeks
(ideally on a schedule) or those series will have holes.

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
| Too-good results are flagged | `pipeline.py` (`suspected_leakage`) | random-walk canary + planted-leak control |

New feature functions should be checked with `wintrader.leakage.assert_causal`.

## Not built yet

Training on the dead-zone / triple-barrier labels; liquidations, exchange net flows, BTC
dominance and buy/sell volume imbalance (no free keyless source); Reddit/news sentiment;
TimescaleDB backend;
sequence models; Optuna tuning; MLflow tracking; FastAPI serving.
