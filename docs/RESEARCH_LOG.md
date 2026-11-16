# Research log

Everything that has been tried to find a tradable edge, in order, with the number of
trials each study added. **Every future experiment is appended at the bottom with its
trial count.** The count matters: the Deflated Sharpe Ratio discounts a result by the
number of variants tried, so an unlogged trial makes every later result look better
than it is.

- **Trials so far: 807.**
- **Best Deflated Sharpe Ratio so far: 0.01** (the gate is 0.5).
- **Status: single-asset direction tuning is closed** (see "Conclusion").

A *trial* is one traded variant of a model or rule on one asset and horizon, evaluated
after costs on development data. Reference rows that repeat an already-counted variant
are not counted twice. All studies ran on development data only (before 2026-02-14);
the final-test holdout (2026-02-14 to 2026-11-15) has never been evaluated.

## What was tried

Assets: BTC/USDT, SOL/USDT, JUP/USDT. Horizons: 1h, 4h, 1d, 1w. Costs: 5 bps taker fee
and 2 bps slippage per side, plus funding. Baselines: buy-and-hold, volatility-targeted
buy-and-hold, MA crossover, last-bar reversal, random.

| # | Study | Question | Trials | Best Sharpe after costs | Result file |
|---|---|---|---|---|---|
| 1 | `ablation` | Which feature groups help: returns only, plus each group, all? | 72 | 0.17 | `results/ablation.csv` |
| 2 | `selection` | Does per-fold feature selection (top-N by SHAP) help? | 18 | 0.10 | `results/selection.csv` |
| 3 | `deadzone` | Do cost-aware labels (ignore moves smaller than k x ATR) with a threshold chosen on earlier folds help? | 18 | 0.33 | `results/deadzone.csv` |
| 4 | `models` | Logistic regression, LightGBM (raw, Platt, isotonic), stacked blend | 60 | 0.60 | `results/models_direction.csv` |
| 5 | `sequence` | A GRU with multi-horizon outputs against LightGBM | 12 | 0.61 | `results/models_sequence.csv` |
| 6 | `regime` | Regime as a feature, or one model per volatility regime | 12 | 0.43 | `results/models_regime.csv` |
| 7 | `tuning` | Optuna hyper-parameter search nested in each fold | 6 | 0.29 | `results/models_tuning.csv` |
| 8 | `stable` | Only features whose importance is stable across folds | 6 | 0.14 | `results/models_stable.csv` |
| 9 | `backtest` | The Phase 4 engine: 2 training windows x 2 sizings x 6 entry bands x 12 asset/horizons | 288 | 1.01 | `results/backtest_strategies.csv` |
| 10 | `execution` | Trade less: hysteresis, minimum hold, expected-move-vs-cost filter; rule chosen on earlier folds | 288 | 0.31 | `results/execution.csv` |
| 11 | `orderflow` | Do taker buy/sell volume features (spot and perpetual) improve the forecast? | 9 | -0.27 | `results/orderflow.csv` |
| | **Total** | | **789** | | |

"Best Sharpe" is the best single variant in hindsight, out of the trials in that row.
Buy-and-hold over the same bars had a Sharpe of about 0.5 for BTC and SOL. The 1.01 in
row 9 is a JUP 1h variant that traded 45 times in four folds; its Deflated Sharpe
Ratio is 0.0002.

Two studies are not direction tuning and are not counted as trials: `snr` (a sanity
check that a planted signal is detected in proportion to its strength) and
`volatility` (the volatility model against GARCH(1,1) and trailing volatility).

## What failed and why

1. **The direction forecast is real but small.** BTC 1h is right 53.3% of the time out
   of sample (standard error 0.3%), SOL 1h 52.3%. At 1d and 1w the models are no
   better than the base rate. No leakage flag was ever raised.
2. **Costs dominate.** The primary strategy on BTC 1h has a Sharpe of +0.43 before
   costs and -7.13 after, because it turns over about 4,300 times its capital a year.
   All 12 primary configurations fail to beat the baselines after costs.
3. **Trading less dilutes the edge.** The 1h forecast is informative for about one
   hour. Holding longer to save fees cuts turnover up to ten times (BTC 1h: 4,335 to
   443) but the Sharpe only improves to -0.72 when the rule is chosen without
   hindsight. No asset or horizon has a positive result that way.
4. **More model does not help.** Feature selection, stable selection, tuning, regime
   models, a GRU and a stacked blend all land within noise of the default LightGBM.
5. **More features did not help.** Order-flow features lowered the Brier score in 3 of
   9 cases, all within noise; the pre-set rule required 8 of 9. Cost-aware labels did
   not produce a variant that beats the baselines.
6. **The few "winners" are what chance produces.** Out of 789 trials, 12 beat every
   baseline nominally: 11 on JUP, which has four folds of history and a falling
   price that makes buy-and-hold easy to beat, and one weekly SOL model. The
   highest Deflated Sharpe Ratio among all trials is 0.01 (a weekly JUP model,
   scored when the trial count was still 204); in the backtest and the execution
   study it is 0.0004.

What does work: the forecasts are calibrated. Five models (BTC 1h and 4h, SOL 1h and
4h, JUP 1h) beat the base rate, cover about 80% of outcomes with their 10%-90% band and
have a calibration error below 0.03. They are served as forecasts, labelled as having
no demonstrated trading edge. See `docs/model_cards/`.

## Conclusion

**Single-asset direction tuning is closed.** Eleven studies and 789 trials on three
assets agree: there is a small, short-lived directional edge that does not survive
realistic costs, and neither better models, more features, cost-aware labels nor
slower trading changes that. Further variants of the same idea mostly add trials,
which lowers the credibility of anything found later.

The closed studies live in `src/wintrader/research/archive/`. They refuse to run
unless `research.allow_single_asset_direction_tuning` is set to `true` in the config.
That flag is the owner's explicit override. A run made with it must be logged below.

Ideas that are **not** closed, because they are a different question:

- ranking many assets against each other (cross-sectional), rebalanced slowly;
- open-interest and long/short features, once several months have been collected;
- using the volatility and quantile forecasts for sizing and risk;
- new data that is not a transformation of price and volume.

The final-test holdout is opened once, on a final design, and only when the owner asks.

## How to add an entry

Before running: write down the question, the grid and the decision rule. After: add a
row to the table (or a new table for a new line of work), update the trial total at
the top, and say plainly whether the rule was met.

| Date | Study | Question and pre-set rule | Trials added | Total | Outcome |
|---|---|---|---|---|---|
| 2026-11-16 | `execution` | Does trading less leave an edge? Read the `nested` result only. | 288 | 780 | No positive nested result. |
| 2026-11-16 | `orderflow` | Enable the group only if Brier improves in at least 8 of 9 cells. | 9 | 789 | 3 of 9. Group stays off. |
| 2026-11-17 | `sizing` | Long-only BTC sized by forecast volatility (targets 20/30/40%, horizons 1h/4h/1d, rebalance band 0 and 10%). USEFUL only if Sharpe AND drawdown beat buy-and-hold at every target and Sharpe beats a constant position of the same average size. | 18 | 807 | Not useful at any horizon. See below. |

## Risk sizing (not direction research)

`wintrader research --step sizing`, `results/sizing.csv`, development data, after costs,
primary rebalance band 10%. Buy-and-hold BTC over the same bars: Sharpe 0.54, maximum
drawdown -67%.

| Volatility forecast | Target | Sharpe | Max drawdown | Turnover (x capital / year) | Realised vol | Constant-size benchmark: Sharpe / drawdown |
|---|---|---|---|---|---|---|
| 1d model | 20% | 0.31 | -32% | 49 | 22% | 0.54 / -40% |
| 1d model | 30% | 0.41 | -41% | 50 | 32% | 0.54 / -53% |
| 1d model | 40% | 0.43 | -51% | 35 | 40% | 0.54 / -61% |
| 4h model | 30% | 0.20 | -48% | 249 | 34% | 0.53 / -57% |
| 1h model | 30% | -0.18 | -60% | 418 | 38% | 0.54 / -62% |
| trailing (naive) | 30% | 0.20 | -49% | 91 | 32% | |

- **Sharpe is lower than buy-and-hold in every case.** Scaling down when volatility is
  forecast high did not improve the return per unit of risk; the rebalancing costs
  and missed rebounds outweigh it.
- **Drawdowns are smaller, and with the 1d forecast smaller than simply holding
  less.** At a 20% target the drawdown is -32% against -40% for a constant position of
  the same average size. That is the one thing the volatility forecast buys.
- **The 1d forecast hits its target** (realised 22 / 32 / 40% for targets 20 / 30 / 40%)
  and beats trailing volatility at every target. The 1h and 4h forecasts trade far too
  much to be used this way.
- Verdict by the pre-set rule: not useful as a way to beat buy-and-hold. It is a
  drawdown-control tool with a cost in Sharpe, and is offered as such in the risk
  tool (`GET /risk/{symbol}`), never as a signal.
