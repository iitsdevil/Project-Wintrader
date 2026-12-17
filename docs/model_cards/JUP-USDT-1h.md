# Model card: JUP/USDT 1h

Release **v1.0**. Generated from the model registry by `wintrader model-cards`;
do not edit by hand.

## What it is

A probabilistic forecast for JUP/USDT over the next 1h: the
probability that the price is higher (`p_up`), return quantiles (q10 / q50 / q90) and
forecast volatility. Outputs are probabilities with uncertainty, not advice.

**No demonstrated trading edge.** Trading this forecast did not beat the baselines after costs. It is served as a calibrated forecast only.

## Identity

| | |
|---|---|
| Registry name | `wintrader-JUP-USDT-1h` |
| Version | 3 (role: champion) |
| Trained at | 2026-11-16T12:28:16+00:00 |
| Feature set hash | `5becdf822094` (294 features) |
| Feature groups | trend, momentum, volatility, volume, structure, returns, calendar, regime, derivatives, external, cross_asset |
| Data version | `8bc247cb3603` |
| Model | LightGBM: direction (calibrated), quantiles (conformal), volatility |
| Base rate of "up" in training | 48.8% |

## Data

| | |
|---|---|
| Production fit | 2024-04-03 04:00 to 2026-11-16 09:00 UTC (rolling window, at most 26280 bars; the newest 20% calibrate) |
| Validation | walk-forward on development data only, before 2026-02-14 |
| Validation size | 7,578 out-of-sample rows in 4 folds |
| Final-test holdout | 2026-02-14 to 2026-11-15: locked, never used for selection or evaluation |

The production fit includes rows inside the holdout window. That is recorded in
`results/holdout_access.log`; the fit produces no performance number.

## Forecast-quality gates (decide whether the model is served)

| Gate | Value | Threshold | Result |
|---|---|---|---|
| Effective out-of-sample samples | 7,578 | at least 100 | pass |
| Brier score vs base rate | 0.24986 vs 0.24994 | excess at most 0 | pass |
| Quantile (pinball) loss vs unconditional | -1.2% | at most +0.0% | pass |
| q10-q90 coverage | 82.1% | 80% +/- 5% | pass |
| Calibration error (ECE) | 0.0160 | at most 0.03 | pass |
| Leakage flag | not raised | not raised | pass |

Directional accuracy in validation: 50.98% (standard error 0.57%).
Volatility forecast beats trailing volatility: no.

## Trading gates (decide only the trading-edge label)

| Gate | Value | Threshold | Result |
|---|---|---|---|
| Beats buy-and-hold after costs | Sharpe -2.62 vs -0.55 | required | FAIL |
| Beats every naive baseline after costs | best baseline Sharpe -0.26 | required | FAIL |
| Deflated Sharpe Ratio | 0.0000 over 493 trials | at least 0.5 | FAIL |

Primary strategy in validation, after costs: Sharpe -2.62, total
return -69.2%.

## Limits

- The edge over the base rate is small and lasts about one horizon.
- Validation is on JUP/USDT history only; behaviour in a market regime unlike
  the training window is unknown. Daily monitoring checks drift and calibration and
  rolls the model back if its live Brier score falls behind.
- The weekly retrain replaces this version. The card describes the version above.
