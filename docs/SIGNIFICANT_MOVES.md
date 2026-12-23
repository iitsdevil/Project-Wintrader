# Significant moves · desktop research

**Keep adaptive-1 for the price range and Surge-1 for fixed-size movement
comparisons.** The strongest new result is a separate forecast of the probability
that the next close will finish outside the existing range. It improved on
both reference probabilities for all three range horizons in both test periods.
It cannot tell which side will break. No new trading or production rule is enabled.

Open **Preview Forecast Studio.cmd**, then **Significant moves**. Switch the
horizon, scope and alert threshold to inspect errors. The evidence panel has
its own fixed dates. The example slider shows the final 120 test origins per
coin and horizon, with the absolute return revealed alongside the probabilities.
The order book panel uses a separate December sample.

## A close outside adaptive-1

A breach means a strictly lower close than the published lower endpoint or
a strictly higher close than the upper endpoint. Touches that reverse before
the close do not count. Adaptive-1 continues to supply both endpoints.
The new binary classifier uses price, trade flow, volatility, clock,
compression and synchronized peer features. Its target is the next breach.

| Horizon | Breaches / calls | Rolling Brier | Constant 20% | New Brier | Loss reduction vs rolling | vs constant |
|---|---:|---:|---:|---:|---:|---:|
| 15m | 23,950 / 117,786 | .16291 | .16200 | .15642 | 3.99% | 3.45% |
| 1h | 5,983 / 29,442 | .16246 | .16193 | .15425 | 5.05% | 4.74% |
| 4h | 1,507 / 7,356 | .16373 | .16292 | .15694 | 4.15% | 3.67% |

Brier loss is the mean squared error of event probabilities, lower is better.
The one-sided 99% weekly bootstrap lower bounds on relative improvement vs
the rolling rate were 3.58%, 4.23% and 2.19%. All three met the analogous
research screen against the rolling rate. These are exploratory comparisons
on previously researched data. A new prospective test is needed before use.

| Horizon | Standard precision / recall | Selective precision / recall | Selective hits / false alerts |
|---|---:|---:|---:|
| 15m | 35.34% / 21.01% | 42.70% / 7.72% | 1,848 / 2,480 |
| 1h | 37.52% / 23.68% | 45.41% / 9.83% | 588 / 707 |
| 4h | 31.58% / 27.47% | 36.63% / 9.82% | 148 / 256 |

At 1h the unconditional breach rate was 20.32%. Selectivity increased
precision, but 5,395 of 5,983 breaches were missed. A low score is no
assurance the range will hold. See [probabilities](../results/magnitude/breach_scores.csv),
[alert counts](../results/magnitude/breach_alerts.csv),
[years](../results/magnitude/breach_years.csv) and [regimes](../results/magnitude/breach_regimes.csv).

## Absolute return of at least 0.5%

This target uses the same inclusive ±50 bp thresholds as moves-2 and surge-1.
Combine their up and down probabilities. Studio frequency reuses its 721
past returns at this fixed threshold. Up versus down is a separate question.

The table gives relative Brier improvement against Surge-1 in percent.
Negative entries mean larger errors. All competitors see the same scored candles.

| Approach | 1m | 5m | 15m | 1h | 4h |
|---|---:|---:|---:|---:|---:|
| Moves-2 | −8.50 | −8.16 | −7.97 | −6.38 | −4.87 |
| Studio frequency | −9.81 | −10.80 | −9.54 | −7.68 | −5.20 |
| Conditional regime frequency | −8.53 | −7.93 | −7.66 | −6.07 | −4.78 |
| Binary volatility | −0.57 | −0.25 | +0.21 | +0.86 | +0.16 |
| Volatility and trade flow | −0.93 | −0.20 | +0.22 | +0.89 | +0.13 |
| Volatility and peers | −0.46 | −0.25 | +0.25 | +0.76 | +0.14 |
| Combined with compression | −0.74 | −0.15 | +0.19 | +0.84 | +0.18 |

None cleared the 2% minimum. On 1h the flow model's selective alerts hit
545 of 732 times (74.45% precision), catching 4.69% of events. Surge-1 hit
634 of 885 (71.64%), catching 5.46%. At an equal retrospective budget of
2,940 alerts, flow found 1,920 events and Surge found 1,915. The gain at
that budget is five events, or 0.17 percentage points of precision.

At 15m, volatility found 5,142 events vs 5,061 for Surge at 11,775 alerts.
At 1m and 5m Surge led at the equal budget. In 1h expanding volatility the
flow model's standard alerts caught 20.99% of events vs 23.15% for Surge.
Flow's Brier loss improved in quiet, normal and expanding regimes, but
worsened in trending conditions. View [all models](../results/magnitude/event_scores.csv),
[policies](../results/magnitude/event_alerts.csv), [regimes](../results/magnitude/event_regimes.csv)
and [yearly checks](../results/magnitude/event_years.csv).

### Cross-asset ranking and liquidity

Rank each coin by its predicted chance of a large absolute move. At 1h the
volatility model picked the largest mover 60.70% of the time vs 60.18% for
Surge. At 1m Surge led with 54.52%. No consistent winner emerged.
Ties split credit and every origin requires all three coins. This measures
magnitude ranking, not which coin appreciates most. [Ranking results](../results/magnitude/ranking.csv).

The trade-flow features use actual taker volume plus liquidity proxies.
A separate [spot order-book test](../results/magnitude/depth.csv) used the
December 14–19, 2026 desktop SQLite snapshot. It paired timely archived calls
with a book received strictly before the origin and no more than 60 seconds
old. Extreme spread or absolute imbalance increased Surge odds by 1.5×.
The overlay worsened Brier loss on 1m through 1h. It improved 4h from .16533
to .16134 on only 55 observations. The sample is too short to recommend it.

## Reproduction

From the desktop branch in PowerShell with the project environment installed

```powershell
$env:PYTHONPATH = "$PWD\src"
.venv\Scripts\python.exe -B scripts/magnitude_replay.py
.venv\Scripts\python.exe -B scripts/magnitude_scores.py
.venv\Scripts\python.exe -B scripts/export_breakout.py
.venv\Scripts\python.exe -B scripts/magnitude_examples.py
.venv\Scripts\python.exe -B scripts/check_magnitude.py
.venv\Scripts\python.exe -m pytest tests/test_significant.py
```

- The main replay uses local BTC, SOL and JUP Binance spot minutes. Two
  forward tests begin January 1, 2025 and January 1, 2026. Targets must
  precede the next year and the February 14, 2026 lock. Exclude candles
  that cross the split. The 2,274,828 coin–horizon observations overlap.
  They are not independent samples. Assume complete bars available at close.
- The new pooled binary models use inputs starting January 2024. Training
  ends before November of the preceding year. Cap training at 420,000 rows
  using the fold year as seed, with 48 boosting rounds and 12 leaves.
  November–December set per-coin alert thresholds. Rebuild Surge for 2025
  with its original longer history and use the archived 2026 model for 2026.
  All 30 Surge counts, event totals and Brier scores match the archived
  results to published precision. Regime and frequency references update
  only with settled labels. The regime rule shrinks a state's trailing
  360-candle frequency toward the overall rate with 40 pseudo-observations.
- Standard and selective alerts exceed calibration percentiles 90 and 97.5.
  Realized alert coverage varies. Equal-budget analysis selects the top 10%
  rounded down per coin and year. It allocates tied scores fractionally
  and cannot be implemented at issue time. Average precision summarizes
  precision over recall thresholds. Weekly resampling uses 10,000 joint
  draws across assets, without adjustment for multiple comparisons.
- [Frozen research models](../results/magnitude/models) are the 2026
  range-break fits. Use `wintrader.significant.predict_breakout` with a map
  of the three USDT pairs to UTC close-indexed frames (high, low, close,
  volume, buy, quote), horizon and aligned 2026 origin. It requires 722
  synchronized closed bars. It reads local files and returns probabilities
  and flags only. The installed app, recorder and active price bands are unchanged.
  No portfolio returns, costs or execution quality were tested.
