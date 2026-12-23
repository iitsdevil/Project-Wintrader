# Breakout direction and alert coverage

## Results

The wider tier increases coverage and false alarms. With the same 10% alert volume, the weekly lower bound for recall gain was positive for 1m, 5m and 15m moves and 15m range breaks. The direction model did not show a reliable improvement in probability loss over even odds on any interval. Keep the existing defaults and treat direction as experimental.

## Moves of at least 0.5%

| Interval | Events | Standard caught | With watches | Recall | Precision | Extra false alarms | Old score with watches caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1m | 10770 | 7391 | 9013 | 68.63% → 83.69% | 5.90% → 2.25% | 274574 | 8976 |
| 5m | 19940 | 6620 | 11714 | 33.20% → 58.75% | 27.33% → 15.08% | 48381 | 11523 |
| 15m | 19762 | 3777 | 8547 | 19.11% → 43.25% | 47.40% → 32.34% | 13692 | 8355 |
| 1h | 11617 | 1427 | 3881 | 12.28% → 33.41% | 67.06% → 56.48% | 2289 | 3794 |
| 4h | 4622 | 516 | 1333 | 11.16% → 28.84% | 79.75% → 74.93% | 315 | 1335 |

At equal alert volume, each arrow compares the incumbent with the blend. The last column gives probability loss over all observations.

| Interval | Recall at 10% | 99% lower bound on change | Recall at 20% | Brier |
|---|---:|---:|---:|---:|
| 1m | 75.95% → 76.50% | 0.115 pp | 87.10% → 87.37% | 0.005320 → 0.005299 |
| 5m | 42.08% → 42.59% | 0.027 pp | 60.64% → 61.77% | 0.045022 → 0.044741 |
| 15m | 25.61% → 26.14% | 0.169 pp | 42.22% → 43.17% | 0.114740 → 0.113717 |
| 1h | 16.48% → 16.91% | -0.323 pp | 29.84% → 30.88% | 0.195127 → 0.192258 |
| 4h | 12.46% → 13.00% | -0.658 pp | 24.17% → 24.77% | 0.201936 → 0.197865 |

## Closes outside adaptive-1

| Interval | Events | Standard caught | With watches | Recall | Precision | Extra false alarms | Old score with watches caught |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15m | 23950 | 5032 | 7806 | 21.01% → 32.59% | 35.34% → 32.70% | 6856 | 7549 |
| 1h | 5983 | 1417 | 2110 | 23.68% → 35.27% | 37.52% → 34.45% | 1655 | 2019 |
| 4h | 1507 | 414 | 538 | 27.47% → 35.70% | 31.58% → 30.69% | 318 | 518 |

At equal alert volume, each arrow compares the incumbent with the blend. The last column gives probability loss over all observations.

| Interval | Recall at 10% | 99% lower bound on change | Recall at 20% | Brier |
|---|---:|---:|---:|---:|
| 15m | 18.07% → 18.87% | 0.390 pp | 31.21% → 32.16% | 0.156417 → 0.155309 |
| 1h | 19.42% → 19.99% | -0.101 pp | 33.38% → 34.30% | 0.154254 → 0.153185 |
| 4h | 17.05% → 17.78% | -0.739 pp | 31.25% → 31.59% | 0.156944 → 0.155582 |

## Direction within standard range alerts

| Interval | Alerts | Breaks | Pulse | Moves-2 | Surge-1 | Reversal | Breakout direction | Correct break per alert | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15m | 14238 | 5032 | 49.96% | 48.97% | 49.76% | 51.85% | 52.44% | 18.53% | 0.25147 |
| 1h | 3777 | 1417 | 50.32% | 46.93% | 52.58% | 53.85% | 52.65% | 19.75% | 0.24837 |
| 4h | 1311 | 414 | 45.41% | 46.86% | 47.58% | 50.97% | 49.76% | 15.71% | 0.25203 |

## How to read the replay

Open `Preview Forecast Studio.cmd` from the desktop checkout. The historical
alert comparison follows the coin scope and candle interval. Its watch rule
always keeps the standard alerts, independently of the selective setting in
the earlier table. Select **Inspect a past prediction** to see the last 120
test candles for each coin. These are saved forecasts, with the outcome shown
separately. No change to the recorder, notification defaults or trading rules.

- A significant move is an absolute next-close return of at least 0.5%.
  A range break is a next close strictly above or below the existing adaptive-1
  limits. Wicks alone do not count. Each pair and horizon is scored separately.
  Totals count coin-candles, so the same market move can appear at several intervals.
- Train the pooled binary boosted trees on eligible observations from 2024
  onwards, with at most 420,000 training rows per fit. Use 90 rounds and 20
  leaves. Add within-candle minute volatility, extremes, final-minute changes,
  activity and UTC timing to the existing features. The blend averages the
  fitted probability with Surge-1 for moves or the existing breakout forecast
  for range breaks.
- Fit a separate standardized logistic regression per range interval on
  historical breaks only. Signed distance from the band center, recent returns,
  peer moves, flow and candle shape predict the probability of an upper break
  given a break. Multiply the blended outside probability by the upper and
  lower conditional probabilities to obtain the two unconditional tails.
  The remaining probability is inside. No directional call on 1m or 5m.
- Use the original matched 2025 and partial 2026 test rows for BTC, SOL and JUP.
  Each fit ends before November of the preceding year. The next two months
  set thresholds per pair. Drop targets crossing boundaries. Test through
  February 13, 2026 UTC. These development periods have been studied before.
  The locked period was excluded.
- Standard alerts exceed the prior calibration window’s 90th percentile.
  The watch tier also includes scores above the prior 80th percentile over
  14 days of observations, bounded to 120–4,032 scores, requiring at least 120.
  The current score is excluded. The control applies this same rule to the
  existing model alone. Equal-volume results use the top 10% and 20% within
  each coin and test year with fractional tie credit. These rankings require
  hindsight and cannot issue alerts.
- Compare the side forecast with Pulse, the upper share of the two tails of
  Moves-2 and Surge-1, reversal and even odds. Ties receive half credit.
  The primary direction assessment uses actual breaks within standard
  range alerts. The joint hit rate counts every selected candle in the
  denominator, including candles that stayed inside.
- Resample whole UTC weeks jointly across coins, 10,000 times. The one-sided
  99% lower bounds in `paired.csv` measure recall difference at 10% for the
  blend vs the incumbent, or conditional Brier reduction vs even odds for
  standard alerts. These are exploratory comparisons across multiple trials.

## Reproduce from the desktop root

Use the existing pre-lock cache built by `scripts/magnitude_replay.py`.
Run in PowerShell with the project environment.

```powershell
$env:PYTHONPATH = "$PWD\src"
.venv\Scripts\python.exe scripts/breakout_replay.py
.venv\Scripts\python.exe scripts/breakout_scores.py
.venv\Scripts\python.exe -m pytest tests/test_breakout.py
```

The replay checks outcomes and fold boundaries, reproduces the original
Surge-1 probabilities for directional comparisons and verifies the serialized
logistic coefficients against the fitted estimator. The scorer verifies
the original standard and matched 10% counts before publishing the sample.
See [alert results](../results/breakout/alerts.csv), [direction results](../results/breakout/direction.csv)
and [weekly comparisons](../results/breakout/paired.csv). Annual test predictions
stay in the ignored `reports/breakout` directory. The saved 2026 fits are for
offline reproduction.
