# Focused 15-minute forecasts

This is an offline comparison of next-close forecasts on the desktop branch.
The existing adaptive-1 range, standard alerts, watches and live recorder stay
unchanged. In **Forecast Studio**, choose **15m**. Use the coin scope above
the tables to check whether a reduction in false alerts costs a coin any hits.
The historical slider shows the score and conditional direction at a single
origin. No score in this panel represents a current forecast.

## Decision

Keep the current defaults and evaluate the focused score with per-coin
thresholds on new data. The exploratory follow-up caught 155 additional
significant moves with 39 fewer false alarms at the standard tier. With
watches included, it caught 72 more with 275 fewer false alarms. Both
years showed the same aggregate pattern, although JUP alone added 44
standard false alerts. Only standard recall had a positive 99% weekly
lower bound among those four gains. The reduction in false alarms is
uncertain and this follow-up used the same data that prompted it.

Across the three coins, the focused shared
threshold cut standard false alarms by 34.2% but caught 127 fewer moves.
Most of that reduction came from changing the cutoff. The old Surge score
with a shared cutoff already cut false alarms to 2,827. Adding the focused
score cut another 68 and recovered 95 hits relative to that control.
BTC standard hits fell from 707 to 133 against the original policy.

The direction models each added seven correct calls across 5,032 actual
breaks. The multiple-width model improved probability loss, but the
weekly interval still includes no gain. Filtering for confidence left
7,036 of the original 14,238 range alerts. The previous model tied the new
one on the same selected breaks. Further review needs new observations.

## Historical results

| Scope | Method | Alerts | Hits | False alerts | Missed | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| all | Old standard | 7969 | 3777 | 4192 | 15985 | 47.40% | 19.11% |
| all | Surge shared | 6382 | 3555 | 2827 | 16207 | 55.70% | 17.99% |
| all | Focused standard | 6409 | 3650 | 2759 | 16112 | 56.95% | 18.47% |
| all | Old watches | 26431 | 8547 | 17884 | 11215 | 32.34% | 43.25% |
| all | Blend shared | 12334 | 6128 | 6206 | 13634 | 49.68% | 31.01% |
| all | Focused watches | 12329 | 6150 | 6179 | 13612 | 49.88% | 31.12% |
| 2025 | Old standard | 6089 | 2961 | 3128 | 14709 | 48.63% | 16.76% |
| 2025 | Focused standard | 4766 | 2832 | 1934 | 14838 | 59.42% | 16.03% |
| 2025 | Old watches | 22383 | 7259 | 15124 | 10411 | 32.43% | 41.08% |
| 2025 | Focused watches | 9845 | 5062 | 4783 | 12608 | 51.42% | 28.65% |
| 2026 | Old standard | 1880 | 816 | 1064 | 1276 | 43.40% | 39.01% |
| 2026 | Focused standard | 1643 | 818 | 825 | 1274 | 49.79% | 39.10% |
| 2026 | Old watches | 4048 | 1288 | 2760 | 804 | 31.82% | 61.57% |
| 2026 | Focused watches | 2484 | 1088 | 1396 | 1004 | 43.80% | 52.01% |
| BTCUSDT | Old standard | 2462 | 707 | 1755 | 1071 | 28.72% | 39.76% |
| BTCUSDT | Focused standard | 258 | 133 | 125 | 1645 | 51.55% | 7.48% |
| BTCUSDT | Old watches | 8687 | 1255 | 7432 | 523 | 14.45% | 70.58% |
| BTCUSDT | Focused watches | 507 | 223 | 284 | 1555 | 43.98% | 12.54% |
| SOLUSDT | Old standard | 3174 | 1620 | 1554 | 5101 | 51.04% | 24.10% |
| SOLUSDT | Focused standard | 1910 | 1106 | 804 | 5615 | 57.91% | 16.46% |
| SOLUSDT | Old watches | 9025 | 3197 | 5828 | 3524 | 35.42% | 47.57% |
| SOLUSDT | Focused watches | 3444 | 1740 | 1704 | 4981 | 50.52% | 25.89% |
| JUPUSDT | Old standard | 2333 | 1450 | 883 | 9813 | 62.15% | 12.87% |
| JUPUSDT | Focused standard | 4241 | 2411 | 1830 | 8852 | 56.85% | 21.41% |
| JUPUSDT | Old watches | 8719 | 4095 | 4624 | 7168 | 46.97% | 36.36% |
| JUPUSDT | Focused watches | 8378 | 4187 | 4191 | 7076 | 49.98% | 37.17% |

### Per-coin follow-up

The shared cutoff moved alerts from BTC and SOL to JUP. That led to this exploratory replay on the same periods. Keep the earlier rule per coin, replacing only its probability score. Standard uses the 90th percentile from the prior two months. Watches also include scores above the 80th percentile of the previous 1,344 scores, with a 120-score minimum. Each watch total includes standard alerts.

| Scope | Tier | Caught, earlier → focused | False alarms, earlier → focused | Precision, earlier → focused | Recall, earlier → focused |
|---|---|---:|---:|---:|---:|
| all | Standard | 3777 → 3932 | 4192 → 4153 | 47.40% → 48.63% | 19.11% → 19.90% |
| all | Watches | 8547 → 8619 | 17884 → 17609 | 32.34% → 32.86% | 43.25% → 43.61% |
| BTCUSDT | Standard | 707 → 738 | 1755 → 1690 | 28.72% → 30.40% | 39.76% → 41.51% |
| BTCUSDT | Watches | 1255 → 1261 | 7432 → 7385 | 14.45% → 14.58% | 70.58% → 70.92% |
| SOLUSDT | Standard | 1620 → 1635 | 1554 → 1536 | 51.04% → 51.56% | 24.10% → 24.33% |
| SOLUSDT | Watches | 3197 → 3223 | 5828 → 5667 | 35.42% → 36.25% | 47.57% → 47.95% |
| JUPUSDT | Standard | 1450 → 1559 | 883 → 927 | 62.15% → 62.71% | 12.87% → 13.84% |
| JUPUSDT | Watches | 4095 → 4135 | 4624 → 4557 | 46.97% → 47.57% | 36.36% → 36.71% |
| 2025 | Standard | 2961 → 3082 | 3128 → 3092 | 48.63% → 49.92% | 16.76% → 17.44% |
| 2025 | Watches | 7259 → 7311 | 15124 → 14893 | 32.43% → 32.93% | 41.08% → 41.38% |
| 2026 | Standard | 816 → 850 | 1064 → 1061 | 43.40% → 44.48% | 39.01% → 40.63% |
| 2026 | Watches | 1288 → 1308 | 2760 → 2716 | 31.82% → 32.50% | 61.57% → 62.52% |

### Matched comparisons across all coins

| Model | Recall at 10% | Recall at 20% | False alerts at old standard hits | False alerts at old watch hits | Brier |
|---|---:|---:|---:|---:|---:|
| blend | 26.14% | 43.17% | 2971 | 10341 | 0.11372 |
| boost | 26.43% | 43.20% | 2898 | 10313 | 0.11356 |
| combined | 25.93% | 42.55% | 3085 | 10539 | 0.11453 |
| flow | 25.90% | 42.64% | 3083 | 10528 | 0.11449 |
| focus | 26.44% | 43.34% | 2885 | 10276 | 0.11345 |
| moves | 19.45% | 33.90% | 5165 | 15187 | 0.12389 |
| peers | 25.98% | 42.67% | 3061 | 10636 | 0.11446 |
| regime | 19.73% | 34.31% | 5082 | 15042 | 0.12353 |
| studio | 17.37% | 31.97% | 5781 | 17206 | 0.12569 |
| surge | 25.61% | 42.22% | 3076 | 10746 | 0.11474 |
| tree | 26.44% | 43.42% | 2877 | 10259 | 0.11351 |
| volatility | 26.02% | 42.59% | 3103 | 10622 | 0.11450 |

### Direction on unchanged range alerts

| Selection | Model | Alerts | Breaks | Accuracy on breaks | Joint rate | Brier |
|---|---|---:|---:|---:|---:|---:|
| standard | even | 14238 | 5032 | 50.00% | 17.67% | 0.25000 |
| standard | reverse | 14238 | 5032 | 51.85% | 18.32% | — |
| standard | pulse | 14238 | 5032 | 49.96% | 17.66% | 0.25065 |
| standard | move_side | 14238 | 5032 | 48.97% | 17.31% | 0.27496 |
| standard | surge_side | 14238 | 5032 | 49.76% | 17.59% | 0.25890 |
| standard | side | 14238 | 5032 | 52.44% | 18.53% | 0.25147 |
| standard | symmetric | 14238 | 5032 | 52.58% | 18.58% | 0.25142 |
| standard | multi | 14238 | 5032 | 52.58% | 18.58% | 0.24991 |
| confident | even | 7036 | 2561 | 50.00% | 18.20% | 0.25000 |
| confident | reverse | 7036 | 2561 | 51.00% | 18.56% | — |
| confident | pulse | 7036 | 2561 | 49.02% | 17.84% | 0.25096 |
| confident | move_side | 7036 | 2561 | 48.07% | 17.50% | 0.27938 |
| confident | surge_side | 7036 | 2561 | 50.45% | 18.36% | 0.25827 |
| confident | side | 7036 | 2561 | 53.30% | 19.40% | 0.25170 |
| confident | symmetric | 7036 | 2561 | 53.07% | 19.31% | 0.25240 |
| confident | multi | 7036 | 2561 | 53.30% | 19.40% | 0.24981 |

### Paired weekly checks

Gains are fractions. Brier reductions are in loss units.

| Selection | Model | Comparison | Gain | 99% lower bound |
|---|---|---|---:|---:|
| standard | focus | false_reduction | 0.34184 | 0.21807 |
| standard | focus | recall_gain | -0.00643 | -0.02702 |
| wide | focus | false_reduction | 0.65450 | 0.55411 |
| wide | focus | recall_gain | -0.12129 | -0.17725 |
| top10 | focus | vs_blend | 0.00304 | -0.00201 |
| top20 | focus | vs_blend | 0.00167 | -0.00414 |
| standard | symmetric | vs_side | 0.00139 | -0.00903 |
| standard | symmetric | vs_even_loss | -0.00142 | -0.00400 |
| standard | multi | vs_side | 0.00139 | -0.00862 |
| standard | multi | vs_even_loss | 0.00009 | -0.00163 |
| confident | symmetric | vs_side | -0.00234 | -0.01159 |
| confident | symmetric | vs_even_loss | -0.00240 | -0.00680 |
| confident | multi | vs_side | 0.00000 | -0.00976 |
| confident | multi | vs_even_loss | 0.00019 | -0.00301 |
| per_coin | focus | false_reduction | 0.009303435115 | -0.05332195489 |
| per_coin | focus | recall_gain | 0.007843335695 | 0.002985193106 |
| per_coin_wide | focus | false_reduction | 0.01537687318 | -0.0002362572655 |
| per_coin_wide | focus | recall_gain | 0.003643355936 | -0.002606411392 |

## What the comparison tests

A significant move is an absolute return of at least 0.5% over the next
15 minutes. A break means a close strictly outside adaptive-1. One can
happen without the other. Each row is a coin and candle, so simultaneous
moves can count more than once. Only the existing 117,786 matched BTC,
SOL and JUP forecasts are evaluated, January 2025 through February 13, 2026
UTC. These development periods have already been studied.

Each annual model learns from 2024 onwards. Training targets must be known
before November of the preceding year. The two months before January set
the thresholds. The partial 2026 test is much shorter than 2025. No locked
data or live calls are used. Models are frozen inside each fold.

The focused estimate averages the previous intrabar tree and a new binary
tree. The latter adds same-time-of-day activity, scaled tails, minute path
and trading activity, peer volatility and recent shock frequency.
For each tier, use the highest shared score cutoff that still catches at
least the previous number of positive examples in calibration, including
ties. This lets high-risk coins receive more alerts. The standard target
uses the original Surge-1 alerts. The wider target includes earlier
blend watches. These are alternative schedules, not mandatory additions
to the old alerts. Compare the old score at a shared cutoff to separate
the effects of thresholds and ranking.

A symmetric logistic model uses signed price, volume, peer and band
features and no intercept. A second model augments the training cases
with breaks at 35%, 65% and 125% of each edge's distance from the origin
close, alongside the actual edges. Relative weights are 0.18, 0.35 and
0.40, with 1.0 for actual breaks. Its probabilities are shrunk 25% toward
even odds. Only actual breaks count when evaluating either model.
The optional selective rule withholds forecasts below the median absolute
distance from 50% on past standard range alerts. This subset is chosen by
the multiple-width model and is shared by all comparators.

## Reading the diagnostics

Top 10% and 20% comparisons use the same volume per coin and year with
fractional tie credit. The matched-hit rows use the highest inclusive
cutoff reaching the incumbent hit count per year across coins. Ties can
increase hits. Both comparisons require hindsight. Neither can trigger an
alert. Brier is mean squared probability error, so lower is better.
Direction ties earn half credit. The joint rate counts a correct side
and an actual break per selected alert.

Paired one-sided 99% lower bounds use 10,000 resamples of 59 UTC weeks,
keeping simultaneous forecasts together. Positive false reduction means
fewer false alerts relative to the earlier count. Recall and accuracy gains
are absolute differences. Direction Brier improvement is relative to
constant 50% predictions. Bounds are exploratory and unadjusted for multiple
comparisons. Results on high-confidence cases cannot establish performance on
withheld alerts.

## Reproduce

From the desktop root with the pre-lock magnitude and breakout caches present,
run these commands in PowerShell.

```powershell
$env:PYTHONPATH = "$PWD\src"
.venv\Scripts\python.exe scripts/focus15_replay.py
.venv\Scripts\python.exe scripts/focus15_scores.py
.venv\Scripts\python.exe -m pytest tests/test_focus15.py
```

See [alert comparisons](../results/focus15/alerts.csv),
[direction comparisons](../results/focus15/direction.csv) and
[paired uncertainty](../results/focus15/paired.csv). The model directory
also contains frozen annual thresholds, direction coefficients and the
2026 tree. The ignored replay cache holds the individual predictions.
