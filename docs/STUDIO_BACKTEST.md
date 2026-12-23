# Forecast Studio historical comparison

**Keep adaptive-1.** The new endpoint correction made intervals wider on average
while missing 1,168 more closes in 224,154 matched forecasts. The five-bin and
boundary-touch estimates also had larger probability errors than their rolling
references. Studio still uses Pulse for up versus non-up, so the directional
change is zero by construction.

## Ranges

Coverage is the fraction of next closes inside the interval. The target is 80%.
Interval loss is width plus ten times the distance of any miss, divided by
the origin price. Smaller is better. The last column is the relative increase
in loss for Studio compared with adaptive-1, with a paired 95% interval.

| Horizon | Forecasts | Original Pulse coverage | Adaptive-1 coverage | Studio coverage | Studio loss increase |
|---|---:|---:|---:|---:|---:|
| 15m | 170,784 | 79.60% | 79.65% | 79.14% | 0.93% [0.83%, 1.02%] |
| 1h | 42,696 | 79.31% | 79.72% | 79.14% | 0.84% [0.66%, 1.04%] |
| 4h | 10,674 | 80.21% | 79.29% | 78.86% | 0.79% [0.45%, 1.13%] |

Adaptive-1 had already reduced interval loss from the original Pulse ranges by
4.94%, 3.61% and 2.51%, respectively. Studio gave up part of that gain. Across
the three horizons Studio increased average width by 1.15%, 1.12% and 1.34%.
It lost to adaptive-1 on both interval loss and coverage in **all nine**
coin–horizon combinations. None passed the historical analogue of the
[prospective criteria](RESEARCH_LOG.md). [Range results by coin](../results/studio_history/range.csv).

## Direction and movement size

Studio uses the same Pulse probabilities and 50% cutoff for a strictly higher
close. Unchanged prices count as non-up. Both versions make identical binary calls.

| Horizon | Matched calls | Pulse and Studio | Always non-up | Difference vs always non-up |
|---|---:|---:|---:|---:|
| 1m | 2,561,760 | 52.32% | 52.73% | −0.41 pp |
| 5m | 512,352 | 50.63% | 50.95% | −0.31 pp |
| 15m | 170,784 | 51.10% | 50.50% | +0.60 pp |
| 1h | 42,696 | 51.24% | 49.82% | +1.42 pp |
| 4h | 10,674 | 51.10% | 49.52% | +1.57 pp |

[Direction results](../results/studio_history/direction.csv). Differences use
unrounded values. The horizons overlap and should not be treated as independent
samples or pooled into one headline accuracy.

Studio places returns in five bins. The inner threshold is the larger of
20 basis points and the 48-bar mean absolute return. The outer threshold is
twice that. Each forecast uses the previous 721 returns at today's thresholds.
The native reference uses the preceding 360 settled class labels, each formed
at its original thresholds, with half a count per class. The Brier loss sums
squared probability errors across classes. A positive loss increase is worse.

| Horizon | Studio top-class accuracy | Always middle | Brier loss increase vs reference |
|---|---:|---:|---:|
| 1m | 92.66% | 92.66% | 1.22% |
| 5m | 75.51% | 75.51% | 1.86% |
| 15m | 66.07% | 66.08% | 0.98% |
| 1h | 62.74% | 62.74% | 1.03% |
| 4h | 62.02% | 62.02% | 0.58% |

The middle bin ranked first on over 99.97% of calls at every horizon.
The 92.66% one-minute hit rate therefore says very little about detecting
large moves. [Native scores](../results/studio_history/five_bin.csv).

### Fixed thresholds for comparison with moves-2

The previous moves-2 forecast has three classes at ±0.5%. We kept moves-2
unchanged and counted Studio's 721 returns using those same three bins.
This control isolates the distribution estimator. It is a separate diagnostic
from the actual five-bin output. A positive accuracy change favors Studio.

| Horizon | moves-2 | Studio at fixed cutoffs | Change in percentage points | 95% interval for change |
|---|---:|---:|---:|---:|
| 1m | 99.3925% | 99.3925% | 0.0000 | [0, 0] |
| 5m | 94.1007% | 94.1003% | −0.0004 | [−0.0012, 0] |
| 15m | 82.4773% | 82.4878% | +0.0105 | [0, +0.0311] |
| 1h | 59.2608% | 59.3639% | +0.1031 | [−0.1097, +0.3183] |
| 4h | 42.4677% | 41.9524% | −0.5153 | [−1.4948, +0.4669] |

Every accuracy interval includes zero. Four-hour Brier loss fell just 0.04%
with a 95% improvement interval of −0.24% to +0.33%. It rose on the other
four horizons. [Fixed-target scores](../results/studio_history/fixed_control.csv).

## Intracandle touches

There was no previous Studio touch predictor. The comparison uses a rolling
rate of actual adaptive-1 boundary touches over the last 721 eligible forecasts,
requiring at least 60. Studio measures how often prior highs and lows reached
the same relative distance as today's adaptive-1 boundaries. Both predict a
touch at any point in the next candle, scored separately for each boundary.

| Horizon | Touched low | Touched high | Lower Brier loss increase | Upper Brier loss increase |
|---|---:|---:|---:|---:|
| 15m | 20.21% | 19.71% | 5.60% | 6.37% |
| 1h | 20.87% | 20.98% | 4.26% | 4.47% |
| 4h | 22.33% | 20.75% | 3.15% | 2.27% |

The rolling rate won in all 18 coin–horizon–side comparisons.
[Touch scores](../results/studio_history/touch.csv).

## Reproduction and limits

Run from the desktop repository in PowerShell.

```powershell
$env:PYTHONPATH = "$PWD\src"
.venv\Scripts\python.exe -B scripts/studio_history.py
.venv\Scripts\python.exe -m pytest tests/test_studio_history.py
```

- Local Binance spot archives, BTCUSDT, SOLUSDT and JUPUSDT. Complete UTC
  minute bars from January 2024 for warm-up. Test origins start July 1, 2024.
  The last target is the close of February 13, 2026 UTC. No subsequent bar
  enters the replay. The evaluation covers 593 days and 3,298,266 asset,
  horizon and origin combinations.
- The replay assumes observations are available at the close. Corrections
  use 60–240 settled positive-width intervals per coin and horizon. The
  original ledger's live start date is replaced by the historical warm-up.
  Historical archives cannot reproduce delays or revisions.
- Confidence intervals use 10,000 paired resamples of Monday UTC weeks
  including the partial final week. Each draw retains all coins together.
  They are descriptive and unadjusted for multiple comparisons. CSV gain
  is one minus the new loss divided by the comparator loss. Positive gain
  is better. Hit rates and gains in CSV files are fractions.
- These previously researched data are development evidence. The locked
  holdout, prospective evaluation, trading rules and model settings are
  unchanged. No trading returns or after-cost edge are inferred.
