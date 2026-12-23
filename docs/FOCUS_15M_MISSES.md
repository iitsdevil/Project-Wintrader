# Two missed 15-minute moves

**Recommendation.** Test the capped range score for watches alongside the
current detector on new data after the frozen trial. Keep the standard
thresholds and the running trial unchanged. Full-length watches gained
36 hits and avoided 123 false alerts in historical replay, with no loss
of hits in any coin-year. The gain is small and uncertain. None of the
tested variants recovered either December case.

## What happened on December 19, 2026

Both are upward moves measured between closes, with 0.5% as the minimum
absolute change. In the first 11 settled UTC slots across three coins
there were 33 outcomes, including these two moves. All ten recorded
policies stayed silent on both moves. Issuance was within the ten-second
deadline. Rebuilding both model components from data through each
origin reproduced the recorded scores and rolling watch limits.

| UTC interval | Coin | Start → end | Move | Delay | Score | Standard | Watch | First minute close past 0.5% |
|---|---|---|---:|---:|---:|---:|---:|---|
| 21:00–21:15 | SOL | 59.90 → 60.22 | +0.534% | 6.02 s | 2.20% | 34.17% | 22.91% | 21:09 |
| 21:30–21:45 | JUP | 0.2012 → 0.2024 | +0.596% | 4.64 s | 9.11% | 42.83% | 32.62% | 21:44 |

- SOL's preceding interval fell 0.05% and spanned 0.20%. Low 60- and
  30-minute realized volatility were the largest negative contributions
  in both trees. In the focused component they reduced raw log odds by
  0.60 and 0.56 respectively.
- JUP's prior interval fell 0.30% and spanned 0.35%. The mean absolute
  change over 48 bars, time of day and recent volatility suppressed
  its scores. Feature contributions describe model behavior and cannot
  explain what caused the market moves.
- Both scores were far below even watch levels. Setting fixed per-coin
  cutoffs just low enough to catch these cases would have flagged **10 of
  10 quiet SOL windows and 6 of 10 quiet JUP windows**. The focused
  detector had zero false alarms in the sample. With a strict running
  cap, no extra alert was yet available on either coin.
- Replaying the new range score gave SOL 2.40% against a 23.32% watch
  cutoff and JUP 8.98% against 29.55%. Even five minutes later, the
  separate checkpoint scores of 7.08% and 10.97% fell below watch
  cutoffs of 27.05% and 34.54%. The cases are diagnostic only.

See [recorded events](../results/focus15-review/misses.csv),
[tree contributions](../results/focus15-review/contributions.csv)
and [retrospective scores](../results/focus15-review/counterfactual.csv).
The intercept is each tree's expected raw output. Contributions are in
log odds before the two probabilities are averaged.

## Matched historical replay

The 117,786 observations include 19,762 moves and 98,024 quiet windows.
Each tier stands alone. Watches include standard alerts. A false alarm is
an alert followed by an absolute close-to-close change below 0.5%.

| Full 15-minute method | Hits | False alarms | Recall | Precision |
|---|---:|---:|---:|---:|
| Moves-2 standard | 2,472 | 4,565 | 12.51% | 35.13% |
| Surge-1 standard | 3,777 | 4,192 | 19.11% | 47.40% |
| Previous blend standard | 3,949 | 4,259 | 19.98% | 48.11% |
| Intrabar standard | 4,015 | 4,263 | 20.32% | 48.50% |
| Current focused standard | 3,932 | 4,153 | 19.90% | 48.63% |
| Capped range standard | 3,934 | 4,064 | 19.91% | 49.19% |
| Capped proxy standard | 3,942 | 4,071 | 19.95% | 49.20% |
| Previous blend watches | 8,547 | 17,884 | 43.25% | 32.34% |
| Current focused watches | 8,619 | 17,609 | 43.61% | 32.86% |
| **Capped range watches** | **8,655** | **17,486** | **43.80%** | **33.11%** |
| Capped proxy watches | 8,628 | 17,505 | 43.66% | 33.02% |
| Proxy with feedback, watches | 8,675 | 14,214 | 43.90% | 37.90% |

Capped range watches recovered 292 misses and lost 256 previously caught
moves. Accuracy rose from 75.59% to 75.72%. The 2025 gain was 34 hits
and the partial 2026 gain was two. The paired one-sided 99% lower bound
for recall change was −0.13 percentage points across 59 weeks, so the
observed +0.18 points could be noise. The lower bound for the reduction
in false-positive rate was +0.007 points. These exploratory bounds
do not adjust for trying many models.

| Capped range watches vs focused | Additional hits | Change in false alarms |
|---|---:|---:|
| BTC | +3 | −46 |
| SOL | +9 | −9 |
| JUP | +24 | −68 |

The proxy with feedback saved 3,395 false alerts but lost 72 BTC hits
and 12 JUP hits while gaining 140 SOL hits. It caught 104 low-score
moves versus 234 for focused watches. The capped standard proxy lost
12 hits in early 2026 and 20 JUP hits across both years. Uncapped range
watches gained 61 hits with 31 fewer false alarms overall, without a
per-coin guarantee. These trade-offs favor the capped range watches for
fresh testing.

## Remaining weakness and shorter warnings

In 54,605 windows where the current score was below 10%, 1,920
significant moves occurred. Capped range watches caught 244 with 4,086
false alerts versus 234 with 4,121 for current watches. Of 885 such SOL
moves they caught five, up from three. Both caught zero of 370 for JUP.
The aggregate improvement leaves much of this problem unsolved.

A separate experiment checked the original target after five minutes.
It excluded any interval that already touched 0.5% in either direction,
using highs and lows. Only ten minutes remained until the target close.

| Watches | Hits at origin | Additional hits at minute five | Total hits | False alarms |
|---|---:|---:|---:|---:|
| Current focused | 8,619 | 0 | 8,619 | 17,609 |
| Stricter initial alerts with broad recheck | 7,521 | 752 | 8,273 | 15,758 |
| Range alerts with selective recheck | 8,636 | 38 | 8,674 | 17,532 |

The selective version rechecks only focused scores below 10%. Its total
gain was 55 hits with 77 fewer false alarms. Within that low-score subset
it caught 273 moves with 4,184 false alarms, **63 extra false alarms**
versus focused watches. It caught 16 low-score SOL moves and zero for
JUP. Spending the allowance at minute five also changes which subsequent
initial alerts can be issued. The range-only model remains preferable
for a full 15-minute warning. Future work could test timestamped trade
imbalance and order-book depth recorded before the forecast, with a
separate false-alarm limit in quiet windows. The current candles cannot
establish whether these inputs would help.

## Protocol and reproduction

- Use 2024 onward for training, ending strictly before November 1 of
  the year preceding each test. Calibrate on the next two months.
  Score 2025 and January 1 through February 13, 2026 with each target
  strictly inside its split. Verify archived focused scores, events
  and decisions row by row. The protected period and live installation
  are outside the replay.
- Both new scores average the original focused score with a pooled
  LightGBM classifier using minute ranges, volume bursts, other coins
  and local session clocks. The range classifier predicts the 0.5% event.
  The proxy predicts a 0.3% event to help rank observations. Its blend
  is a ranking score and should not be read as a probability of 0.5%.
- Set new standard thresholds by the focused calibration false count
  per coin. Use the preceding 1,344 scores for rolling P80 watches.
  Feedback variants adjust fixed calibration levels with the available
  savings. The [research log](RESEARCH_LOG.md) records all 18 comparisons.
- Each constrained policy starts at zero per coin, test year and tier.
  A skipped baseline false alert earns one extra alert. Reserve the unit
  immediately, refund a hit and process savings two origins after the
  original decision. Verify every cumulative count. Standard alerts must
  also qualify under the inclusive watch constraint. The limit applies
  from each reset, so a particular day or subgroup can still have more
  false alarms. It assumes available and correctly settled outcomes.
- Compare [full forecasts](../results/focus15-review/policies.csv),
  [shorter warnings](../results/focus15-review/checkpoint.csv) and
  [weekly bounds](../results/focus15-review/weekly.csv).
  [Matched false-count rankings](../results/focus15-review/hindsight.csv)
  use realized negatives per coin-year and fractional ties. They describe
  ranking potential only. No test labels set the operating thresholds.

Run from the desktop project with the existing pre-lock caches. The
last command additionally needs the original forward ledger and minute
cache while it still covers these events and the watch warm-up.
The CSV summaries preserve the findings after the cache rolls forward.

```powershell
$env:PYTHONPATH = "$PWD\src"
& .venv\Scripts\python.exe -B scripts/focus15_review.py
& .venv\Scripts\python.exe -B scripts/focus15_review_scores.py
& .venv\Scripts\python.exe -B scripts/focus15_misses.py
```
