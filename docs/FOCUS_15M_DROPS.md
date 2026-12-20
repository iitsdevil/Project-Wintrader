# Why the BTC and SOL drops went undetected

**Keep the live settings and both desktop trials unchanged.** The best
historical result came from a watch that checks all three coins after
one minute. It caught 67 more moves with 94 fewer false alarms than
capped Range in aggregate. Its advantage is uncertain. It would have
needed permission to spend a false-alarm allowance the December trial
had not yet earned.

## December 20, 2026 at 03:00 UTC

Both forecasts arrived 5.58 seconds after the close. Each had 60 valid
depth snapshots. Replaying the saved candles and trade summaries
reproduced the scores and thresholds of all three detectors for the
first 50 common slots, 150 coin observations in total. Both prices first
touched 0.5% in the minute ending at 03:04. The direction-free target
is the absolute change at 03:15, so detecting a decline means the
detector identified a significant move before a decline. It does not
mean it forecast the sign.

| Coin | Start → close | Change | Focus | Range | Pressure | Lowest applicable cutoffs, Focus / Range and Pressure |
|---|---|---:|---:|---:|---:|---:|
| BTC | 46,670.94 → 46,352.20 | −0.683% | 3.77% | 3.90% | 3.83% | 14.35% / 14.51% |
| SOL | 59.55 → 59.14 | −0.688% | 5.23% | 5.53% | 5.46% | 22.30% / 22.61% |

The lowest cutoff is the minimum of the standard and rolling watch limits.
Scores are displayed on a percentage scale. Pressure is uncalibrated.

1. **Shared dependence on recent volatility.** The preceding 15 minutes
   fell 0.115% for BTC and 0.184% for SOL. The previous hour's realized
   volatility was the largest downward contribution in every component
   tree for both coins. Range averages its own classifier with Focus,
   and Pressure adjusts Range, so a low initial score affects all three.
2. **Order flow offered mixed evidence.** BTC had about $277k of
   aggressive sells versus $42k of buys, but displayed depth leaned
   toward bids. The score adjustment penalized that disagreement.
   SOL's trades leaned toward buying and its book was nearly balanced.
   Both adjustments reduced risk slightly. These features explain the
   model responses, not the cause of the price drops.
3. **Pressure had a hard ceiling.** Even maximum agreement at both book
   depths with fully one-sided trade flow adds only 1.225 to log odds.
   The resulting upper bounds were 12.14% and 16.61%, below both
   thresholds. The original misses happened before the budget check.
4. **Simple threshold cuts were costly.** Fixed per-coin limits low
   enough to admit both events would also have proposed alerts on
   25 quiet BTC/SOL observations for Focus, 22 for Range and 25 for
   Pressure among 98 quiet observations, before any additional gate.

The first minute saw declines of 0.112% for BTC and 0.168% for SOL.
All three coins, including JUP, moved down by more than their own
prior-hour 90th percentile of absolute one-minute changes. By 03:03
BTC and SOL were still down only 0.150% and 0.185%. The new three-coin
rule would have proposed watches at the 03:01 close, up to three
minutes before the first minute close past 0.5%. It also proposed
seven false alarms across the 150 observations, including three for
JUP. **With the strict cap, it issued neither watch in replay.** Range
made zero false calls in this sample, so there was no allowance to use.
The other proposals also missed both events. This is a retrospective
diagnosis of two correlated observations, with no new prospective calls.

[Recorded cases](../results/drop-review/cases.csv) ·
[Scores and thresholds](../results/drop-review/case_scores.csv) ·
[Tree contributions in log odds](../results/drop-review/effects.csv) ·
[Trial replay](../results/drop-review/diagnostic.csv)

## Matched historical backtest

The 117,786 coin intervals include 19,762 significant moves, of which
10,066 were drops. Each table counts one decision per coin and interval.
Watches include standard alerts. The first-minute rechecks have up to
14 minutes remaining. Their target is still the original quarter-hour
close. Price highs and lows exclude coins that touched either 0.5%
boundary before a recheck. Execution latency after the close is untested.

| Method | Standard hits | Drop hits | False alarms |
|---|---:|---:|---:|
| Surge-1 | 3,777 | 1,907 | 4,192 |
| Focus | 3,932 | 1,988 | 4,153 |
| Range | 3,934 | 2,001 | 4,064 |
| Cross-coin flow at origin | 3,871 | 1,963 | 4,031 |
| Minute-one classifier | 3,891 | 1,988 | 3,976 |
| Minute-one classifier with two-coin filter | 3,865 | 1,978 | 4,034 |

None of these new standard rules improved aggregate capture. For BTC
alone, the minute-one classifier caught 383 drops versus 371 for Range
with 1,649 versus 1,665 false alarms. It lost one SOL drop and 24 JUP
drops, so the pooled result does not support changing standard alerts.

| Inclusive watches | Hits | Drop hits | False alarms | Hits first flagged at minute one |
|---|---:|---:|---:|---:|
| Previous blend | 8,547 | 4,379 | 17,884 | 0 |
| Focus | 8,619 | 4,398 | 17,609 | 0 |
| Range | 8,655 | 4,418 | 17,486 | 0 |
| Cross-coin flow | 8,599 | 4,391 | 17,418 | 0 |
| Minute-one classifier | 8,347 | 4,266 | 16,426 | 340 |
| Two-coin filter | 8,468 | 4,346 | 16,731 | 463 |
| Smoothed threshold alone | 8,343 | 4,258 | 16,020 | 0 |
| **Smoothed threshold and three-coin recheck** | **8,722** | **4,481** | **17,392** | **506** |
| Same rule with daily reset | 8,148 | 4,153 | 15,473 | 170 |

The three-coin rule keeps every existing Range standard alert. Its
full-length watches use the geometric mean of the trailing 14- and
56-day P80 Range scores. One minute later, a new watch can qualify if
all three coins move in the same direction beyond their own recent
P90. The rule recovered 704 moves and lost 637 previously caught
moves. It generated 1,952 false alarms at the later check while
eliminating enough earlier false alarms to reduce the overall count.

| Three-coin rule vs Range | Change in hits | Change in drop hits | Change in false alarms |
|---|---:|---:|---:|
| BTC | +6 | +1 | −34 |
| SOL | +21 | +27 | −27 |
| JUP | +40 | +35 | −33 |
| Total | +67 | +63 | −94 |

Among 771 intervals with simultaneous BTC and SOL declines of at least
0.5%, the new rule captured both 503 times versus 491 for Range and
488 for Focus. It missed both 173 times versus 182 for Range. JUP
accounts for more than half of the total drop gain. BTC alone lost
four drop hits in 2025 and gained five in early 2026.

**The time scale matters.** Cumulative false alerts never exceeded
Range within a coin and fold, but the new rule increased the joint
daily count on 215 of 409 UTC dates. Enforcing a separate allowance
each day prevented all daily increases at the cost of 507 fewer hits
and 265 fewer drop hits than Range. An operational requirement of
no additional false alarms on any day favors retaining Range.

Recall rose from 43.80% to 44.14% and drop recall from 43.89% to
44.52%. The one-sided 99% lower bounds for those changes are −1.18
and −1.07 percentage points, using 10,000 paired resamples of 59 UTC
weeks. These are exploratory bounds on reused data. No evidence here
supports automatic promotion. A separate prospective comparison could
test the watch rule and measure real recheck delays without altering
the existing 56-day trials.

## Protocol and reproduction

- Use the original 2025 and partial 2026 evaluation rows. Fit strictly
  before November 1 of the prior year, calibrate on November–December
  and require each target to remain inside its split. End before
  February 14, 2026. Verify reconstructed Focus and Range scores and
  capped Range decisions against their archived rows.
- Cross adds signed taker volume and peer movement over 1, 3, 15 and
  60 minutes. Blend equally with Range. The two classifier rechecks
  retain initial proposals above 105% of the Range limit and allocate
  remaining calibration false counts to rechecks. The three-coin
  rule is a separate watch-only follow-up.
- Apply the existing two-slot settlement delay. Extra alerts spend
  savings from skipped Range false alarms for the same coin and tier.
  The daily control resets at midnight UTC. All proposal rows are
  diagnostic and exclude this constraint. Compare Pressure only on
  recorded trial inputs. The pre-lock candles lack matching depth.
- The December diagnostic uses the first 50 shared origins through
  10:30 UTC on December 20. The longer rolling threshold uses available
  history, with a 120-score minimum. Reproducing this diagnostic requires
  the original minute cache before its history rolls off. The scripts
  read the ledger in read-only mode and write separate offline results.

Run in the desktop project with the original pre-lock caches.

```powershell
$env:PYTHONPATH = "$PWD\src"
& .venv\Scripts\python.exe -B scripts/drop_replay.py
& .venv\Scripts\python.exe -B scripts/drop_scores.py
& .venv\Scripts\python.exe -B scripts/drop_audit.py
```

[Full historical results](../results/drop-review/historical.csv) ·
[Simultaneous drops and daily false alarms](../results/drop-review/shared_drops.csv) ·
[Weekly bounds](../results/drop-review/weekly.csv)
