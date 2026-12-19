# Wintrader prediction review · 19 December 2026

The desktop shortcut opens the newer site under
`C:/Users/Mustafa/.codex/worktrees/1b61/Project Wintrader2`. Paths below refer to
that copy. The desktop checkout has an older README and scheduler. Its MLflow
registry has four champions after the BTC 1h rollback. Those models are separate
from the site's Pulse reference and adaptive range cards.

## What the recorder shows

These are descriptive checks on already recorded calls. They do not select a
model. The comparison uses the same on-time, resolved calls for each baseline.
The sample starts Dec 14 and spans less than five days. Coins share market
shocks. A large row count can still represent very few market conditions.

| One-minute Pulse | Calls | Up calls | Unchanged closes | Correct | Always non-up | Correct on changed closes |
|---|---:|---:|---:|---:|---:|---:|
| BTC | 5,004 | 1,975 | 3 | 49.82% | 50.48% | 49.83% |
| SOL | 5,003 | 135 | 460 | 54.71% | 54.93% | 50.41% |
| JUP | 5,014 | 0 | 1,810 | 69.13% | 69.13% | 51.69% |

Pulse estimates the probability of a strictly positive close. Scoring an
unchanged close as non-up is consistent with that target. Interpreting non-up
as a fall would be misleading. Changed-close accuracy is diagnostic only,
since a future flat cannot be excluded at prediction time. Check probability
quality separately even if every probability is below 50%.

| Adaptive range | Inside | Below | Above | Distinct start times |
|---|---:|---:|---:|---:|
| 15m | 396/482 (82.2%) | 36 | 50 | 162 |
| 1h | 93/113 (82.3%) | 5 | 15 | 39 |
| 4h | 17/23 (73.9%) | 0 | 6 | 8 |

The range recorder starts Dec 17. The 4h result is too sparse to adjust the
model. The older replay in `results/range_history.csv` is stronger evidence.
Mean interval loss fell 4.94%, 3.61% and 2.51% respectively in development.
The separate November–December replay also improved, partly through wider
ranges. Some development rows had already been examined. Keep the locked
test untouched.

## Recommended sequence

1. Preserve the active site in a durable branch and verify a clean install
   can start it and read a copy of the ledger. The worktree's Git pointer
   led to missing metadata during review. Back up source and SQLite separately
   before repairing anything. Check that the scheduled task and shortcut show
   the same build ID, database path and last successful candle.
2. Give each forecast a scorecard with its target, model version, issue and
   expiry times, expected vs on-time vs settled counts, flat share, and
   paired baseline. Label historical and live evidence separately. Show
   whether historical percentages pool coins. The simple view reads pooled
   historical values and coin-specific live counts in `web/plain.py`.
3. For direction, benchmark Pulse against a trailing per-coin up rate and
   reversal. Score Brier loss, reliability and accuracy by coin and timeframe.
   Compare against the existing ±0.5% three-class forecast in `moves.py`
   on its own target. Report precision and recall for both tails. Never
   equate the middle class with exactly unchanged prices.
4. For the next experiment, pre-register one challenger to adaptive-1.
   Adjust lower and upper endpoints independently using trailing, already
   settled forecast errors. Fall back to adaptive-1 during warm-up. Evaluate
   with chronological replay, then freeze for prospective recording. Compare
   identical origins with both issuance delays in [0,10] seconds. Reuse
   `range_trial.loss` and resample entire weeks jointly across coins.
   Require lower interval loss with a positive lower confidence bound on
   improvement, stable per-coin coverage and no material worsening of either
   tail. Define tolerances, sample size and decision date before running.
5. Add a separate intraperiod risk view. In `results/loss_check.csv`, BTC
   1h finished below the lower endpoint 10.02% of the time but dipped below
   it 21.55% of the time. Treat a touch and a close as separate outcomes.
   Display historical frequencies first. Validate any personalized alert
   probability against a rolling touch-rate baseline before publishing it.

## Reproduce the snapshot

Open the active site's `data/pulse.sqlite` read-only. The cutoffs below fix
the last eligible origin or target in UTC. Later settlements can change counts.

```sql
SELECT pair, count(*) AS calls, sum(p > 0.5) AS up_calls,
       sum(outcome = price) AS flats,
       round(100*avg((p > 0.5) = (outcome > price)),2) AS accuracy,
       round(100*avg(outcome <= price),2) AS non_up_baseline,
       round(100*avg(CASE WHEN outcome != price THEN
           (p > 0.5) = (outcome > price) END),2) AS changed_accuracy
FROM calls
WHERE version='transition-1' AND horizon='1m' AND outcome IS NOT NULL
  AND issued-origin BETWEEN 0 AND 10
  AND origin BETWEEN unixepoch('2026-12-14') AND unixepoch('2026-12-19 11:17:00')
GROUP BY pair;

SELECT horizon, count(*), sum(outcome BETWEEN r.low AND r.high),
       sum(outcome < r.low), sum(outcome > r.high), count(DISTINCT origin)
FROM ranges r JOIN calls c USING(pair,horizon,origin)
WHERE r.version='adaptive-1' AND c.version='transition-1'
  AND outcome IS NOT NULL AND r.issued-origin BETWEEN 0 AND 10
  AND c.issued-origin BETWEEN 0 AND 10
  AND origin >= unixepoch('2026-12-17') AND target <= unixepoch('2026-12-19 11:15:00')
GROUP BY horizon;
```
