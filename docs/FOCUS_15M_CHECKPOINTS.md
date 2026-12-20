# Can later warnings catch more 15-minute moves?

**Keep the four desktop trackers running unchanged.** The best historical
result came from adjusting watch thresholds using earlier false alarms
and checking again after one, two and three minutes. This rule merits a
separate prospective test. The recorded four-way comparison is too small
to establish an advantage and showed one fewer hit for this rule.

## Development results

The target is an absolute close-to-close move of at least 0.5% in a fixed
15-minute interval. A drop hit is an alert before a negative outcome and
makes no claim about predicted direction. Every row includes watches.
Each coin and start time counts once, at the earliest accepted warning.
The synchronized baseline includes its actual or replayed minute-one calls.

| Detector | Caught | Missed | False alarms | Accuracy | Recall |
|---|---:|---:|---:|---:|---:|
| Focus | 8,619 | 11,143 | 17,609 | 75.59% | 43.61% |
| Range | 8,655 | 11,107 | 17,486 | 75.72% | 43.80% |
| Synchronized | 8,722 | 11,040 | 17,392 | 75.86% | 44.14% |
| Stronger price confirmation | 8,881 | 10,881 | 17,215 | 76.15% | 44.94% |
| Adaptive threshold | 9,016 | 10,746 | 16,140 | 77.17% | 45.62% |
| Adaptive with unanimous initial alerts | 8,967 | 10,795 | 17,366 | 76.09% | 45.37% |

Relative to Synchronized, the adaptive threshold recovered 1,046 events
and lost 752. It caught 220 additional drops. Precision increased from
33.40% to 35.84%. It gained 241 hits in 2025 and 53 in early 2026.
Its 294 net additional hits came with 1,252 fewer false alarms, of which
1,203 were on BTC. JUP still missed 62.2% of moves.

| Coin | Synchronized caught / false | Adaptive caught / false | Adaptive missed | Change in hits | Change in false alarms |
|---|---:|---:|---:|---:|---:|
| BTC | 1,270 / 7,305 | 1,328 / 6,102 | 450 | +58 | −1,203 |
| SOL | 3,253 / 5,631 | 3,434 / 5,603 | 3,287 | +181 | −28 |
| JUP | 4,199 / 4,456 | 4,254 / 4,435 | 7,009 | +55 | −21 |

**Lead time matters.** Synchronized caught 8,216 moves at the initial
decision and 506 at minute one. The adaptive rule caught 7,075 at
issuance, 624 at minute one, 793 at minute two and 524 at minute three.
These checks leave at most 15, 14, 13 and 12 minutes respectively.
They produced 11,179, 1,453, 2,270 and 1,238 false alarms. These figures
assume decisions at candle close and exclude processing and delivery time.

**Cumulative protection has limits.** For each coin in each fold, cumulative
false alarms never exceeded any available inclusive reference at any
prefix. Against Synchronized, the adaptive rule had more false alarms
on 140 of 409 UTC dates, fewer on 242 and the same count on 27.
Resetting balances daily avoided every daily increase but cost 2,127
hits relative to Synchronized. No daily-reset rule improved total capture.

## All 18 comparisons

Every cell is **caught / false alarms**. The full replay contains 117,786
coin intervals and 19,762 significant moves. The 32-day subset contains
9,216 intervals and 1,497 moves. The recorded comparison uses the first
40 common quarters from 11:15 through the 21:15 UTC close on December 20,
2026, giving 120 intervals and 17 moves. It uses the actual four detector
decisions. Candidate results are retrospective simulations. Dashes mean
required inputs were unavailable for that window.

| Method | Full | 32-day subset | Recorded |
|---|---:|---:|---:|
| Focus | 8,619 / 17,609 | 653 / 1,296 | 3 / 21 |
| Range | 8,655 / 17,486 | 652 / 1,286 | 3 / 20 |
| Pressure | — | — | 3 / 20 |
| Synchronized | 8,722 / 17,392 | 660 / 1,320 | 3 / 17 |
| 15 seconds | — | 648 / 1,270 | 3 / 17 |
| 30 seconds | — | 645 / 1,270 | 3 / 17 |
| Both early checks | — | 646 / 1,270 | 3 / 17 |
| Minute two | 8,287 / 16,612 | 615 / 1,174 | 2 / 16 |
| Minute three | 8,148 / 16,308 | 583 / 1,148 | 2 / 15 |
| Both later checks | 8,034 / 15,640 | 581 / 1,116 | 2 / 15 |
| BTC specialist | 8,709 / 16,918 | 647 / 1,219 | 3 / 17 |
| JUP specialist | 8,194 / 16,839 | 606 / 1,195 | 2 / 17 |
| Specialists and pooled SOL | 8,037 / 15,806 | 597 / 1,111 | 2 / 16 |
| Specialists with early checks | — | 627 / 1,255 | 3 / 17 |
| Same with daily reset | — | 562 / 1,003 | 3 / 17 |
| Same with BTC depth overlay, cumulative | — | — | 3 / 17 |
| Stronger price confirmation | 8,881 / 17,215 | 659 / 1,262 | 3 / 17 |
| Adaptive threshold | 9,016 / 16,140 | 673 / 1,139 | 2 / 13 |
| Adaptive daily reset | 6,595 / 10,187 | 504 / 782 | 2 / 13 |
| Adaptive with early checks | — | 648 / 1,174 | 3 / 16 |
| Adaptive with unanimous initial alerts | 8,967 / 17,366 | 661 / 1,261 | 3 / 17 |
| Same with daily reset | 8,036 / 15,029 | 612 / 1,155 | 3 / 17 |

The adaptive threshold missed the 13:15 JUP hit in the recorded replay.
Preserving initial alerts shared by every reference recovered it. Adding
early checks recovered it at 30 seconds. Neither variant caught a fourth
event. The early version lost 12 hits versus Synchronized in the 32-day
subset. The shared-alert rule was motivated by the JUP miss, so the
recovery on this window cannot validate it independently.

**Why the two market-wide moves were hard.** At 13:03, BTC was up only
0.085%, SOL was up 0.117% and JUP was flat. At 14:00, BTC and JUP touched
the boundary in the fifth second and SOL in the seventh. A first check
at 15 seconds was already too late to count as a predictive warning.
Investigate signals available before the quarter for this type of move.

## Method and limits

- Use the [previous historical folds](FOCUS_15M_DROPS.md) and verify
  outcomes, synchronized shock eligibility and initial proposals against
  the archived rows. Fit LightGBM on data from February 2, 2024 with every
  training target strictly before November 1 of the year before each test.
  The 2025 and 2026 tests each end before the next year or February 14,
  2026, whichever is earlier. No locked holdout data is used.
- The 32-day subset takes every 13th UTC day beginning January 4, 2025.
  Use closed one-second candles from the public Binance spot archive
  and public klines for the recorded window. Never interpolate minute bars.
  The subset uses the archived baseline calls and fresh candidate balances
  per fold. It overlaps the full history and cannot provide independent
  confirmation. Only the desktop ledger contains genuine Pressure calls
  and pre-close depth and trade snapshots. JUP had usable flow on 9/40
  recorded intervals.
- A 15- or 30-second check requires all three returns to exceed their
  respective prior-hour absolute one-minute P90 scaled by the square root
  of the elapsed fraction of a minute, all in the same direction. Keep
  the original synchronized check at 60 seconds. Reject rechecks if the
  coin has already touched either 0.5% boundary, including intrabar extremes.
- Classifiers use trailing price, range, turnover, price impact, signed
  taker volume, unchanged-price frequency and peer features. Train per
  checkpoint, excluding already touched examples from delayed training.
  The specialist runs use separate BTC or JUP training rows. The depth
  overlay requires reduced displayed BTC liquidity, book and aggressive
  trade agreement and peer confirmation. It added no recorded hits.
- Learned proposals preserve Range standard proposals and use prior
  1,344-score rolling cutoffs with a 120-score minimum. Use P90 initially,
  P83 for a single delayed classifier, or P90 then P86 for both. The
  stronger price confirmation variant keeps smoothed origin watches,
  requires a synchronized 0.15% local move at minute one and accepts
  local moves of at least 0.35% at minutes two and three.
- The adaptive rule uses the geometric mean of the frozen Range standard
  threshold and the smoothed watch threshold. Multiply it by 1.10 at zero
  allowance, declining linearly to 0.75 at 24 units of minimum available
  allowance. Apply it to the initial Range score and the pooled 2- and
  3-minute classifier scores. Keep the stronger minute-one condition.
  Its early variant also requires a local move of at least 0.10% at each
  synchronized subminute check. This is an offline watch policy separate
  from the existing adaptive-1 predictor.
- Every candidate reserves one unit immediately for each reference
  that has not alerted by decision time. A later Synchronized warning
  cannot finance an earlier decision. At two slots, restore reservations
  and subtract the actual excess false count or credit skipped false calls.
  Never share allowances between coins. The recorded outcomes all arrived
  within two slots. The cap may block a standard proposal. See
  `omitted_standard` in each table. For adaptive methods the raw columns
  describe opportunities at the loosest cutoff, before both restrictions.
- The adaptive recall gain was 1.49 percentage points. The exploratory
  one-sided 99% lower bound was +0.70 points from 10,000 paired resamples
  of 59 UTC weeks. This does not correct for repeated model selection.
  Test on new data before considering any change to live alerts.

## Results and reproduction

[Full history](../results/checkpoints/full.csv) ·
[One-second subset](../results/checkpoints/sample.csv) ·
[All four recorded references](../results/checkpoints/recorded.csv) ·
[Decision times](../results/checkpoints/recorded_calls.csv) ·
[Price paths](../results/checkpoints/recorded_paths.csv) ·
[Weekly bounds](../results/checkpoints/weekly.csv)

The decision log uses seconds from the origin, with −1 for no alert.
The path file uses −1 for no touch during the first 30 seconds.
Run from the desktop checkout with the previous replay files and local
trial ledgers. The first two commands fetch public data when absent.
The minute snapshot, seconds, fitted models and row-level replays stay
in the ignored `reports/checkpoints` cache. Only summary tables and
recorded diagnostics go into `results/checkpoints`.

```powershell
$env:PYTHONPATH = "$PWD\src"
& .venv\Scripts\python.exe -B scripts/checkpoint_data.py recorded
& .venv\Scripts\python.exe -B scripts/checkpoint_data.py sample
& .venv\Scripts\python.exe -B scripts/checkpoint_models.py
& .venv\Scripts\python.exe -B scripts/checkpoint_replay.py
& .venv\Scripts\python.exe -B -m pytest tests/test_checkpoint_replay.py
```
