# Can we catch more 15-minute drops without more false alarms?

**Confidence caught 551 more drops than Adaptive threshold in the historical replay.**
It reduced quiet alarms by 60 and alerts on all non-drops by 1,252. The totals
improved on BTC, SOL and JUP. The two seven-way windows tell a different
story. All seven and every new policy missed all 12 drops across 129
matched coin intervals. Keep the new rules offline.

A **drop** closes at least 0.5% below the original price after 15 minutes.
A **quiet alarm** ends inside ±0.5%. **Non-drop alerts** include quiet alarms
and significant rises. The seven existing detectors warn about movement
in either direction. Their drop hits measure coverage. A rally is a correct
movement alert for them and a wrong direction for a downside warning.
All comparisons include watches. One coin can generate one alert per quarter.

## Head-to-head results

Each cell gives **drops caught / quiet alarms / all non-drop alerts**.
The header gives the number of drops. A dash means missing inputs.
The windows overlap or use different reference sets and must stay separate.

| Policy | Full history · 10,066 | 32 days · 759 | Four recorded · 9 | Seven recorded · 3 |
|---|---:|---:|---:|---:|
| Focus | 4,398 / 17,609 / 21,830 | 360 / 1,296 / 1,589 | 1 / 21 / 23 | 0 / 5 / 7 |
| Range | 4,418 / 17,486 / 21,723 | 359 / 1,286 / 1,579 | 1 / 20 / 22 | 0 / 3 / 6 |
| Pressure | — | — | 1 / 20 / 22 | 0 / 4 / 7 |
| Synchronized | 4,481 / 17,392 / 21,633 | 359 / 1,320 / 1,621 | 0 / 17 / 20 | 0 / 2 / 3 |
| Adaptive threshold | 4,701 / 16,140 / 20,455 | 380 / 1,139 / 1,432 | 0 / 13 / 15 | 0 / 1 / 2 |
| Unanimous alert | 4,632 / 17,366 / 21,701 | 364 / 1,261 / 1,558 | 0 / 17 / 20 | 0 / 2 / 3 |
| Early checks | — | 365 / 1,174 / 1,457 | 0 / 16 / 19 | 0 / 1 / 2 |
| Downside at origin | 2,797 / 8,404 / 11,076 | 241 / 636 / 828 | 0 / 10 / 10 | 0 / 0 / 1 |
| Downside minutes | 5,177 / 15,325 / 18,551 | 406 / 1,084 / 1,311 | 1 / 12 / 13 | 0 / 1 / 2 |
| Two-coin confirmation | 5,142 / 15,469 / 18,681 | 409 / 1,092 / 1,318 | 1 / 12 / 13 | 0 / 1 / 2 |
| Confidence | 5,252 / 16,080 / 19,203 | 409 / 1,118 / 1,329 | 1 / 11 / 12 | 0 / 1 / 1 |
| JUP flow | 5,145 / 15,332 / 18,513 | 404 / 1,085 / 1,302 | 1 / 12 / 13 | 0 / 1 / 2 |
| Combined minutes | 5,191 / 16,090 / 19,165 | 405 / 1,121 / 1,328 | 1 / 12 / 13 | 0 / 1 / 1 |
| Confidence daily | 4,050 / 11,109 / 13,745 | 322 / 814 / 988 | 1 / 11 / 12 | 0 / 1 / 1 |
| Combined +45s | — | 405 / 1,124 / 1,333 | 1 / 13 / 14 | 0 / 1 / 1 |
| Combined +90s | — | 411 / 1,123 / 1,330 | 1 / 12 / 13 | 0 / 1 / 1 |
| Combined +45s and +90s | — | 405 / 1,124 / 1,333 | 1 / 13 / 14 | 0 / 1 / 1 |
| All stages | — | 406 / 1,125 / 1,339 | 1 / 13 / 14 | 0 / 1 / 1 |
| All stages daily | — | 323 / 843 / 1,024 | 1 / 13 / 14 | 0 / 1 / 1 |

- **Full history** includes 117,786 coin intervals across 409 UTC dates
  from January 1, 2025 through February 13, 2026. Five reference series
  are reproducible from the archived minutes. Pressure needs recorded
  order flow. Early checks also needs seconds.
- **32 days** includes 9,216 of those intervals, every 13th day from January
  4, 2025 to February 11, 2026, with real seconds for six references and
  all 12 candidates. The allowance runs across the sampled dates within
  a fold, so even identical rules can differ from full-history decisions.
- **Four recorded** uses 120 intervals from December 20, 2026, 11:15 to
  the 21:15 UTC close. Focus, Range, Pressure and Synchronized are recorded.
  The three newer comparisons come from the previous offline replay.
  Confidence caught JUP at 20:30 after 120 seconds. The 90-second check
  caught the same drop 30 seconds earlier.
- **Seven recorded** uses the first 27 settled coin intervals from
  December 20 at 22:00 through the December 21 00:15 UTC close.
  All seven reference decisions came from the desktop ledgers.
  All candidate decisions in this study are retrospective.

## Follow-up with the same models

The next [102 matched observations](../results/downside/followup.csv)
cover December 21 from 00:15 to the 09:00 UTC close. No tracker issued
at 04:00 for any coin. The replay skips those three rows. It starts
with zero allowance, loads the saved 2026 classifiers and keeps all
cutoffs unchanged. These are simulated calls on later observations.

**Each of the seven references and twelve guarded candidates missed all
nine drops.** Every policy had one quiet alarm on BTC. There was no prior
false alarm that a candidate had avoided to offset an additional alert.
This is a limitation in quiet periods even after multiple hours of data.

| Coin | Drops missed by each policy | Quiet alarms per policy | Combined +45s proposals on drops | Combined +45s proposals on quiet intervals |
|---|---:|---:|---:|---:|
| BTC | 2 | 1 | 2 | 4 |
| SOL | 4 | 0 | 2 | 0 |
| JUP | 3 | 0 | 1 | 1 |
| Total | 9 | 1 | 5 | 5 |

Of the five potential hits, three came at 45 seconds, one at 60 seconds
and one at 180 seconds. The limit blocked all five and four additional
quiet alarms. Enabling every stage produced the same five potential hits
with nine quiet proposals. The [call log](../results/downside/followup_calls.csv)
shows each proposal and decision. [JUP coverage](../results/downside/followup_jup.csv)
was 18 of 34 by taker volume, with no usable full book. The later window
does not support loosening the limits or promoting the downside policy.

## Which historical gains matter?

| Coin | Drops | Adaptive caught | Confidence caught | Confidence missed | Quiet alarms, Adaptive → Confidence | All non-drop alerts, Adaptive → Confidence |
|---|---:|---:|---:|---:|---:|---:|
| BTC | 908 | 695 | 721 | 187 | 6,102 → 6,066 | 6,735 → 6,617 |
| SOL | 3,447 | 1,792 | 2,025 | 1,422 | 5,603 → 5,590 | 7,245 → 6,832 |
| JUP | 5,711 | 2,214 | 2,506 | 3,205 | 4,435 → 4,424 | 6,475 → 5,754 |
| Total | 10,066 | 4,701 | 5,252 | 4,814 | 16,140 → 16,080 | 20,455 → 19,203 |

Confidence recovered 1,104 drops and lost 553 against Adaptive. Its net
gain was 518 in 2025 and 33 in early 2026. Drop recall rose from 46.70%
to 52.18%, precision from 18.69% to 21.48% and binary drop accuracy from
78.08% to 79.61%. **Most warnings still did not end in a drop.**
For the original two-sided task, movement hits fell from 9,016 to 8,375
and accuracy from 77.17% to 76.68%. Replacing the movement detector
would sacrifice 1,192 rally hits. Appending every warning to the existing
stream would invalidate the false-alarm comparison.

**Lead time is the main tradeoff.** Confidence caught 2,586 drops at the
start versus Adaptive's 3,628. It caught 1,220 at minute one, 893 at
minute two and 553 at minute three. Those warnings leave up to 14, 13
and 12 minutes before the original close. Timings assume closed candles
are available at their scheduled boundaries. In the 32-day sample,
208 of 209 delayed Confidence hits still preceded either boundary with
three seconds of added delay.

**Cumulative protection allows daily variation.** Across coins combined,
Confidence had more quiet alarms than Adaptive on 175 dates, fewer on
193 and the same on 41. Resetting both limits every UTC day prevented
daily increases but missed 651 more drops than Adaptive. Downside minutes
is a useful alternative for a prospective comparison. It gained 476 hits
with 815 fewer quiet alarms and 1,904 fewer alerts on non-drops, with
daily increases on 135 dates.

## Where the early checks helped

On the 32 days, adding 90 seconds to Combined improved hits from 405 to
411 with two more quiet alarms, still 16 below Adaptive. Fourteen hits
first came at 90 seconds. The 45-second check alone brought 29 hits
at that stage but no net gain against Combined. Earlier calls can replace
later ones and can use up the allowance for later intervals.

| Origin on December 20 UTC | Close change | First ±0.5% touch | First proposal, all stages | Accepted |
|---|---:|---:|---:|---|
| SOL 22:15 | −0.504% | After 190s | None | No |
| SOL 22:30 | −0.742% | 108s | 30s | No |
| JUP 22:30 | −0.823% | 110s | 45s | No |

At 22:30 the 45-second variant proposed warnings on **all three** coins.
BTC closed down only 0.332%, so releasing the whole group would have
added a quiet alarm on BTC. No reference had issued on those three
origins, and each coin lacked an allowance against at least one reference.
The guard blocked the calls. This is the cost of requiring protection
from the first observation. The earlier SOL drop failed to qualify at
any stage. None of these known misses is an independent validation case.

## Method and safeguards

1. Fit separate pooled LightGBM drop classifiers at the start and at
   minutes one, two and three. Features cover downside variability,
   selling, rebounds, recent extremes, market activity and peer returns.
   The training history starts February 2, 2024. Each evaluation year
   uses only targets closing before November 1 of the preceding year.
   The December observations use the 2026 models. Training for later
   stages excludes prior ±0.5% touches. The locked period stays excluded.
2. Divide twice the predicted drop probability by the geometric mean of
   the prior Range and smoothed thresholds. Downside minutes requires a
   score above one. Two-coin confirmation raises the delayed score by
   35% if the local fall and at least one peer fall exceed each coin's
   trailing hour 90th percentile absolute minute change, scaled by the
   square root of elapsed minutes.
3. Confidence varies the cutoff from 1.12 down to 0.72 as the smallest
   remaining allowance rises from zero to 24. With one unit remaining
   against a silent reference it requires a score of at least 1.35.
   JUP flow scales the score by one minus a quarter of the signed flow.
   Combined minutes applies all three changes. Subminute checks require
   two-coin confirmation and a local fall of at least 0.1% times the
   square root of (elapsed seconds / 30). The flow-adjusted ratio
   of the fall to that minimum must pass the confidence cutoff. All stages
   includes checks at 15, 30, 45 and 90 seconds plus the four minute stages.
4. For JUP, blend trade imbalance with near and wider book imbalance when
   the recorded stream is usable. Otherwise use signed taker volume over
   five closed minutes only if the latest minute traded and at least
   two minutes were active. With neither source the adjustment is neutral.
   This raised usable input coverage from 9 to 31 of 40 earlier quarters
   and from zero to five of nine seven-way quarters. It cannot restore
   missing order books. The isolated adjustment cost 32 hits versus
   Downside minutes on the full history, with seven more quiet alarms.
5. Reject a recheck if either boundary was touched through that second.
   Validate seconds against minute closes and crossing flags. Each coin
   and fold starts with zero allowance. When a candidate alerts, reserve
   one possible error of each kind against every reference still silent.
   At the second following quarter, release the reservation and apply
   each reference's actual error count minus the candidate's count.
   A later reference call cannot authorize an earlier alert. Check both
   cumulative limits at every prefix, and within each day for daily rules.
   These policies depend on reference signals being available alongside them.

The exploratory one-sided 99% lower bound on the Confidence recall gain
was +3.95 percentage points from 10,000 paired resamples of 59 UTC weeks.
This calculation does not adjust for model selection, reconstruct the
allowance sequence in each resample or validate performance on future
markets. Compare Confidence and Downside minutes prospectively before
considering any live use.

## Audit and reproduction

[Full history](../results/downside/full.csv) ·
[32 days](../results/downside/sample.csv) ·
[Four recorded](../results/downside/four.csv) ·
[Seven recorded](../results/downside/seven.csv) ·
[Earlier calls](../results/downside/four_calls.csv) ·
[Seven-way calls](../results/downside/seven_calls.csv) ·
[JUP coverage](../results/downside/jup_coverage.csv) ·
[Weekly bounds](../results/downside/weekly.csv)

Call times are seconds from the origin. −1 means no warning or no boundary
touch within the first 190 seconds. Columns ending in `_raw` give the first
proposal before the hard limit, with confidence still using the actual
allowance history. They do not simulate an independently running policy.
Gains, losses and daily comparisons are relative to Adaptive threshold.

Use the desktop checkout with the [previous replay caches](FOCUS_15M_CHECKPOINTS.md),
the original trial ledgers, archived minute bars, the earlier drop study and
the matching desktop minute snapshot. The first command downloads missing
public Binance spot candles. Seconds, fitted trees, risk scores and detailed
historical decisions stay under the ignored `reports/downside` directory.
Only the summaries and three short call logs are versioned. The scripts
do not change any live settings, workers, schedules or trial records.

```powershell
$env:PYTHONPATH = "$PWD\src"
& .venv\Scripts\python.exe -B scripts/downside_data.py
& .venv\Scripts\python.exe -B scripts/downside_models.py
& .venv\Scripts\python.exe -B scripts/downside_replay.py
& .venv\Scripts\python.exe -B scripts/downside_data.py --followup
& .venv\Scripts\python.exe -B scripts/downside_replay.py --followup
& .venv\Scripts\python.exe -B -m pytest tests/test_downside.py
```
