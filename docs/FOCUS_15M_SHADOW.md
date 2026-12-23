# Seven 15-minute movement detectors on the desktop

Open **15m Shadow Test.cmd** in the desktop project and choose 1 for
the local [scorecard](../reports/focus15-shadow/index.html). Choose 2
to start or resume, or 3 to stop this worker and preserve its ledger.
Choose 4 for the [latest daily comparison](../reports/focus15-shadow/daily/index.html).
Choose 5 for the [matched four-model report](../reports/focus15-sync/index.html).
Options 6 and 7 start or stop the synchronized worker only. It requires the shadow
worker for new forecasts and outcomes. Choose **8** for the
[seven-detector comparison](../reports/focus15-variants/index.html).
Use **R** or **S** to resume or stop only the three new variants.
To pause the entire comparison, stop S then 7 then 3. Restart 2, 6 and R
in that order. The Windows sign-in launcher respects all three stop flags
and requires both reference trials for the variants.
The existing **15m Forward Test.cmd** controls the original study separately.

The desktop worker registered a fixed 56-day comparison for December 19,
2026 at 22:15 UTC through February 13, 2027 at 22:15 UTC. Keep the desktop
checkout on `codex/wintrader-studio`. The existing per-user sign-in
launcher also resumes an already registered shadow study, unless stopped
or complete. No additional Windows task or shortcut is needed. The two
workers use separate processes, locks, databases and output directories.
The new worker reads the existing minute cache at startup, maintains its
own history in memory and never saves over the original cache.

## Seven-way comparison on fresh forecasts

The three variants joined on December 20, 2026 at 22:00 UTC and end with
the existing trial on February 13, 2027 at 22:15 UTC. The
[daily report](../reports/focus15-variants/daily/index.html) compares the
same starts for all seven. The earlier three- and four-detector histories
retain their original start dates. The wider watch tier includes standard
alerts. An interval counts once per coin and model, at the earliest issued
alert. Pending results are excluded from accuracy and false alarms.

- **Adaptive threshold** uses the Range score and the geometric mean of
  its standard and smoothed thresholds, scaled from 110% down to 75%
  as the smallest allowance grows from zero to 24. Range standard calls
  automatically qualify as proposals. A synchronized first-minute move
  of at least 0.15% locally can add a warning. The pooled classifiers check
  again after two and three minutes using their frozen 2026 models.
- **Unanimous alert** runs the same policy and keeps an initial call if
  all four references issued watches at the start.
- **Early checks** adds 15- and 30-second observations to Adaptive threshold.
  It requires all three coins to exceed their trailing volatility thresholds
  in the same direction and the local move to reach at least 0.10%.
  It uses closed one-second Binance spot candles. See the
  [offline study](FOCUS_15M_CHECKPOINTS.md) for the full rules.

The three variants start with zero allowance. Each has separate balances
against each of the four reference models for each coin. Any additional
alert needs one available unit for every reference that has yet to alert.
A blocked proposal is not a warning. The worker credits a skipped false
alarm or refunds a correct extra call only after two quarters and actual
settlement. A later Synchronized warning cannot pay for an earlier call.
This limit covers cumulative false alarms on common forecasts. Daily
counts can be higher. Prices, checks and outcomes never enter the live app.

All variants use the original quarter-hour close, even when warning
later. A recheck is ineligible after either 0.5% boundary has already been
touched. Each stage has a ten-second recording deadline. A missed initial
batch is excluded for all seven. A missed recheck leaves previous decisions
in place. Each completed recheck counts once per coin across the variants.
The timing table separates initial alerts from warnings with at most
14m45s, 14m30s, 14m, 13m or 12m remaining. The warning log gives actual
lead time. The daily files follow the UTC date of forecast issuance.

The independent worker stores its protocol and decisions in
`data/focus15-variants.sqlite`. Both reference databases are attached
read-only. In `reports/focus15-variants/`, `metrics.csv` and
`daily/YYYY-MM-DD.csv` contain overall and per-coin results. In
`decisions.csv` a model column is blank for no alert, zero for an initial
alert or the number of seconds to the first qualifying checkpoint.
`mask` uses bits 0–5 for completed checks at 0, 15, 30, 60, 120 and 180
seconds. `warnings.csv` records later warnings and outcomes separately.
`status.json` and `worker.log` show heartbeat and timing.

## Fourth detector and 14-minute warnings

The synchronized worker joined on December 20, 2026 at 11:15 UTC and ends
with the shadow trial. It reads the shadow database in read-only mode.
It records decisions in `data/focus15-sync.sqlite`. Earlier scores help
set thresholds only. No earlier forecasts enter the matched comparison.

1. **At the quarter-hour** the detector preserves Range standard alerts.
   Its watch cutoff is the geometric mean of the 80th percentiles of the
   last 1,344 and 5,376 prior Range scores per coin. Shorter histories
   use the scores available, with at least 120 required.
2. **One minute later** the worker checks the closed Binance spot candles.
   All three coins must move in the same direction and each absolute
   return must exceed its own 90th percentile over the prior 60 minutes.
   A coin qualifies only if it had no initial watch and its first-minute
   high and low stayed strictly inside the ±0.5% boundaries.
3. **At the original quarter-hour target** the same close determines
   all outcomes. Both decision windows allow up to 10 seconds of delay.
   The actual time remaining appears in the warning metrics. Late or
   incomplete checks stay missing. The initial decision still counts.

Both stages share a per-coin allowance starting at zero. Skipping a
Range watch that proves false earns one extra call. An additional call
reserves one unit immediately. Correct calls refund it. Credits require
settlement and a two-interval delay. This limits cumulative false alarms
against Range watches on the matched sample. Daily counts may differ.
Blocked proposals never count as issued alerts.

The daily page keeps the original three-detector history alongside a
matched table starting from the first common forecast. **Synchronized**
shows the initial call. **Sync + recheck** counts each coin and interval
once. **Additional 14-minute warnings** scores only eligible settled
rechecks. Its misses exclude coins that already had an alert or touched
the boundary. Daily files use the UTC date of the forecast start.

The four-model CSV contains standard, watch, additional and combined
rows by coin and overall. Under `reports/focus15-sync/`, see
`daily/YYYY-MM-DD.csv` for each day, `metrics.csv` for cumulative
counts and `decisions.csv` for timestamps, thresholds, proposals,
allowances, warnings and outcomes. `warnings.csv` lists only issued
14-minute warnings with UTC timestamps, lead seconds and outcomes.
Times in the decision log are Unix
seconds. Check `status.json` and `worker.log` for freshness and gaps.
The existing three-detector CSV keeps its full-day sample.

## What the rows mean

All four methods forecast an absolute change of at least 0.5% from one
15-minute close to the next on Binance spot BTCUSDT, SOLUSDT and JUPUSDT.
They predict movement size. An alert makes no claim about direction.
The research worker cannot trade or send live alerts.

- **Focus** repeats the existing per-coin detector in the same process
  as the challengers so every comparison uses the same bars.
- **Range** uses the frozen [historical candidate](FOCUS_15M_MISSES.md).
  Its score averages Focus and the range classifier. The standard
  cutoffs are copied from the 2026 replay. Watch levels use the 80th
  percentile of 1,344 earlier scores for that coin.
- **Pressure** adjusts Range using current depth and executed trades,
  retaining the Range cutoffs. The adjustment is a fixed experimental
  ranking rule. Its score has no established probability calibration.
- A suffix of **_watch** includes standard decisions. Compare each
  tier separately. Each challenger maintains its own cumulative
  false-alarm limit against Focus by coin and tier. Both start at zero.
  A skipped false alert gives one unit of allowance. Additional
  alerts reserve a unit immediately and a correct call refunds it.
  Savings and refunds are usable two origins later, after settlement.
  Standard decisions must also pass the watch limit. These rules can
  block an above-threshold score, particularly early in the trial.
  A single day or a subset of forecasts may still have more false alerts.

## Timing and input quality

The worker uses the public [Binance spot WebSocket streams](https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md).
It keeps a short in-memory window and saves aggregated observations for
issued forecasts only. Partial depth provides the best 20 price levels
on each side. Each receipt yields two signed balances of quote value,
one over five levels and one over 20. The book signal averages these
balances across snapshots and depths. Positive means more bid depth.

Aggregate trades use price times quantity. The buyer being the maker
means aggressive selling. Flow is aggressive buys less aggressive sells
divided by total quote value. Its magnitude is scaled by the smaller of
one and the number of aggregate trades divided by 20. For book and flow
values B and F, add the following to the Range score's log odds.

```text
0.85 * B * F + 0.25 * (abs(B) + abs(F) - 0.5)
```

The 60-second window ends four seconds before the origin. Depth uses
receipt times. Trades need an execution in the window and receipt
before the cutoff. The worker freezes this sample before the close,
rejects crossed or unordered books and reconnects with fresh buffers.
At least 45 snapshots, no gap over four seconds, at least three trades
and no detected sequence gap are required. Sparse markets may often
fall back. On missing inputs Pressure uses the Range score. Their
alert decisions can still differ because their balances are independent.

Only complete three-coin predictions recorded within ten seconds of
the boundary count. A missed origin stays missing. Only a pending
outcome can be recovered at its exact target close. Never patch the
frozen model files during a trial. The worker checks the protocol
fingerprint and branch and refuses to mix versions.

## Interpreting the results

### Daily reports

The comparison worker generates a dated HTML report and a matching CSV
for each UTC forecast day. Open **Browse report dates** on the latest
report to review prior days. Times refer to the start of each forecast.
For example, a 23:45 call that settles at midnight belongs to the previous
day. A day stays open for late outcomes, and the worker rebuilds missing
reports when it restarts. The first and last dates cover partial days.

Each report compares Focus, Range and Pressure for BTC, SOL and JUP
and pools the counts across coins. The event list shows the actual move,
the detectors that caught it and whether Pressure used order flow.
The standard table and inclusive watch table overlap. Read them
separately. A dash means a rate has no eligible observations.
Use the settled count to judge how much evidence supports the rates.
Missing forecasts are gaps in monitoring and missed moves are settled
significant events that did not trigger an alert.

The daily CSV includes settled, pending and missing counts, accuracy,
hits, misses, false alerts, recall, precision and false-positive rates.
The two focused comparison columns show the advantage of Focus relative
to that row's detector, in accuracy percentage points and false alarms
avoided. Pressure coverage counts are repeated for the same coin and day.

### Live scorecard

Use the **All** sample for overall performance and **Feed** for the
same observations restricted to usable depth and trades. Compare
Pressure with Range to measure incremental value. Recovered and lost
events in both rows are relative to Focus. Inspect each coin and the
combined results. Fewer false alarms alone can result from suppressing
alerts. Review recall, precision, missed moves and false counts together.
A small number of events cannot establish an improvement. Candle-only
archives cannot reproduce these spot execution and depth windows.

The scorecard refreshes every 30 seconds and shows the last update time.
If the timestamp stops advancing, check the worker log. The live preview
uses a rolling window and can differ from the frozen decision inputs.

| Desktop file | Purpose |
|---|---|
| `data/focus15-shadow.sqlite` | Append-only registration, issued calls, signals and outcomes |
| `reports/focus15-shadow/status.json` | Process, heartbeat, coverage, missing slots and preview |
| `reports/focus15-shadow/metrics.csv` | Matched totals by coin, model, tier and input coverage |
| `reports/focus15-shadow/daily.csv` | Settled results by UTC forecast date, coin and model |
| `reports/focus15-shadow/daily/` | Latest comparison plus dated HTML and CSV reports |
| `reports/focus15-shadow/worker.log` | Timing and connection diagnostics |
| `results/focus15-shadow/` | Frozen model and calibration levels |

Only code, documentation, tests and frozen artifacts belong in Git.
The evolving ledger and reports remain local to the desktop project.
