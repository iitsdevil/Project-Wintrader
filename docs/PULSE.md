# Five-horizon spot estimates

Run from the checkout after the README setup, with the project environment active.

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts/local_site.py
```

Open http://127.0.0.1:8792/?coin=SOL or use BTC. This binds only to loopback.
No scheduler or registry is required for the new estimates. The separate scheduled
model section still needs its existing data and registry. No orders are submitted.

### Start with Windows

```powershell
powershell -File scripts\install_site_task.ps1 -KeepRunning
```

This registers a per-user task, "Wintrader Site", that starts the site and its recorder
at sign-in. With `-KeepRunning` it also checks every 15 minutes, two minutes before each
quarter hour, and starts the site again if it has stopped. Leave it out to start at
sign-in only. No window or browser
opens. The log is `logs/site.log`.

Only one copy can run. A second one exits before it records anything, and
`Launch Wintrader.cmd` starts this task if the site is off, then opens the page. Its window
can be closed. If the task is missing or turned off, the site runs in that window instead.

- Turn it off: `Stop-ScheduledTask -TaskName "Wintrader Site"; Disable-ScheduledTask -TaskName "Wintrader Site"`
  (stopping alone only lasts until the next check)
- Turn it back on: `Enable-ScheduledTask -TaskName "Wintrader Site"; Start-ScheduledTask -TaskName "Wintrader Site"`
- Remove it: turn it off, then `Unregister-ScheduledTask -TaskName "Wintrader Site"`

### Pages

The Simple view shows the answer, the ranges and the loss calculator. The Advanced view has five
pages: Chart, Market, News, Track record and Practice. Track record includes the Forecast Studio, which
loads only when that page is opened (`/studio` still works on its own). The "most checks point up"
box was removed on 2026-12-23: the next candle followed it only 47 to 50% of the time.

### Practice trading

A pretend $10,000 account, on the Simple page and in the Practice tab. It cannot place real orders.

- Orders fill from Binance's live order book when you click, so a large order gets a worse price.
- The fee is 0.1% per side, the same 0.20% the loss calculator uses. The gap between the buy and
  sell price comes on top, so a real round trip costs slightly more than 0.20%.
- "Gain or loss" is what you would have after selling everything now, fees included. It is shown
  next to putting all the money in Bitcoin at your first trade.
- Trades are kept in `data/paper.sqlite` on this PC, not in the browser, so they are backed up.
  They cannot be edited. Starting over opens a new account and keeps the old one.
- If Binance does not answer, nothing is traded. Forecasts and trials never read this file.

### Memory

Every program that runs all day sets `OPENBLAS_NUM_THREADS=1` before numpy loads. The math library
otherwise reserves about 700 MB per program that nothing here uses. The forecasts were compared bit
by bit with and without it and are the same. Together the site, the scheduler and the four 15-minute
trials went from about 5.7 GB to 1.4 GB just after starting
and 2.2 GB after the first hourly job, steady for the next ten minutes (2026-12-23). Longer runs
have not been measured.

### The app window

The "Wintrader" shortcut runs `scripts/wintrader_app.py`: the site in its own Microsoft Edge
app window, with a separate profile in `.app/` (not in Git or backups) and no console. It starts
the background site if needed. Opening it again brings the open window forward, and closing it
does not stop recording. `Launch Wintrader.cmd` still opens the site in the normal browser.

### Search for any coin

The search box opens any coin Binance trades against USDT. Coins outside the configured
list show the live price, chart and indicator checks, and nothing about them is recorded. They
also get the untrained `adaptive-1` range and the loss calculator if they resemble the 55 coins
in the 2026-12-22 test (`scripts/many_coins.py`): 380 days of history, a typical daily move of at
least 0.5%, not pegged and not leveraged. The page says there is no separate result for the coin. Full names come from an undocumented Binance address. Without it, tickers still
work.

### Price range

Since December 22, 2026 the cards and the loss calculator use `learned-1`
(`src/wintrader/learned_range.py`), which passed the test in RESEARCH_LOG.md of that date.
`adaptive-1` is still recorded next to it and is shown whenever `learned-1` is missing for the
current candle. The models are frozen files in `results/learned_range`. The 5-minute card has
only `learned-1`, and no indicator checks, because those were never studied on 5-minute candles.

While a 15m, 1h or 4h candle runs, `closing-1` (`src/wintrader/closing_range.py`) forecasts the
same closing time again at every 5-minute close, from the price then and the time left. It is
saved in the `closing` table and shown on the card. The opening range stays the basis of the loss
calculator and the scoreboard. Searched coins get it on 1h and 4h only, where it passed.

### Speed and the other panels

The cards answer from memory for up to 20 seconds and refresh behind the page, never across a
5-minute close. Requests to Binance share open connections. The scoreboard counts every finished
`learned-1` range saved within 10 seconds of its open. "Market mood" ranks the last 8 hours' moves
in the past week, and the coin list shows 24-hour changes. Both are facts, not forecasts.

## Interpretation

The browser streams Binance spot candles and refreshes each reference estimate at
its own next UTC close. Selecting a range draws its historical P10, median and P90
levels. The five percentages are for strictly positive close-to-close moves.
Opening the page mid-bar leaves less time until the displayed target. It does
not restart the horizon from the live quote. A price in USDT is shown with a
dollar sign. News refreshes about every two minutes while the local server runs.

GET /api/pulse/SOLUSDT/5m returns a fixed experimental reference. Within the
last 720 completed transitions, count how often the next move was positive
after the same up/non-up state as the latest move. Add 50 successes and 50
failures to stabilize the estimate. The band and standard deviation use the
last 720 unconditional simple returns. There is no calibrated confidence claim.
The estimate ignores headlines. Missing bars, expired inputs and revisions
suppress estimates. Quote status needs a recent exchange timestamp.

The decision is deliberately **Wait** for every estimate. No policy passed
an economic gate. The probabilities are useful for checking calibration.
SQLite in data/pulse.sqlite records the first snapshot per origin, version,
symbol and horizon, and settles at the exact future close on a later request.
The UI scores only calls issued within ten seconds. No backfilled live calls.
A long absence can leave unresolved targets outside the 722-bar history.
Keep scripts/local_site.py running to collect even with all tabs closed. The scheduled model ledger
is separate. Clock synchronization and network access matter.

## Reproduction

```powershell
python scripts/minutes.py
python scripts/replay.py 'C:\Users\Mustafa\Desktop\Project Wintrader2\data'
python scripts/event_windows.py
node tests/site_smoke.cjs
node tests/loss_calc.cjs
node tests/market_list.cjs
node tests/coin_search.cjs
node tests/tabs.cjs
node tests/paper.cjs
python -m pytest
```

The downloader verifies SHA-256 against Binance checksums for 148 public
archives from January 2021 through February 13, 2026. Replay uses those minutes
and complete five-minute groups. The original project's native 15m, 1h and 4h
spot Parquet inputs were used for the longer horizons. Without them the script
aggregates minutes and results can differ. Records are under reports/pulse.
The historical inputs were backfilled, so arrival delays and revisions are
unknown. The locked window is excluded from development scoring. Live inference
may use past bars from that period as context.

[Results](../results/pulse.csv) cover 6,884,142 chronological one-step outcomes.
Every row uses a trailing window ending at the origin, then scores the next
closed bar. Warm-up and gaps reduce forecast coverage. A 50/50 forecast has
Brier loss 0.25. Always non-up accuracy is one minus always-up. Ties matter,
especially SOL 1m where always non-up scored 54.06% versus 53.90% for the model.
Momentum repeats the last state and reversal flips it. P above 0.5 is scored
as up. Baselines use identical rows. The historical band contained 79.2–80.7%.
The gross and net columns simulate separate close-to-close longs whenever
P exceeds 0.5, charging 20 bp round trip as an illustrative fee and friction
assumption. All ten net means were negative. This assumes instantaneous entry,
ignores market impact and is not executable P&L. Buy coverage is zero.
Horizons and assets share market history and observations are dependent.
This is development evidence, not an untouched final test.

## News and events

[Event manifest](../results/pulse_events.csv) freezes 40 FOMC statements,
25 Solana Status RSS records and five previously selected crypto stories.
[Window summaries](../results/pulse_windows.csv) and reports/pulse/event_details.csv
compare returns from the first minute close strictly after publication to the
same time seven days earlier. In the following hour, average absolute moves
after FOMC releases were 1.35% vs 0.49% for BTC and 2.02% vs 0.86% for SOL.
After Solana status posts SOL averaged 1.12% vs 0.91%. The sample is small,
stories can overlap, notice times may follow incidents, and releases can
coincide with other events. These associations do not establish causation or
profitable direction. Historical publication times cannot establish real-time
availability. For live research use the later of published and first_seen,
skip failed sources and deduplicate bursts before calculating returns.
US policy tags include official Fed and OFAC items and title matches, which
can miss events or include unrelated headlines. Inspect linked originals.

Sources include [Binance archives](https://github.com/binance/binance-public-data),
[FOMC statements](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)
and [Solana Status](https://status.solana.com/history.rss).

## Continuous recording and replay

The local launcher samples the top 20 orders on each side by price level
every 30 seconds, polls public feeds every two minutes and records each new
closed bar for all configured pairs. No startup task is installed. The normal
API server without this launcher only serves the existing evidence. SQLite
tables depth, closes, shadow and calls share data/pulse.sqlite. Join shadow to
calls by pair, horizon and origin for transition-1 outcomes. Late shadow
predictions carry their own receipt time. Depth is a REST snapshot with local
receipt time, not an exchange-timestamped order stream. Only the last snapshot
received before each minute boundary counts for the next minute. Positive
imbalance predicts up. Early live counts are too small to infer an edge.

Run scripts/flow_replay.py after minutes.py to rebuild results/flow.csv.
Run scripts/recent.py to extend the Binance minute cache after the locked
period and regenerate results/flow_recent.csv. The recent replay is a dated
snapshot. Live prices, depth, calls and event windows keep updating separately.
Reports and individual predictions are under reports/flow. No locked outcomes
are used. Monitoring windows with insufficient warm-up are blank or partial.

Trade flow uses the sign of twice the taker-buy share minus one. The liquidity
proxy compares relative range per USDT traded against its trailing 24-bar median.
The combined estimator conditions on both plus last direction. All four use
720 completed transitions, with the same smoothing as the price reference.
Complete minute groups and valid volume histories are required for paired
comparisons. This changes eligibility versus the original native-bar study.
Gates require at least 55% or 60% estimated probability on either side.
The 5 and 20 bp cost cases assume immediate fills. The dashboard shows 20 bp.
The simulation is optimistic about latency. Shared samples, multiple comparisons,
and price ties limit inference. Nothing is promoted from replay.

News batches include headlines received within two hours of publication, grouped
by the first minute close strictly after the later of receipt and publication.
Each batch shows the newest headline as an example. All assets use the same
market-wide batches. Controls are absolute returns over the same duration at
the same UTC minute on up to 28 earlier days. No causal attribution.

## Three-way model, chart studies and score windows

Run scripts/minutes.py, scripts/move_replay.py and scripts/flow_replay.py
with the project environment. The archive set includes 38 additional JUP
files starting in January 2024. Recent flow monitoring uses scripts/recent.py.
A blank row means the input history did not meet the requirements. In
particular, zero-volume minutes can prevent JUP trade-flow estimates.

The launcher records moves-2 separately from transition-1. An up close is
at least +0.5%, down is at most −0.5%, and the rest are sideways. Predictions
are made at the bar close for the following close. No intrabar touch counts.
The model uses 360 completed returns with half a count per class, and a
market-state estimate shrunk toward that distribution with 40 observations.
State priority is low volume (six-bar mean below half the 48-bar mean),
high volatility (six-bar standard deviation above 1.5 times the 48-bar
standard deviation), rising or falling (12-bar summed return beyond four
48-bar standard deviations) and otherwise range. For SOL and JUP a third
estimate splits each state by the sign of the latest completed BTC return.
Both assets must share the same close timestamp. Blend weights are proportional
to exp(−8 × mean multiclass Brier loss on the last 144 resolved bars).
The breakout estimate is a separate smoothed trailing frequency of closes
outside the previous 20-bar high/low. It is independent of the ±0.5% target.

[Replay results](../results/moves.csv) cover 8,266,337 chronological outcomes
through February 13, 2026. The [first run](../results/moves_v1.csv) used
unsmoothed base frequencies. Both runs use the same development data. The
records in reports/moves include candidate probabilities, weights, origin,
target and outcome. Top-class accuracy is sensitive to the sideways majority.
Balanced accuracy is the mean of the three detection rates. Missing classes
make it undefined. Brier loss sums squared probability errors over classes.
Lower is better. Net basis points simulate longs when up is the largest class
with 20 bp deducted per round trip. No promoted trading rule. The dashboard
also reports the unconditional mean return net of costs for a hypothetical
long, which differs from the simulated top-class strategy.

Windows of 1, 7, 30 and 90 days count only available version-specific
forecasts issued within 10 seconds of the close and settled against the
exact target in calls. They start empty on model changes. The moves table in
data/pulse.sqlite retains earlier versions. The live decision remains Wait.

Chart controls save interval, indicators and logical view per pair/interval
in browser local storage. Escape exits the expanded chart. Volume, Wilder
RSI 14 and MACD 12/26/9 share one lower area. Rolling VWAP uses 20 typical
prices weighted by base volume. Bands are 20 closes plus/minus two population
standard deviations. Levels use the preceding 20 bars. News markers represent
first-observed batches. Call arrows use the most recent 100 resolved timely
binary calls, colored by correctness, and are retrospective. These chart
studies do not change model inputs.

## Strong move watch, surge-1

Each watch asks whether the next close will be at least 0.5% above or
below the current close. An intrabar wick alone does not count. The score
adds the two outer class scores. Treat it as a ranking, since calibration
can drift. A tie or a score at or below the cutoff produces no watch.
After alert measures size alone. Size + side also requires the indicated
direction. Both use all alerts as the denominator and show hits in
parentheses. Recall divides size hits by all qualifying moves.

For each horizon a LightGBM classifier pools BTC, SOL and JUP. Inputs
use 49 consecutive closed bars including price position, momentum,
volatility, range and taker flow. Annual fits use up to 180,000 sampled
rows per pair from 2021 through October of the previous year. November
and December set a separate 90th percentile cutoff per pair for the model
and for four-bar mean absolute return. Labels reaching the next split
are excluded. Tests cover 2022 through 13 February 2026, JUP from 2025.
The separate monitoring snapshot runs from 15 November through 14 December
2026 at 15:33 UTC, with fresh warm-up and the frozen 2026 models.

Across 6,337,816 annual and 164,160 recent observations, size precision
exceeded the volatility baseline in 15/15 and 10/15 comparisons respectively.
Coverage varies. Assets and horizons overlap and the sample counts do
not represent independent trials. Momentum and reversal use the same
alerted large moves as side_given_move. For example, SOL hourly in the
recent replay caught 73 of 269 moves on 105 alerts and called 31 correctly
by side. The long simulation assumes entry at the signal close, exit at
the next close and 20 bp total friction. Actual latency can worsen fills.

From the checkout run scripts/minutes.py and scripts/recent.py for inputs,
then scripts/surge_inputs.py and scripts/surge_replay.py in the project
Python environment. See results/surge.csv and reports/surge for scores,
per-origin Parquet files, models and thresholds. The recorder loads the
frozen 2026 text and JSON pairs from results/surge-1. Replays leave those
files alone. Version any replacement separately to keep live records
distinct. Live metrics include only settled observations issued within
10 seconds after close, matched to the same pair, horizon and origin.

## Direction test

Run `python scripts/direction_replay.py` after the surge replay. It writes
results/direction.csv and 30 per-origin audit files in reports/direction.
Open Strong move watch and expand Direction test on Annual tests or
Recent test. The new score is experimental and appears only in replay.

One ridge regression per horizon fits the sign of the next non-flat
return (flat targets dropped, time steps never skipped). Features include
volatility-scaled returns, close position, taker pressure and differences
from BTC and SOL measured at the same close. Missing peer differences
default to zero. Fit on the preceding 12 complete calendar months pooled
across pairs. Drop training targets reaching the next month. The separate
recent comparison freezes the fit as of 1 February 2026, before the lock.
No historical news or order book snapshots were inferred from later data.

Positive scores imply up, otherwise down. The original picks the larger
outer class score, ties down. Reversal calls up after a flat or falling
candle. Selective requires absolute score above 0.10. This score is not
a calibrated probability. Direction accuracy excludes flat outcomes.
Size plus direction and after-cost long returns retain them. Daily SE
estimates the uncertainty of the paired accuracy difference clustered
by UTC day. Differences can remain correlated across days and pairs.

Annual replay scored 268,807 of 519,970 non-flat alerts correctly (51.70%
versus 49.00% original and 51.25% reversal). Selective retained 41,838 of
526,603 alerts including flats. Recent replay scored 15,027 of 28,934
non-flat alerts correctly (51.94% versus 49.43% original and 50.35%
reversal). These pooled counts heavily weight short intervals. Both
periods have been examined previously and are exploratory. Recent long
returns on all alerts were negative after 20 bp costs in every pair and
horizon. The new model also called fewer moves of at least 0.5% correctly.
