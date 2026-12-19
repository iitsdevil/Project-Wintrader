# 15-minute forward test

This desktop trial measures **new** next-close forecasts for BTCUSDT,
SOLUSDT and JUPUSDT. It records what each model would flag without sending
notifications or placing orders. It uses its own public Binance spot feed,
model files and SQLite ledger. The installed recorder, its task and
`pulse.sqlite` are independent of this trial.

## Check progress

Open **15m Forward Test.cmd** in the desktop checkout and choose **1**.
The self-contained [scorecard](../reports/focus15-forward/index.html)
works locally without a server. If the desktop preview is open, follow
**15m forward test** in its header or use the [preview route](http://127.0.0.1:8796/forward-15m).
The historical slider and the rest of the desktop snapshot retain their original dates.

- Choose a coin or all three. Each coin at a particular close counts once
  regardless of how many models are compared. A missed slot is an absent
  forecast. A missed move is a significant return that a model failed to flag.
- The first decision is scheduled for **2026-12-19 19:00 UTC**. Its outcome
  is due at 19:15 UTC. The last decision is at 18:45 UTC on **2027-02-13**.
  The collector exits after the final settlement at 19:00 UTC. Full coverage
  would mean 5,376 intervals and 16,128 coin forecasts over 56 days.
- While monitoring, the page and heartbeat refresh about every 30 seconds.
  **Retrying** indicates a feed or storage delay. **Update overdue** means
  the status file is older than 100 seconds. Check the timestamp before
  interpreting results.
- Windows must be awake, connected and signed in. After a reboot the trial
  resumes at your next Windows sign-in. Choose **3** to stop deliberately.
  This pause survives sign-in. Choose **2** to clear it and resume, or to
  restart after a crash. Switching away from the desktop branch stops the
  collector. Keep this checkout available for the trial.

## Automatic resume

The current user's Startup folder contains one shortcut named
`Wintrader Desktop 15m Trial.lnk`. It launches the desktop environment's
`pythonw.exe` with `scripts/focus15_resume.py`. The launcher checks the
branch, existing ledger, stop marker and model fingerprint. It skips
duplicates and never starts a new trial. The installed app and scheduled
tasks are independent. After the last settlement the shortcut does not
start another collection period.

To disable automatic resume, open `shell:startup` in Windows and remove
only that shortcut. To reinstall it, run `.\scripts\install_focus15_startup.ps1`
in PowerShell from this checkout. The shortcut does not run before sign-in
or wake the computer. When Windows was offline, only outcomes for existing
forecasts can be recovered. Unissued slots remain visible as gaps.

## Daily reports

Choose **4** in the launcher or select **Daily reports** on the scorecard.
The [latest daily report](../reports/focus15-forward/daily/index.html)
includes date and coin selectors and a CSV download. It compares the
focused detector with Surge-1 and the other standard models. The second
table compares the two watch rules. Each table includes accuracy, false
alarms, false positive rate, alerts, hits, missed moves, precision and recall.

Each UTC day gets a dated HTML and CSV file. Results update as forecasts
settle. A forecast made at 23:45 UTC belongs to that day even though its
target is midnight. An ended day with unresolved outcomes is marked
**Awaiting outcomes**. Days with missing forecasts retain their missed slot
counts. The first and last day cover only the scheduled part of the day.
The collector rebuilds the archive from the ledger after sign-in.

The CSV reports ratios on a 0–1 scale. The last two columns show the
focused accuracy minus the comparison accuracy in percentage points and
the comparison's false alarms minus the focused count. Positive values
favor the focused model. Low false alarm counts can accompany missed moves,
so check recall alongside accuracy. Reports stay local.

## How results are counted

An event means the absolute close-to-close return is at least 0.5%, including
both boundary values after rounding to 12 decimal places. Highs and lows alone
do not qualify. An alert followed by a quiet close is a false alarm. Accuracy
includes correctly unflagged quiet candles. Use the always-quiet row to see
how misleading accuracy alone can be when large moves are rare.

- **Precision** is hits divided by alerts. **Recall** is hits divided by all
  significant moves. **False positive rate** is false alarms divided by quiet
  candles. Missing denominators display a dash. Brier is the mean squared
  error of the event probability and lower values are better.
- The primary comparison uses each coin's frozen focused cutoff against
  Surge-1. The focused probability is the equal average of the intrabar and
  new tree probabilities. Standard alerts require a score strictly above the
  corresponding 90th percentile from November and December 2025.
- Compare watch totals separately. Focused watches include focused standard
  alerts or a focused score above the prior rolling 80th percentile. Previous
  watches include Surge-1 standard alerts or a blend score above its prior
  rolling 80th percentile. The previous blend averages Surge-1 and intrabar.
  Watch cutoffs exclude the current score and cover 1,344 prior 15m scores.
  All forecasts retain the 2026 models and frozen standard cutoffs across
  the January boundary.
- Intrabar, previous blend, Moves-2, trailing Studio frequency and regime
  frequency are additional references. Their standard cutoffs come from the
  calibration rows of the previous [breakout replay](BREAKOUT_DIRECTION.md).
  These are shadow reconstructions. No installed predictions are read.
- All models and three coins must be present in one transaction within ten
  seconds of the origin. Only fully closed spot minutes through that origin
  enter the features. Up to 36 days of candles, starting no earlier than
  November 15, 2026 UTC, initialize the rolling features. Warm-up scores
  never enter the ledger. A missed forecast cannot be backfilled. An existing
  forecast can settle late using precisely the original target close.

Treat interim comparisons as descriptive. Check counts on each coin,
coverage, recall and false alarms together before interpreting a gain.
No model is automatically promoted when the trial ends.

## Files and reproducibility

Generated files stay in this checkout and are ignored by Git.

| File | Contents |
|---|---|
| `data/focus15-forward.sqlite` | Registration, matched forecasts, exact issue times, thresholds, target prices and outcomes |
| `reports/focus15-forward/metrics.csv` | All settled scores by coin and pooled |
| `reports/focus15-forward/daily.csv` | UTC forecast date, coin, model, alerts, hits, misses, false alarms, accuracy and probability error |
| `reports/focus15-forward/daily/YYYY-MM-DD.html` | Dated daily scorecard with coin filters |
| `reports/focus15-forward/daily/YYYY-MM-DD.csv` | Daily comparisons by coin and across all three coins |
| `reports/focus15-forward/status.json` | Heartbeat, schedule, counts and protocol fingerprint |
| `reports/focus15-forward/scores.json` | Metrics, current calls and results for the last 12 settled intervals |
| `reports/focus15-forward/collector.log` | Start, issue, resolution and error log |

The database rejects updates and deletes to its registration, issued calls
and outcomes. The process checks its model, thresholds and scoring code
fingerprint at startup and each cycle. A mismatch stops collection to avoid
combining versions. Preserve the ledger and restore the registered version
before resuming. Never overwrite it with a different run.

From the desktop root, the following commands inspect the registration,
start a foreground worker or request a graceful stop. The launcher starts
the same worker in the background.

```powershell
.venv\Scripts\python.exe -B scripts/focus15_forward.py status
.venv\Scripts\python.exe -B scripts/focus15_forward.py run
.venv\Scripts\python.exe -B scripts/focus15_forward.py stop
```

The regression tests use isolated fixtures and, when the desktop replay caches
are present, compare probabilities and tier decisions with a saved historical
origin. The browser test expects the desktop preview on port 8796 and a
registered trial. It never starts a collector.
