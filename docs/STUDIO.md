# Forecast Studio

The [15m forward test](FOCUS_15M_FORWARD.md) has an independent collector and
scorecard. Its link appears in the desktop preview header after registration.
The rest of the preview reads the live record in `data/pulse.sqlite`.

The [significant-move study](SIGNIFICANT_MOVES.md) compares forecasts of
absolute moves of at least 0.5% and closes outside adaptive-1. The desktop
preview includes the historical model comparison and a per-candle replay.

The [historical comparison](STUDIO_BACKTEST.md) found that the experimental
range adjustment missed more closes than adaptive-1. Keep the published
range as the reference. No Studio model was promoted.

Double-click **Preview Forecast Studio.cmd** for the [desktop preview](http://127.0.0.1:8796/studio).
It reads a snapshot using the database file timestamp. New shadow records require
a future deployment. The existing site on 8792 remains separate.
The recorder and browser use the same project-relative `data/pulse.sqlite`.
Check the **Wintrader Site** scheduled task's working directory before running
a trial, copying a database or interpreting a local score. Never combine
independent SQLite ledgers by overwriting one with the other.

## Reading a scorecard

Choose BTC, SOL or JUP and a window. All timestamps on screen are local.
Each origin is the UTC close used to forecast the next close. A gap stays
missing. Only first issues within ten seconds with known outcomes contribute
to scores. Availability divides timely forecasts by the elapsed slots in the
whole selected window, including time before recorder startup. The chart,
portfolio calculator and relative comparison use at most 720 settled calls
per coin. The scorecard uses all eligible calls in the selected window.

- Pulse scores a strict increase. Flat closes are non-up. The changed-only
  percentage is descriptive since flats are unknowable at issue.
- The base probability starts at 50% with one prior observation per side
  and updates using settled calls in the chosen window. Reversal flips
  the previous observed up/non-up outcome on matching consecutive candles.
  Brier loss is the mean squared probability error. Lower is better.
- Calibration uses ten equal-width probability bins. The accuracy difference
  interval uses 1,000 resamples of UTC days after 14 observed days. Small
  samples and shared market events limit interpretation.
- Adaptive-1 covers 15m, 1h and 4h. The interval loss is relative width plus
  ten times the relative miss. Studio-1 waits for 60 settled reference
  errors before comparing adjusted endpoints. See [trial rules](RESEARCH_LOG.md).
- Touch rates use observed candle highs and lows with a matching close.
  Intrabar data does not establish the order of high and low or attainable
  fills. The movement bins use one and two times the larger of 20 bp and
  the previous 48 candles' mean absolute return. Five-class Brier is the
  sum of squared class errors averaged over calls. Precision and recall
  merge the two upward and two downward bins separately. They cannot be
  compared directly with moves-2's fixed 50 bp target.
- Portfolio scenarios reuse simultaneous returns and subtract the entered
  round-trip cost once on each initial amount. No leverage, rebalancing,
  funding or market impact is simulated. Target touches use the selected
  coin's latest closed reference price for one candle, independent of the
  portfolio hold. Missing data is excluded.
- The book view tracks the largest bids and asks within 20 price levels.
  The scanner summarizes observations, without recommending positions.
  The question tool uses local TF-IDF retrieval to select a scorecard
  explanation. Questions stay on this computer. Browser alerts require
  the page to remain open. Background tabs may throttle updates.

## Verification and recovery

In PowerShell from the installation root, using Python 3.11 with the README
dependencies installed, run

```powershell
$env:PYTHONPATH = "$PWD\src"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check src tests
.venv\Scripts\python.exe -m mypy
.venv\Scripts\python.exe scripts\studio_trial.py
```

The last command reads the ledger without writing to it. Before 29 March
2027 it only returns collection status. Run the final comparison once after
settlement. No model is automatically promoted. `requirements-windows.lock`
records pinned packages present in the tested Windows environment, including
the CPU build of PyTorch. Install that build using the CPU index in the CI
workflow before restoring the remaining packages. This is an environment
snapshot, not a portable cross-platform lock.

Set `$env:STUDIO_PORT = "8796"` for preview tests. Run `node tests/studio_browser.cjs` with Playwright and Chrome installed and
the site running with recorded history. It checks 1280px and 390px layouts
and writes screenshots under reports. Tests use the loopback server only.

The site checks hourly for a daily SQLite snapshot in `backups/recorder`,
retaining 14 UTC dates by default. The ML scheduler's archive also handles
nested SQLite files through online backup. Keep a second copy on another
disk. For recovery stop the site, preserve the current database and sidecars,
verify the chosen snapshot with SQLite `PRAGMA integrity_check`, then restore
into an empty data location and check forecast counts before restart.
