# JUP order-book replay: decision report

Use this sheet after running the frozen protocol in [source preflight](JUP_ORDERBOOK_PREFLIGHT.md).
This is historical research, not a new live forecast or an executable return.

## Exactly what call is scored

At **12:00:00 UTC** on a test day, predict whether the same OKX JUP-USDT spot close at
12:05:00 is strictly higher than the close at 12:00:00. The latter labels the outcome;
it is **not** an assumed available entry quote.

| Item at the 12:00 origin | Latest information admitted |
|---|---|
| Candle features | 11:59 close (native bar opened 11:58), because closed candles get a 60s lag. |
| Reversal | Up if the observed 11:54→11:59 close move was non-up; otherwise non-up. |
| Top-five book | Event in 11:59:30–11:59:55, inclusive, with valid reconstructed book. An 11:59:52 event is assumed available at 11:59:57. |
| Outcome only | 12:00 close (native bar opened 11:59) compared with 12:05 close (opened 12:04). |

Pulse also counts exact flats as non-up in the main binary metric. Call up at a score
strictly above 0.5, and count flats as misses in a separately labeled directional-call
diagnostic. A rounded displayed probability must never determine the call. Verify any
fixed 60/40 subset against the price model, training prior and reversal **on the same
subset**; report booked calls divided by scheduled JUP opportunities, not just detected
rows. Absence of a valid book is missing, not a zero-imbalance quote and not cheap coverage.

## Report to fill

- **Verdict:** Inconclusive / Failed research gate / Passed historical research gate.
  If no qualifying input or no fit, say so and leave all performance numbers blank.
- **Data and coverage:** Local manifests and provenance, assumed lags (not receipts),
  usable / scheduled fit and test origins for each coin, common test-origin dates,
  number of represented UTC weeks, and reasons for missing/gapped/stale rows.
- **Main gate:** Equal-asset Brier gain (baseline minus candidate), each asset’s gain,
  paired weekly interval and its exact population (all paired-within-asset vs common
  origins), and equal-asset log-loss gain. State which predetermined criteria passed;
  never pool only favorable assets. Highlight if performance differs on common origins.
- **JUP at 0.5:** n, up / down / flat counts, Brier and log-loss for both probability
  models, and direction accuracy for candidate, price-only logistic, training-prior
  majority, and lagged reversal on the same origins. Report 0.5 model-score ties.
- **Practical diagnostic, not a trading gate:** Fixed 60/40 calls, coverage vs all
  scheduled JUP origins, up/down call counts, exact flats, direction hits with flats as
  misses, matched baseline hits and paired weekly intervals. On these same forecast
  timestamps, describe realized move sizes in fixed bins (flats, under 5 bp, 5–20 bp,
  20–50 bp, 50 bp or more). Never select calls using the realized bin. If too thin or
  one-sided, say “insufficient evidence,” even if a point accuracy exceeds 60%.
- **Next action:** Do not trade or promote. Even a pass only supports a separately
  approved prospective shadow study with actual receipt times, gap logging and,
  if utility is eventually tested, executable entry/exit times and spread/slippage.

## Worked example: old Binance alerts, not a result for this OKX experiment

The read-only [JUP label audit](../scripts/jup_direction_label_audit.py) replayed already
recorded pre-holdout Binance surge alerts, with no new fitting. Among 37,547 one-minute
alerts, 1,540 were exact flats and 53.02% moved less than 20 bp including flats.
Ridge accuracy was 51.41% vs 52.61% always non-up when flats were counted as non-up,
but 51.46% vs 50.58% on nonflat alerts. These are different questions. Even on 4,236
one-minute moves of at least 50 bp, ridge was 51.72% vs the old model’s 52.15%. On 466
hourly moves of at least 50 bp, ridge was 51.72% vs reversal’s 57.30%.

This example shows why the main probability score, directional accuracy, coverage,
and movement scale belong on separate lines. None of these Binance figures predicts
how the OKX spot-book test will score.

