# JUP order-book replay: source preflight and fixed next test

## Verified, no outcomes examined

- OKX's [official historical endpoint](https://www.okx.com/docs-v5/en/#public-data-rest-api-get-historical-market-data),
  `GET /api/v5/public/market-data-history`, lists 400-level books with
  `module=4&instType=SPOT&instIdList=JUP-USDT&dateAggrType=daily`; begin/end
  are inclusive UTC dates for this module. Monthly aggregation was rejected.
  All nine July 1-9 and all nine December 1-9, 2025 spot files are present in
  the listings. The same dates are also listed for JUP-USDT-SWAP (query
  `instType=SWAP&instFamilyList=JUP-USDT`), but this test uses **spot only**.
- Checked one exact member, [OKX JUP-USDT spot, 2025-12-01 UTC](https://static.okx.com/cdn/okx/match/orderbook/L2/400lv/daily/20251201/JUP-USDT-L2orderbook-400lv-2025-12-01.tar.gz).
  HTTPS Range `bytes=0-524287` returned 206 with a 524,288-byte body out
  of 25,094,798 compressed bytes. Decompression was capped at 2 MiB.
  It contains a `.data` JSON-lines member whose full uncompressed size
  is 183,573,708 bytes. Reading stopped in the prefix; nothing was stored.
- Inspected records have `action, asks, bids, instId, ts`. Initial
  `snapshot` had 400 price levels per side; each level is a 3-item array.
  Following `update` records had sparse changes, sometimes one side only.
  `ts` was a string containing Unix milliseconds in the named UTC day.
  No sequence, checksum or subscriber receipt field appeared in inspected
  rows. Equal-time file order may be used for replay but cannot prove
  lossless order or historical real-time availability. Confirm complete
  tuple/update semantics before scoring; do not infer field meanings from
  position alone.
- Bybit's [spot listing](https://quote-saver.bycsi.com/orderbook/spot/JUPUSDT/)
  offered 247 named 2025 files (Apr 29-Dec 31) and its [linear listing](https://quote-saver.bycsi.com/orderbook/linear/JUPUSDT/)
  365 (Jan 1-Dec 31). Those are independent options, not substitutions
  after OKX results. No Bybit archives were fetched.

## Frozen plan before further downloads

1. **Bound data and memory.** Check official date-only manifests first
   for OKX BTC-USDT, SOL-USDT, and JUP-USDT spot coverage. Only use Jul-Sep
   2025 for fitting and Oct-Dec 2025 for evaluation, UTC; features and
   targets must stay inside each split. No locked interval, no
   perpetual/spot mixing, no outcome-dependent backfill. First prove the
   parser on a single day per asset, with no scoring. Verify instrument,
   exact UTC bounds, chronological deltas, tuple semantics, positive
   prices, valid sizes and a noncrossed book. Start or reset with each
   full snapshot; do not reconstruct missing states from a later snapshot,
   interpolate, or silently repair disordered inputs.
2. **Keep only what is needed.** Process one bounded daily TAR stream at
   a time, capped by archive size and metadata checksum where available.
   Read snapshot and intervening deltas sequentially; do not try to
   start decoding at an arbitrary compressed byte offset. Record each
   input hash, archive size, event window and malformed/gap/stale counts.
   Retain only minute origins' top-five bid/ask sums, timestamp and
   health flags, never raw levels or decompressed files. Book capacity is
   visible quoted liquidity, not executed volume or market intent.
3. **One pooled experiment.** Per the repo's bar on new single-asset
   direction tuning, use BTC/SOL/JUP together; report JUP separately
   without fitting a JUP-only model. Predict the strictly positive
   five-minute OKX spot close-to-close move at nonoverlapping UTC
   five-minute origins. Compare one pooled logistic baseline (asset
   intercept, lagged own-market 5m and 30m log returns, lagged trailing
   30m realized volatility) to the same model plus one variable:
   `(bid_qty_top5 - ask_qty_top5) / (bid_qty_top5 + ask_qty_top5)`.
   Give completed minute bars a 60-second historical lag; use the
   latest valid book event at least 5 seconds before issue and no
   older than 30 seconds, with no interpolation. These lags are
   assumptions, not historical receipt times. Use train-only scaling,
   equal asset weights, logistic L2 C=1, 0.5 direction threshold and
   no retuning. Treat flats as non-up in both models, and score both
   only on exactly the same paired origins. Show the unchanged
   prior-only and reversal rates as diagnostics, not as alternate
   models to optimize. The repo's recorded pressure study had no
   eligible JUP rows at its initial export, and the earlier cross-venue
   candle test measured a different predictor; neither certifies this feed.
4. **Reject by default.** In each split require at least 85% eligible
   paired coverage per asset, and at least 75 test UTC days with all three
   assets. Stop inconclusive if the preflight cannot establish these
   conditions within an explicit download budget. Compare paired
   Brier first, equally weighted across assets; require at least
   0.002 absolute improvement, no asset worse, a positive lower bound
   from a paired seven-day-block bootstrap, and no pooled log-loss
   regression. Report directional accuracy, including against the 60%
   goal, without changing thresholds or selecting favorable bins.
   No trades, live promotion or collector. A historical pass is only
   grounds for a separately authorized shadow test with actual first
   local receipt clocks, feed delays and outages. Keep data personal
   and local as required by [OKX historical-data terms](https://www.okx.com/help/historicaldata-terms-and-conditions);
   do not assume commercialization or redistribution rights.

