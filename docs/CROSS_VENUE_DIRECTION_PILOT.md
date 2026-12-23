# Cross-venue direction pilot v1

Frozen on 2026-12-16 UTC, before inspecting any candidate-feed outcomes. This
is a personal, local development experiment, not a result, historical
receipt-time dataset, production change, or trading rule. It tests one
hypothesis: a recent OKX spot move that differs from Binance adds 15-minute
direction information after controlling for the latter's own recent returns.

## Dates, markets and controls

- Use only BTC/USDT and SOL/USDT spot on Binance and OKX. A common quote
  removes the need to substitute synthetic dollar parity; report remaining
  venue/quote-basis and venue-specific last-trade effects. No JUP in v1.
- Source request and manifest whitelist: only 2025-07-01 00:00 through
  2025-12-31 23:59 UTC source bar opens (end-exclusive 2026-01-01). Train on
  Jul-Sep 2025; evaluate once on Oct-Dec 2025. All feature history, label
  start and label end must be inside their own split. No backfill past a
  boundary, post-lock dataset, alternate venue, pair, feature, or horizon.
  The configured final-test holdout remains untouched (from 2026-02-14 UTC).
- Use existing Binance 1-minute archive files for the allowed months and
  original OKX date-selected 1-minute spot candles for the same days.
  Inspect actual UTC dates rather than file names. Acquire only explicitly
  bounded source ranges; reject a file/member containing any out-of-range
  opening timestamp. Use published checksum where offered; preserve source
  URL, exact symbol, requested limits, first/last UTC opens, row counts,
  download time, format, and SHA-256 in a local manifest. Do not collect
  outcomes before committing the experiment settings.
- Binance [archive specification](https://github.com/binance/binance-public-data)
  records spot timestamps in microseconds starting 2025-01-01. Use precise integer
  decoding for the corresponding source. OKX documents its candle API opens in
  milliseconds; validate the separately downloaded archive format and UTC
  semantics (do not assume they match API metadata).
- Canonical grid uses bar close/open+1 minute with explicit UTC. Require
  finite positive prices and meaningful positive-volume traded candles.
  Reject conflicting duplicate opens, misaligned intervals, incomplete
  candles, and out-of-range rows rather than filling or using future bars.
  Valid reopen/overlap deduplication only if the records match exactly.

## Single paired comparison

- Decisions T every 15 minutes UTC. For every historical input minute,
  assume data is available **60 seconds after its close**. Consequently the
  most recent permissible close is C = T-1 minute. Mark this as an assumed
  historical availability time, never as a measured receipt time. Keep
  exactly 15 forward minutes: label is 1 iff Binance close at T+15m is
  higher than at T, otherwise 0 (flat is non-up). Neither label anchor
  enters the features. Require full continuous grid between the oldest
  feature and label completion and no future-filled rows. Keep the same
  matched origins and losses for both models, including flats.
- Model A: pooled logistic regression on asset indicator, Binance log
  returns from C-5m and C-30m to C, and trailing realized Binance vol
  (root sum of squared 1m log returns over the last 30m ending C).
- Model B: identical features/model plus **one** cross-venue feature:
  OKX log return from C-5m to C minus Binance log return over the same
  times. No level-gap features or flow, no tuning or alternative lags.
- Standardize continuous features with training means/population std only
  (constant features become zero; do not scale asset indicator). Fit each
  model once with scikit-learn LogisticRegression, exact config
  `penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, tol=1e-8` and
  intercept. Equal total training weight per asset (weight each observed
  row within each asset N/(2*n_asset)), no other weights. No post-fit
  calibration, threshold optimization, clipping other than fixed
  [1e-6,1-1e-6] for scoring log loss, or fitting on Oct-Dec. This is a
  nested proof-of-value against a local price-only baseline; it is not a
  head-to-head against WinTrader's currently served forecaster.

## Pass, fail and next step

- Report calendar opportunity count, paired rows and percentage per split
  and asset (after split-boundary purging), missing reasons and UTC-day
  support. Require at least 85% paired opportunities per asset in both
  splits and 75 jointly represented evaluation days. Otherwise mark
  inconclusive, with no alternate cohort or fallback venue.
- Primary metric: paired Brier skill in absolute points
  `mean((p_A-y)^2 - (p_B-y)^2)`, first average within asset then equal
  weight BTC/SOL. Require improvement >=0.002 (i.e., two thousandths of
  Brier loss) pooled, neither asset worse, and pooled 95% bootstrap lower
  bound >0. Bootstrap 2,000 circular seven-UTC-day blocks, using a shared
  UTC day draw for both assets and seed 20261216; preserve all observations
  within drawn days, keep the calendar fixed, truncate each draw to the
  original number of calendar days, and retain equal asset weighting.
- Report test Brier, base rate, log loss, accuracy at p>=0.5, and coverage
  by asset as diagnostics. Require pooled log loss no worse. A positive
  subtable does not pass if the preregistered pooled test fails. No trading,
  fill, costs, directional trigger, threshold search or added trials.
  Failure means keep the existing production forecast. A pass means
  candidate for forward validation, **not deployment or proof of profit**.
- Forward check is a separately authorized shadow-only run on dates after
  both freeze and lock, with both models unchanged and no outputs surfaced
  as calls. Record source event/open/close, first complete event receipt
  on a synchronized clock, gaps/reconnects, model versions and issued
  p(A)/p(B) before their outcomes. Make an observation usable only at
  max(close+60s, first verified local receipt). Historical OKX or Kraken
  bars do not contain that received-at time. Keep predictions immutable;
  later recovered bars do not retroactively become forecast inputs. Reuse
  the fixed thresholds and a new 90 completed UTC-day period with the same
  85% minimum coverage. Only then consider a separate application change.

## Practical and license notes

- [OKX historical data](https://www.okx.com/historical-data) advertises chart
  history starting July 2023. Its [selection guide](https://www.okx.com/ua-eu/help/candlestick-faqs-and-settings)
  documents symbol/date-range downloads. Actual overlap, precision, and
  export file boundaries for these requested pairs need a metadata check
  before any run. [Candle API reference](https://www.okx.com/docs-v5/en/#order-book-trading-market-data-get-candlesticks-history)
  distinguishes unconfirmed candles; exclude them. Do not automate repeated
  calls or relax date limits if the date-selected archive is unavailable.
- [OKX historical data terms](https://www.okx.com/help/historicaldata-terms-and-conditions)
  limit data to personal use, including one's own strategy development.
  Do not redistribute data or derived features, commit raw records, sell a
  product using them, or assume commercial rights; verify applicable rights
  and regional access before broader use. The [Binance archive](https://github.com/binance/binance-public-data)
  and any identity/calibration inputs must be checked for their own terms.
- [Kraken's OHLCVT archives](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data)
  are a plausible later confirmation source, **not** a replacement for OKX
  after results. The full archive also contains dates outside this whitelist;
  do not fetch it for this study. It has trade/candle time, not actual
  historical receipt. If separately approved, use a date-sliced Kraken
  study and check [market data terms](https://www.kraken.com/legal/global-terms).
- The [Bitcoin cross-market study](https://ora.ox.ac.uk/objects/uuid%3Ac124591c-2dc9-4bbb-90a8-ebc4d7f2caf8)
  motivates the hypothesis, but is at a much shorter scale and identifies
  fee-dependent lead/lag. It is not evidence of 15-minute WinTrader skill.



## Executed once: 2026-12-16 UTC

Frozen settings above, no tuning after outcomes. Official OKX
`GET /api/v5/public/market-data-history` module 2 returned symbol/date-limited
CDN listings for spot BTC-USDT and SOL-USDT. Since OKX file boundaries are
UTC+8, the valid files covered 2025-07-01 16:00 to 2025-12-31 16:00 UTC
(end exclusive); the small missing edges count against coverage. Audited
all 70 OKX ZIPs (15,480,119 compressed bytes) and 12 pre-existing Binance
month ZIPs without opening outside requested dates. OKX opens decoded as ms,
Binance as us. A synthetic time-gating check confirmed closes received at
T do not enter the feature vector, and dropping an eligible input skips it.
Research archives and exact checksums are local; no records were published.

| Asset | Paired test rows | Baseline accuracy | Augmented accuracy |
| --- | ---: | ---: | ---: |
| BTC | 8,798 | 52.07% (4,581) | 51.97% (4,572) |
| SOL | 8,798 | 51.16% (4,501) | 51.15% (4,500) |
| Pooled | 17,596 | 51.61% (9,082) | 51.56% (9,072) |

Coverage by asset: train 8,766/8,828 (99.30%), test 8,798/8,828
(99.66%), across 92 joint test UTC days. Pooled Brier 0.25012865 baseline
versus 0.25013307 augmented. Paired improvement -0.00000442; 95% block
bootstrap interval [-0.00002477, +0.00001631]. Pooled log loss rose from
0.69351016 to 0.69354065. Neither the accuracy target of 60% nor the
prespecified minimum was reached. **Reject this cross-venue candidate;**
do not deploy, retune or forward-test it on this evidence.

Replay using `python -B scripts/cross_venue_direction_pilot.py` from the
project root with this private archive manifest and the existing Binance
development files. Set `WINTRADER_CROSS_VENUE_DIR` to the manifest/OKX ZIP
directory if it is not in its original local research location. No released
holdout, prospective timestamp, profitability or production performance
claim, and zero new traded trials.
