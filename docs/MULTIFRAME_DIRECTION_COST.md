# WinTrader direction and spot cost research

Completed 2026-12-17. Offline only. No downloads, trades, model promotion, or locked archive access.

## Design

The runner is `scripts/multiframe_direction_cost.py`; numeric results are in `results/multiframe_direction_cost.csv`. It trained per coin/timeframe on existing Binance spot minute archives (BTC and SOL from 2021, JUP from 2024), then tested in three advancing folds covering 2025-01-01 through 2026-02-13. 2,276,031/2,276,031 scheduled eligible predictions across 18 cells; fold-boundary targets were excluded by design, and every training target preceded its test fold. The sealed period begins February 14, 2026 and was not opened. Development walk-forward, not final or forward validation.

The three fixed variants were price-only trailing features, price plus aggressive buy/sell volume, and price plus UTC/calendar context. Direction and expected-execution-return fits are separate. Direction forecasts cover every eligible candle; flat outcomes are misses for both an up and a down call, including all controls. Intraday reference: the dashboard's transition-1 probability at 0.5 on those exact candles. Daily reference: a separate shorter 90-bar transition rule, not a currently issued Trade forecast. Reversal is also reported.

The execution simulation is spot long or cash with no leverage or overlap within each coin/frame. A long requires both an up call and a predicted gross return over the modeled cost. Entry uses the opening price one full minute after the signal boundary except on 1m, where the immediate next-minute open is an optimistic proxy; exit uses target close. Fee/slippage scenario: 10 bp fee and 2 bp assumed slippage per side, 24 bp round trip, and a separate 40 bp stress on identical orders. P&L is log-return-equivalent bp per scheduled bar; cash earns zero. The 'reference up' trading rule is a research comparison only, not what WinTrader currently trades. No order-book fills, borrow, or capital contribution were simulated. Intervals are exploratory UTC-week resamples (99.72% per reported comparison), not a lockbox or proof after all comparisons.

## Pressure variant (price + buy/sell pressure)

| Pair | Frame | Baseline → candidate | Delta pp | Hypothetical trades | Net bp/bar at 24 bp | Stress 40 bp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BTCUSDT | 1m | 48.64% → 48.85% | 0.22 | 0 | 0.000 | 0.000 |
| BTCUSDT | 5m | 49.94% → 50.89% | 0.95 | 0 | 0.000 | 0.000 |
| BTCUSDT | 15m | 50.89% → 52.28% | 1.39 | 0 | 0.000 | 0.000 |
| BTCUSDT | 1h | 51.42% → 52.87% | 1.45 | 0 | 0.000 | 0.000 |
| BTCUSDT | 4h | 51.33% → 52.26% | 0.94 | 3 | -0.065 | -0.085 |
| BTCUSDT | 1d | 49.26% → 49.01% | -0.25 | 24 | -5.662 | -6.608 |
| SOLUSDT | 1m | 48.20% → 48.00% | -0.20 | 0 | 0.000 | 0.000 |
| SOLUSDT | 5m | 49.43% → 50.00% | 0.57 | 0 | 0.000 | 0.000 |
| SOLUSDT | 15m | 51.05% → 51.45% | 0.40 | 1 | -0.003 | -0.003 |
| SOLUSDT | 1h | 50.20% → 51.04% | 0.85 | 0 | 0.000 | 0.000 |
| SOLUSDT | 4h | 48.55% → 49.16% | 0.61 | 12 | 0.218 | 0.140 |
| SOLUSDT | 1d | 49.75% → 46.80% | -2.96 | 65 | -18.034 | -20.595 |
| JUPUSDT | 1m | 43.93% → 43.90% | -0.03 | 0 | 0.000 | 0.000 |
| JUPUSDT | 5m | 48.11% → 48.55% | 0.43 | 3 | 0.060 | 0.059 |
| JUPUSDT | 15m | 49.62% → 50.51% | 0.88 | 5 | 0.033 | 0.031 |
| JUPUSDT | 1h | 49.57% → 50.56% | 0.99 | 6 | -0.101 | -0.110 |
| JUPUSDT | 4h | 49.16% → 49.41% | 0.24 | 158 | -2.509 | -3.540 |
| JUPUSDT | 1d | 52.46% → 53.94% | 1.48 | 69 | -15.681 | -18.400 |

## Decisions

- No candidate demonstrated positive returns versus cash with the uncertainty interval above zero. Zero trades is not profitability. No variant approached 60% on nearly every candle.
- BTC 5m and 15m had positive paired direction intervals, but no threshold-passing simulated trades. At 15m calendar context reached 52.34% vs 50.89%; note the price-only model already reached 52.15%.
- JUP 15m: price-only 50.57% vs 49.62% transition and 50.18% reversal; the pressure variant reached 50.51%. Under pressure, five hypothetical trades are not evidence of profitability. JUP 1h: the best tested variant reached 50.82%, below simple reversal at 51.03%; the pressure variant traded six times and lost.
- JUP daily price-only showed +3.64 bp/day after 24 bp costs, −0.89 bp/day under 40 bp stress, with a broad interval including losses. Not a deployment candidate.
- Independent Jupiter checks: 15m lead/lag 50.48% vs 50.51% nested, hourly liquidity overlay net −11.43 bp/scheduled hour vs −14.12 (less loss, not a profitable edge), and 2025 weekly reversal based on 51 opportunities did not reliably beat cash.
- Next: keep the JUP 15m price-only variant as the simplest directional candidate for one fresh comparison; do not promote it. Fix the separate production-data issue revealed in the review: synthetic gap rows may still count as observed when resampling higher timeframes. Check availability and regression tests before scoring new higher-frame forecasts.
