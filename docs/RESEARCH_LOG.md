# Research log

Everything that has been tried to find a tradable edge, in order, with the number of
trials each study added. **Every future experiment is appended at the bottom with its
trial count.** The count matters: the Deflated Sharpe Ratio discounts a result by the
number of variants tried, so an unlogged trial makes every later result look better
than it is.

- **Trials so far: 1,628 including prospective comparisons.**
- **Best Deflated Sharpe Ratio so far: 0.01** (the gate is 0.5).
- **Status: single-asset direction tuning is closed** (see "Conclusion").

A *trial* is one traded variant of a model or rule on one asset and horizon, evaluated
after costs on development data. Reference rows that repeat an already-counted variant
are not counted twice. Later studies also report desktop observations
after the locked period. The final-test holdout (2026-02-14 to 2026-11-15)
has never been evaluated.

## What was tried

Assets: BTC/USDT, SOL/USDT, JUP/USDT. Horizons: 1h, 4h, 1d, 1w. Costs: 5 bps taker fee
and 2 bps slippage per side, plus funding. Baselines: buy-and-hold, volatility-targeted
buy-and-hold, MA crossover, last-bar reversal, random.

| # | Study | Question | Trials | Best Sharpe after costs | Result file |
|---|---|---|---|---|---|
| 1 | `ablation` | Which feature groups help: returns only, plus each group, all? | 72 | 0.17 | `results/ablation.csv` |
| 2 | `selection` | Does per-fold feature selection (top-N by SHAP) help? | 18 | 0.10 | `results/selection.csv` |
| 3 | `deadzone` | Do cost-aware labels (ignore moves smaller than k x ATR) with a threshold chosen on earlier folds help? | 18 | 0.33 | `results/deadzone.csv` |
| 4 | `models` | Logistic regression, LightGBM (raw, Platt, isotonic), stacked blend | 60 | 0.60 | `results/models_direction.csv` |
| 5 | `sequence` | A GRU with multi-horizon outputs against LightGBM | 12 | 0.61 | `results/models_sequence.csv` |
| 6 | `regime` | Regime as a feature, or one model per volatility regime | 12 | 0.43 | `results/models_regime.csv` |
| 7 | `tuning` | Optuna hyper-parameter search nested in each fold | 6 | 0.29 | `results/models_tuning.csv` |
| 8 | `stable` | Only features whose importance is stable across folds | 6 | 0.14 | `results/models_stable.csv` |
| 9 | `backtest` | The Phase 4 engine: 2 training windows x 2 sizings x 6 entry bands x 12 asset/horizons | 288 | 1.01 | `results/backtest_strategies.csv` |
| 10 | `execution` | Trade less: hysteresis, minimum hold, expected-move-vs-cost filter; rule chosen on earlier folds | 288 | 0.31 | `results/execution.csv` |
| 11 | `orderflow` | Do taker buy/sell volume features (spot and perpetual) improve the forecast? | 9 | -0.27 | `results/orderflow.csv` |
| | **Total** | | **789** | | |

"Best Sharpe" is the best single variant in hindsight, out of the trials in that row.
Buy-and-hold over the same bars had a Sharpe of about 0.5 for BTC and SOL. The 1.01 in
row 9 is a JUP 1h variant that traded 45 times in four folds; its Deflated Sharpe
Ratio is 0.0002.

Two studies are not direction tuning and are not counted as trials: `snr` (a sanity
check that a planted signal is detected in proportion to its strength) and
`volatility` (the volatility model against GARCH(1,1) and trailing volatility).

## What failed and why

1. **The direction forecast is real but small.** BTC 1h is right 53.3% of the time out
   of sample (standard error 0.3%), SOL 1h 52.3%. At 1d and 1w the models are no
   better than the base rate. No leakage flag was ever raised.
2. **Costs dominate.** The primary strategy on BTC 1h has a Sharpe of +0.43 before
   costs and -7.13 after, because it turns over about 4,300 times its capital a year.
   All 12 primary configurations fail to beat the baselines after costs.
3. **Trading less dilutes the edge.** The 1h forecast is informative for about one
   hour. Holding longer to save fees cuts turnover up to ten times (BTC 1h: 4,335 to
   443) but the Sharpe only improves to -0.72 when the rule is chosen without
   hindsight. No asset or horizon has a positive result that way.
4. **More model does not help.** Feature selection, stable selection, tuning, regime
   models, a GRU and a stacked blend all land within noise of the default LightGBM.
5. **More features did not help.** Order-flow features lowered the Brier score in 3 of
   9 cases, all within noise; the pre-set rule required 8 of 9. Cost-aware labels did
   not produce a variant that beats the baselines.
6. **The few "winners" are what chance produces.** Out of 789 trials, 12 beat every
   baseline nominally: 11 on JUP, which has four folds of history and a falling
   price that makes buy-and-hold easy to beat, and one weekly SOL model. The
   highest Deflated Sharpe Ratio among all trials is 0.01 (a weekly JUP model,
   scored when the trial count was still 204); in the backtest and the execution
   study it is 0.0004.

What does work: the forecasts are calibrated. Five models (BTC 1h and 4h, SOL 1h and
4h, JUP 1h) beat the base rate, cover about 80% of outcomes with their 10%-90% band and
have a calibration error below 0.03. They are served as forecasts, labelled as having
no demonstrated trading edge. See `docs/model_cards/`.

## Conclusion

**Single-asset direction tuning is closed.** Eleven studies and 789 trials on three
assets agree: there is a small, short-lived directional edge that does not survive
realistic costs, and neither better models, more features, cost-aware labels nor
slower trading changes that. Further variants of the same idea mostly add trials,
which lowers the credibility of anything found later.

The closed studies live in `src/wintrader/research/archive/`. They refuse to run
unless `research.allow_single_asset_direction_tuning` is set to `true` in the config.
That flag is the owner's explicit override. A run made with it must be logged below.

Ideas that are **not** closed, because they are a different question:

- ranking many assets against each other (cross-sectional), rebalanced slowly;
- open-interest and long/short features, once several months have been collected;
- using the volatility and quantile forecasts for sizing and risk;
- new data that is not a transformation of price and volume.

The final-test holdout is opened once, on a final design, and only when the owner asks.

## 2026-12-14: spot only

From this date the project targets **spot trading only**: long-only strategies, Binance
spot fees (10 bps per side, standard account, plus 2 bps slippage) and no funding
cost. Futures data (funding, open interest, basis) is still used as forecast *input*.
Every result above was computed with perpetual-futures costs (5 bps, shorts allowed,
funding charged); they are not re-run, and they would not improve with higher fees
and no shorting. Any future trading result uses the spot settings.

## 2026-12-14: news (GDELT)

**Timing (`research --step news_events`, `results/news_events.html`).** Five large news
events (FTX, the fake SEC ETF post, the Bybit hack, the US crypto-reserve post, the
10 October tariff crash), BTC/ETH/SOL at 15-minute resolution. GDELT showed the stories
93 to 374 minutes after the first report, and on the fake-SEC day its count rose before
the post because ETF coverage was already building. The first price reaction was mostly
over within the hour: acting at GDELT time bought SOL after the reserve jump (then
-8%) and sold ETH after the Bybit drop (then +2.8%). Conclusion: free news counts are too
slow to call short-term direction. Descriptive, no trials.

**Volatility (`research --step news_vol`, `results/news_vol.csv`).** Crypto-news
attention (one GDELT raw file per day at 16:00 UTC, 2021-01-01 to 2026-02-13, 1,851 days;
GDELT's search API refused every request that day) added to the volatility model, same
folds with and without. Rule fixed before the run: QLIKE lower in at least 8 of 9
asset/horizon cells. Result: **5 of 9, not adopted**; the `news` feature group stays off.

| | 1h | 4h | 1d |
|---|---|---|---|
| BTC | worse (+0.6%) | better (-0.8%) | better (-1.2%) |
| SOL | worse (+0.2%) | equal (-0.0%) | better (-0.9%) |
| JUP | equal (+0.0%) | better (-0.2%) | worse (+5.0%, 4 folds) |

A daily reading cannot help the next hour. At 4h and 1d BTC and SOL are slightly better,
but no fold-level difference is significant (largest |t| 1.4) and the squared error is
not better anywhere. These are forecast-quality comparisons, not traded variants: no
trials are added.

**Live headlines** from five RSS feeds are shown on the website from this date and stored
with the time each was first seen (`news.store`), so they can be tested later on live
data. They are not used by any forecast.

## How to add an entry

Before running: write down the question, the grid and the decision rule. After: add a
row to the table (or a new table for a new line of work), update the trial total at
the top, and say plainly whether the rule was met.

| Date | Study | Question and pre-set rule | Trials added | Total | Outcome |
|---|---|---|---|---|---|
| 2026-11-16 | `execution` | Does trading less leave an edge? Read the `nested` result only. | 288 | 780 | No positive nested result. |
| 2026-11-16 | `orderflow` | Enable the group only if Brier improves in at least 8 of 9 cells. | 9 | 789 | 3 of 9. Group stays off. |
| 2026-11-17 | `sizing` | Long-only BTC sized by forecast volatility (targets 20/30/40%, horizons 1h/4h/1d, rebalance band 0 and 10%). USEFUL only if Sharpe AND drawdown beat buy-and-hold at every target and Sharpe beats a constant position of the same average size. | 18 | 807 | Not useful at any horizon. See below. |

## Risk sizing (not direction research)

`wintrader research --step sizing`, `results/sizing.csv`, development data, after costs,
primary rebalance band 10%. Buy-and-hold BTC over the same bars: Sharpe 0.54, maximum
drawdown -67%.

| Volatility forecast | Target | Sharpe | Max drawdown | Turnover (x capital / year) | Realised vol | Constant-size benchmark: Sharpe / drawdown |
|---|---|---|---|---|---|---|
| 1d model | 20% | 0.31 | -32% | 49 | 22% | 0.54 / -40% |
| 1d model | 30% | 0.41 | -41% | 50 | 32% | 0.54 / -53% |
| 1d model | 40% | 0.43 | -51% | 35 | 40% | 0.54 / -61% |
| 4h model | 30% | 0.20 | -48% | 249 | 34% | 0.53 / -57% |
| 1h model | 30% | -0.18 | -60% | 418 | 38% | 0.54 / -62% |
| trailing (naive) | 30% | 0.20 | -49% | 91 | 32% | |

- **Sharpe is lower than buy-and-hold in every case.** Scaling down when volatility is
  forecast high did not improve the return per unit of risk; the rebalancing costs
  and missed rebounds outweigh it.
- **Drawdowns are smaller, and with the 1d forecast smaller than simply holding
  less.** At a 20% target the drawdown is -32% against -40% for a constant position of
  the same average size. That is the one thing the volatility forecast buys.
- **The 1d forecast hits its target** (realised 22 / 32 / 40% for targets 20 / 30 / 40%)
  and beats trailing volatility at every target. The 1h and 4h forecasts trade far too
  much to be used this way.
- Verdict by the pre-set rule: not useful as a way to beat buy-and-hold. It is a
  drawdown-control tool with a cost in Sharpe, and is offered as such in the risk
  tool (`GET /risk/{symbol}`), never as a signal.

## 2026-12-14 · Fixed transition reference and event windows

10 additional cost scenarios, one fixed untuned long-on-up rule on two symbols
and five horizons. Total 817. All net means negative at 20 bp per round trip.
No model promotion. Descriptive publication windows add zero trading trials.
See [methods and limitations](PULSE.md).

## 2026-12-14 · Order flow and price impact

110 additional variants. Four fixed estimators × three symmetric thresholds ×
ten asset/horizon pairs, less ten already counted price-only unrestricted rows.
Total 927. Costs and nested time slices are sensitivity checks on identical
rules. No direction tuning or promotion. Only one full-period variant had a
positive net mean at 20 bp and it produced seven longs. Recent data after the
lock is a separate monitoring comparison with the same rules. The top-20
depth direction check is observational. See [methods](PULSE.md).

## 2026-12-14 · Three-way forecast and JUP extension

Added 170 trials, total 1,097. Each moves version scores three candidate
rules on BTC and four on each of SOL and JUP across five horizons. Count
all 110 cases over both versions including rules without any up calls.
The JUP flow extension adds 4 × 3 × 5 = 60. Year slices and monitoring
windows repeat the same rules. The first version could predict certainty
when no rare move occurred in 360 bars. Version two adds a half count per
class and reports breakout frequency. Neither changed the trading decision.
The BTC sign feature worsened Brier loss relative to regime alone in every
SOL and JUP full-period comparison. See [details](PULSE.md).

## 2026-12-14 · Strong move watch

Added 15 trials, total 1,112. One pooled classifier rule per horizon scored
on three pairs, including hypothetical long entries on upward alerts.
Time slices repeat those trials. The volatility comparison is undirected.
All 15 aggregate annual and all 15 recent long means were negative after
20 bp round trip. Keep this research display independent of Buy.
See [method](PULSE.md) and [scores](../results/surge.csv).

## 2026-12-14 · Pooled direction regression

Added 45 trials, total 1,157. Three entry rules (all bars, existing
alerts, selective alerts) on three pairs and five horizons. Each takes
only positive scores for the hypothetical long test. Reference rules
compare signs only. Historical accuracy on non-flat alerts improved by
2.70 percentage points over the original watch but only 0.44 points
over reversal. Correct large moves fell from 29,665 to 28,248. No change
to live decisions. See [direction comparison](../results/direction.csv).

## 2026-12-15 · Breakouts and costs

Added 15 trials, total 1,172. One filter per pair and horizon, repeating
the previously counted positive-score baseline. Run scripts/edge_replay.py
after scripts/direction_replay.py. Results in results/edge.csv and
per-origin scores, targets and returns in reports/edge.

Within each pair and horizon, group positive scores by strength (>0.10),
watch status, trailing 4 versus 48 bar absolute return averages and the
preceding 20-bar range. Separate upside and downside closing breaks,
rejected highs, rejected lows and inside bars in that priority order.
Require 100 positive examples from earlier calendar months, excluding
targets reaching the next month. Freeze on development history for the
recent comparison. Enter if mean return less one standard error exceeds
20 bp. This heuristic ignores serial dependence. Stress costs change
net averages only. Drawdown compounds consecutive filtered trades within
each series from unit equity at 20 bp. Assume immediate close fills.

Only SOL qualified, with 52 entries on 15m and 23 on 1h. Both lost
after costs. No recent entries. The historical feeds here contain no
order book snapshots. Keep the filter experimental.

## 2026-12-15 · Indicator projection and error ranges

Zero additional traded variants. Run `python scripts/projection_check.py`
after the surge inputs. The check samples roughly 120 evenly spaced
development origins per coin and timeframe, skipping incomplete windows.
Each prediction refits on 722 closed bars. Its interval uses the last
100 signed forecast errors divided by trailing 48-bar mean absolute
returns, then rescales to current volatility. The live panel evaluates
100 prior outcomes within that same history, each with earlier neighbors
and calibration errors only. This is a retrospective check, not a live
issuance log. Reversal counts a flat preceding candle as a miss.

In [the sampled replay](../results/projection_check.csv) 1,316 of 1,717
closes fell inside the range. Direction was correct 885 out of 1,681
times excluding flat outcomes or predictions. Mean absolute relative
error beat an unchanged close in 7 of 15 comparisons. Overlapping inputs
and prior development on these periods limit inference. No profit test
or promotion to a trading rule.

## 2026-12-15 · Fair value gap event study

No traded variants. Run scripts/gap_replay.py after surge_inputs.py.
The study compares strict three-candle wick gaps to zones with the same
relative distance and width placed at random earlier complete origins
on that pair and horizon (seed 249, sampling with replacement). Measure
penetration over 20 bars and recovery beyond the near edge three bars
after first touch. Require uninterrupted history and 23 future bars.
Controls are descriptive and do not match volatility or trend. Overlap
and repeated controls limit inference. Across 2,303,957 gaps, 1,693,025
filled versus 1,725,202 controls. See [results](../results/gaps.csv).

## 2026-12-15 · First FVG retest and confirmations

Added 105 trials, total 1,277. Seven long rules across 15 pair and
horizon combinations. Run scripts/gap_direction.py after direction_replay.py.
See [results](../results/gap_direction.csv) and per-event Parquet files
under reports/gap_direction. The first return to the newest gap within
20 bars predicts the next close, including returns that break through.
The same candle can confirm a new gap only after checking the old one.
Sweep requires reclaiming the prior five-bar extreme. Structure uses the
last 20-bar closing breakout within 20 bars. Trend compares the latest
complete parent close with three parent bars earlier. Parent intervals
for 1m through 4h are 5m, 15m, 1h, 4h and one UTC day respectively.

The adjusted model is an exploratory follow-up after inspecting both
windows. For each pair, horizon and three-flag combination, average
(realized sign minus previous score) times gap sign, with 1,000 zero
pseudo-observations. Exclude flat outcomes and targets reaching a new
month. Add that offset times current gap sign to the prior score. Use
only earlier development months and freeze for the recent replay.
Daily clustered standard errors compare accuracy to the previous model
within rows. Reversal predicts up following a flat or falling candle.
Simulated positive calls pay 20 bp per round trip at immediate closes.
The adjustment gained 343 correct calls across 991,634 non-flat historical
retests, with negative pooled net returns. No promotion to live forecasts.

## 2026-12-15 · Recorded book and taker flow

No traded rules added. Run scripts/pressure_check.py for the latest
matched observations in reports/pressure.csv. The book snapshot must
arrive within 30 seconds strictly before close. Both the price model and
flow must be logged within 10 seconds after close. Match the next minute
outcome and exclude flat prices and neutral imbalances from direction
scores. This retrospective comparison assumes no executable fills.
At the initial export BTC and SOL supplied 1,293 scored minutes combined.
Agreement called 314 of 667 correctly versus 330 for the price reference.
JUP had no eligible rows at export. Raw minute flow is now recorded
independently when volume is positive. Largest visible levels are newly
recorded, without reconstructed history or assumptions about order intent.

## 2026-12-15 · Futures residual models

Added 65 distinct trials, total 1,342. OI, funding and their combination
across 15 pair/horizon cases, plus liquidation-only and all three on
10 BTC/SOL cases. Thirty repeated time slices give 95 rows.
After the direction and gap replays run scripts/futures_archive.py
then scripts/futures_replay.py. See data/futures_check/manifest.csv,
reports/futures per-origin files and [results](../results/futures.csv).

Binance USD-M hourly change in contract open interest uses five-minute
metrics delayed six minutes. Settled funding is delayed one minute and
expires after its funding interval. For Q1 2024 only, COIN-M perpetual
forced-order snapshots provide a 60-minute count of buys minus sells
with positive accumulated fills. Deduplicate identical rows and wait
one full minute after each bucket closes. Missing archives invalidate
the window. Delays are assumptions since historical receipt times are
unknown. Snapshots are incomplete measures of liquidation activity.

Fit a ridge correction to the sign residual of the direction score with
FVG adjustments on first retests. Standardize on training data and cap
at four standard deviations. Use 0.1 regularization per training example.
Train January–February 2024 and October–November 2025 separately. Purge
targets crossing boundaries. Score March and December respectively.
Same matched timestamps across variants per window. Exclude flats for
direction only. Net means assume immediate long spot fills and 20 bp
round trip. Day-clustered SE is per comparison, not multiplicity adjusted.
The periods have been examined before and are not the locked holdout.
March gained 16/113,298 with all inputs, December 6/151,345 with OI and
funding. Pooled long returns were negative. Keep all variants in research.
The live USD-M stream is separate from the historical COIN-M sample.

## 2026-12-15 · Market states and conditional error correction

Added 30 trials, total 1,372. Two new rules per pair and horizon.
Run scripts/regime_replay.py after direction, gap direction and futures
replays. Results in [regime.csv](../results/regime.csv), individual
observations in reports/regime. Development compares 2022 through
13 February 2026 (JUP from 2025). The separate November 15–December 14
snapshot uses frozen corrections. Futures is a subset of development.

The baseline uses stored out-of-sample direction scores, FVG adjustments
on retests, and March 2024 or December 2025 futures scores when available.
Group by price state, score sign and magnitude above or below 0.10. Use
20-bar signed displacement divided by path length, trending at ±0.35.
Eight-bar absolute return averaging at least 1.8 times the preceding 88
overrides trend. Absolute hourly net COIN-M liquidation counts of at least
ten override price states during Q1 2024 for BTC and SOL only.

Add the mean earlier sign residual shrunk by 500 neutral examples.
Exclude training targets crossing calendar months. The additional filter
requires at least 100 earlier returns with mean above 20 bp plus one
standard error. Accuracy excludes flats. Net fields sum basis points on
one-bar positive calls including flats. Divide by calls to get average
net per long. Immediate fills assumed, no leverage. Outcomes overlap
across markets and horizons. The state breakdown is exploratory.

Overall the correction lost 2,250 correct directions in development and
gained 54 in the recent replay. Filtered calls averaged −9.54 bp on
32 entries with none in the recent sample. No promotion to live trading.

## 2026-12-15 · Delayed trend holding

Added 45 trials, total 1,417. Three rules per asset and horizon. This
follow-up was chosen after reviewing the trend split and is exploratory.
Run scripts/trend_hold.py after regime_replay.py. See [results](../results/trend_hold.csv)
and reports/regime/hold-*.parquet for entry and exit records.
Compare buying each uptrend with waiting for the first positive baseline
or adjusted score. Delay both entry and exit by one candle, hold through
the trend, and flatten at the end of available data or before a gap.
Data boundary exits assume a fill at the last available close, which may
be optimistic. Charge 10 bp per side and stress at 15 bp per side.
Pooled average net per adjusted entry was −0.20055% on 58,947 historical
trades and −0.21010% on 1,619 recent trades. These averages pool
overlapping simulations and are not portfolio returns.


## 2026-12-16 - Volatility-adaptive dashboard range (development only)

Zero traded trials added; total remains 1,417 at this entry. One fixed range
compared across 15 asset/timeframe cells, with no parameter sweep, direction
tuning, or use of the locked period. Run `python scripts/adaptive_check.py`
from the project root with the existing development minute archives.

For each 722-bar history, divide each realized return by the volatility known at
the preceding close. The volatility proxy averages trailing mean absolute returns
over 8, 48 and 192 bars. Take the 10th and 90th percentiles of the 529 available
normalized returns and rescale with the proxy at the current close. Compare to
the existing dashboard range, not the secondary Pulse reference, on the exact
same spaced origins as the indicator projection study above.

Across 1,717 paired closes, the nominal 80% band's coverage rose from 76.65%
(1,316) to 79.09% (1,358), mean width fell from 155.54 to 152.67 basis points,
and mean 80% interval score fell from 0.02624736 to 0.02543920 (3.08% lower).
The interval score penalizes both width and misses. The score improved in 13 of
15 cells; it worsened for SOL 4h (+1.34%) and JUP 1m (+1.92%).
This is a shared development sample, not an untouched or live test. It does not
establish better direction or a trading edge. Keep this candidate in research
pending a pre-specified, fresh forward evaluation; no live forecasts were changed.


## 2026-12-17 - Multi-indicator, multi-timeframe agreement (registered before running)

45 trials: 3 methods x 3 timeframes x 5 coverage levels. Total becomes 1,462.
Script: `scripts/confluence_study.py`. Requested by the user: can indicators and
timeframes combined reach 60 to 70% on 15m, 1h and 4h? Pooled over BTC, SOL and
JUP, so no single-asset tuning. Development archives only (end 2026-02-13).

- Methods: `vote` (textbook signs of RSI, MACD, EMA, VWAP, flow averaged over
  timeframes, nothing fitted), `logit` and `gbm` (both fitted, fixed settings).
- Inputs: own timeframe plus the last CLOSED higher timeframes, and BTC's last bar.
- Walk-forward: seven half-year tests, 2023-01 to 2026-02-13. The last six months of
  each training period only set the confidence cut-offs, per coin.
- Coverage: the most confident 100, 50, 20, 10 and 5% of candles.
- Accuracy: next close strictly in the called direction. Unchanged closes are misses.
- Baselines on the same candles: reversal and always-up.
- Costs: 24 bp round trip, long calls only, entry one minute after the close.

Pass rule, all required in one cell: accuracy at least 60%; at least 300 calls; better
than both baselines with the 99% weekly-resampled lower bound above zero; at least 5
of 7 test periods above 55%; mean net return per long above zero with its 99% lower
bound above zero. Anything above 60% gets a leakage check before it is reported. A
pass only earns live shadow scoring, not a Buy label.

**Result: 0 of 45 cells passed.** Full table in [confluence.csv](../results/confluence.csv).

| Timeframe | Best method | Candles used | Accuracy | Reversal baseline | Net per long |
| --- | --- | ---: | ---: | ---: | ---: |
| 15m | gbm | 100% | 51.92% | 51.19% | -23.9 bp |
| 15m | gbm | 5% | 57.67% | 56.89% | -22.5 bp |
| 1h | gbm | 100% | 52.28% | 52.04% | -22.7 bp |
| 1h | gbm | 5% | 56.03% | 56.15% | -19.6 bp |
| 4h | gbm | 5% | 53.99% | 54.34% | -27.6 bp |

- No cell reached 60%. All 45 average net returns per long were negative.
- Most of the gain from speaking less often is simple reversal on the same candles.
- The plain textbook vote was below 50% in every cell. Agreement between RSI, MACD,
  averages, VWAP and flow is followed by a small move the other way.
- The first run stopped on a column-name error before scoring anything. The rules did
  not change.

Six descriptive rows were added for the site's label (at least 75% of checks on one
side), total 1,468: `scripts/lean_history.py`, [lean_history.csv](../results/lean_history.csv).
The next candle followed the label 47.2 to 49.8% of the time.

The site's simple view therefore always shows Wait (`ACTION` in
`src/wintrader/web/plain.py`). A future rule needs its own signal. The indicator label
must never become one.

## 2026-12-17 - Live trial of the volatility-adaptive range (registered before any result)

3 trials, one fixed range on 15m, 1h and 4h, total 1,471. No direction, no trades, and
the site keeps showing the current range throughout. Approved by the user.

- Compared: `adaptive-1` (`src/wintrader/range_trial.py`, the formula of
  `scripts/adaptive_check.py`, unchanged) against the range on the site's cards
  (`transition-1`, the 10th to 90th percentile of the last 720 returns).
- Recorded by the running site at each candle close for BTC, SOL and JUP. Both ranges
  must be issued within 10 seconds of the close. Missed candles are never filled in.
- Counted: candles closing from 2026-12-18 00:00 UTC to 2027-02-12 00:00 UTC (56 days).
  Earlier rows only check that recording works.
- Locked-period candles serve only as input history for the 4h range, as in the
  current live range. No locked outcome is scored.
- Score once, after the end: `python scripts/range_trial.py`. Before that it prints
  row counts only.

Pass rule, per timeframe, all required: at least 60% of candles recorded for every
coin; the 80% interval score (width plus a penalty for misses, relative to price,
equal weight per coin) at least 2% lower than the current range; the 95% interval of
that gain, resampling 7-day blocks, above zero; 75 to 85% of closes inside the range
over all coins, and 70 to 90% for each coin. A timeframe that passes replaces the
range on its card. One that fails changes nothing.

An earlier study (`scripts/adaptive_forward.py`, registered 2026-12-16) stopped before
recording anything. It left out 4h and compared with the Advanced view's range. Its
files are unchanged.

### Amendment, 2026-12-17, before any result

The user chose a replay on existing data instead of waiting until February. Same 3
trials, same formula, same current range, same scoring code (`range_trial.judge`).
Script: `scripts/range_history.py`.

- Main test: every candle from 2024-07-01 to 2026-02-13, when all three coins have
  enough history. The full pass rule above decides, per timeframe.
- Check on newer data: 2026-11-15 to 2026-12-16. Too short for the 95% interval, so it
  only has to show a better score and 70 to 90% of closes inside over all coins.
- Both are needed to replace the range on a card. The locked period (2026-02-14 to
  2026-11-14) is never scored. Its candles are input history for the newer check only.
- Limit: 1,717 candles inside the main period were already used when the formula was
  first checked on 2026-12-16. Nothing was tuned on them.
- Live recording continues as a monitor and no longer decides anything.

**Result: adopted on 15m, 1h and 4h.** Full table: [range_history.csv](../results/range_history.csv).

| Timeframe | Period | Candles | Inside, old range | Inside, new range | Better score (95% low) |
| --- | --- | ---: | ---: | ---: | ---: |
| 15m | 2024-07 to 2026-02 | 170,784 | 79.6% | 79.7% | 4.9% (4.1%) |
| 15m | 2026-11 to 2026-12 | 9,216 | 80.1% | 80.0% | 8.3% |
| 1h | 2024-07 to 2026-02 | 42,696 | 79.3% | 79.7% | 3.6% (2.5%) |
| 1h | 2026-11 to 2026-12 | 2,304 | 73.6% | 80.3% | 5.7% |
| 4h | 2024-07 to 2026-02 | 10,674 | 80.2% | 79.3% | 2.5% (1.5%) |
| 4h | 2026-11 to 2026-12 | 576 | 65.5% | 78.3% | 10.1% |

The gain comes from widening in wild markets and narrowing in calm ones, not from a
higher long-run hit rate. It says nothing about direction and is not a trading edge.

## 2026-12-17 - Daily trend rules, held for days to months (registered before running)

24 trials: 6 rules x 4 coins, total 1,495. Script: `scripts/daily_trend.py`. Asked for by
the user. New question: not the next candle, but whether to be in the market at all.
Nothing is fitted or tuned. Settings are the textbook ones.

- Data: Binance daily spot candles, BTC and ETH from 2017-08, SOL from 2020-08, JUP from
  2024-01, all ending 2026-02-13. The locked period is not requested or read.
- Rules, decided at the daily close, fully in or fully out, never short: `sma50` and
  `sma200` (close above its 50 or 200-day average), `cross` (50 above 200-day average),
  `mom28` (28-day return above zero), `breakout` (in at a 20-day closing high, out at a
  10-day closing low), `vote` (at least 3 of those 5 say in).
- **`vote` alone decides.** The other five are shown for context and cannot be promoted.
- Each coin starts after 200 days of history. Portfolio: equal parts of BTC, ETH and
  SOL as available. JUP is reported but has too little history to decide anything.
- Costs: 24 bp per round trip. Comparison: holding the same coins over the same days.

Pass rule for `vote`, all required: positive net return on BTC, ETH and SOL each;
portfolio Sharpe above holding; worst drawdown at least 25% smaller than holding;
positive net return in each half and since 2022-01-01; the 95% interval of mean daily
return (60-day blocks) above zero; still positive since 2022 with the trade delayed
one day and costs doubled.

A pass is not yet a Buy label. It earns the one thing left to check: the locked period,
opened once, only if the user asks. Known limit: these coins are survivors, so any
long-only rule looks better here than it would have on coins picked in advance.

**Result: promising, not proven.** `vote` passed the eight checks but fails the project's Deflated Sharpe gate, which decides. [daily_trend.csv](../results/daily_trend.csv).
No Buy label yet: the site still says Wait.

| 2018-03 to 2026-02, after costs | Trend rule (`vote`) | Holding |
| --- | ---: | ---: |
| BTC, ETH, SOL portfolio: total | +5,170% | +928% |
| Same since 2022-01-01 | +218% | -7% |
| Sharpe | 1.27 | 0.77 |
| Worst drawdown | -49% | -85% |

- A separate wallet simulation sharing no strategy code gives the same totals.
- 203 trades, 34% winners, median trade -2.0%, average +10.2%. Without the best tenth of
  its trades every coin loses about 75%. Missing a few big trends ruins it.
- Compared with the same holding periods shifted to random dates, it did better than
  96.8 to 98.3% of shuffles per coin. Good, not overwhelming.
- **Against it:** the Deflated Sharpe Ratio is 0.12 for 24 trials and 0.00 for 1,495,
  below the project's own 0.5 gate. JUP lost 58%. Most of the profit came before 2022.
  In 2019, 2020, 2021, 2023 and 2024 holding earned more. The coins are survivors.
- Open question: the locked period (2026-02-14 to 2026-11-14), once, if the user asks.

## 2026-12-17 - The same `vote` rule on many coins, dead ones included (registered before any price was downloaded)

Asked for by the user. Question: did `vote` look good only because BTC, ETH and SOL are
survivors? The rule is frozen (`src/wintrader/trend.py`, unchanged). Scripts:
`scripts/broad_data.py`, `scripts/broad_trend.py`. 2 trials (one frozen rule on two coin
lists; coins are not counted one by one because they move together), total 1,497.

- Data: Binance's public archive of monthly daily-candle files, every USDT pair including
  delisted ones, up to and including 2026-01. No later file is requested.
- Left out by name: currencies and stablecoins, gold, wrapped or staked copies, leveraged
  tokens, and BTC, ETH, SOL, JUP (the coins the rule was first tested on).
- A missing day ends a coin. Whatever trades later under that ticker is a new coin.
- **Main list:** each 1 January from 2020 to 2026, the 30 coins with the highest dollar
  volume in the previous December among those with 200 days of history.
  Second list, for information: every coin with 200 days of history on that date.
- Money: split equally on 1 January, one wallet per coin, no rebalancing during the year,
  everything sold on the last day. A delisted coin is sold at its last close and that
  money stays in cash until the next January.
- Costs: 20 bp per side (10 fee, 10 slippage), higher than for BTC.

**Main measure:** daily return of the rule's portfolio minus that of holding the same coins
at a constant size equal to the rule's average time in the market. Pass only if, on the
main list, (1) its 95% interval from 60-day blocks is above zero, (2) the rule's total
return is positive, and (1's average, and 2) still hold (3) with a one-day delay and double
costs, and (4) when any position open on a coin's last day also loses 90%.

A pass removes the survivor doubt only. These are the same years as the first test, so
luck of the period remains, and the site stays on Wait. A fail closes this rule: no new
settings will be tried to rescue it.

**Result: not passed. The `vote` rule is closed** and will not be re-tuned. Per coin and year:
[main list](../results/broad_trend_main.csv), [every coin](../results/broad_trend_all.csv).

| 2020-01 to 2026-01, after costs | Main list (30 a year) | Every coin |
| --- | ---: | ---: |
| Coins / coin-years | 89 / 210 | 499 / 1,688 |
| Rule: total | +1,149% | +1,185% |
| Holding: total | +393% | +508% |
| Rule since 2022-01-01 | +3% | -22% |
| Holding since 2022-01-01 | -68% | -82% |
| Worst drawdown: rule / holding / same-size holding | -67 / -90 / -52% | -55 / -86 / -42% |
| Edge over same-size holding, bp a day (95%) | 8.1 (-0.6 to 17.8) | 7.7 (-1.3 to 18.8) |

- Check 1 failed on both lists: the edge is positive but not distinguishable from luck.
  Checks 2, 3 and 4 passed. Near misses do not count; the mark was set in advance.
- Nearly all of the profit came in 2020 and 2021. In 2025 the rule lost 29% on the main list.
- It lost less than full holding in every falling year, but its worst drawdown was larger
  than that of simply holding a smaller, constant amount.
- A separate recomputation gives the same totals. Prices match the earlier BTC, ETH and SOL
  data exactly. Old and new LUNA are separate coins; large one-day moves were reviewed.
- The open question above about spending the locked period on this rule is withdrawn.

## 2026-12-17 - Loss calculator: does the range hold from any minute? (registered before running)

Asked for by the user: enter an amount, see the likely gain or loss over 15m, 1h and 4h
after fees. The calculator adds no forecast. It takes the card's range (`adaptive-1`) as a
percentage of the close it was built from and applies it to the amount, less the 0.20% cost.
The range was only tested from one candle close to the next. A buyer starts in between, so
this checks that use. Script: `scripts/loss_check.py`. 0 trials: nothing is traded, chosen
or tuned.

- Data: stored one-minute prices of BTC, SOL and JUP. Rates use every minute from
  2024-07-01 to 2026-02-13, each with the newest range known at that minute, held for one
  full period. Nothing from the locked period is read.
- **The page may say "8 in 10" and "1 in 10" only if, for every coin and timeframe, 75 to 85%
  of results are inside and 7.5 to 12.5% are below the low end.** Otherwise it shows the
  measured numbers.
- Also recorded: how often the price dips below the low end on the way, the 1-in-100 loss as
  a multiple of the low end, and the largest loss over one period from any minute since
  2021-01 (JUP since 2024-01). That largest loss is shown on the page as a fact, not a limit.

**Result: the wording is allowed.** Every coin and timeframe met the rule:
[loss_check.csv](../results/loss_check.csv), about 854,000 starting minutes each.

| Any starting minute | 15m | 1h | 4h |
| --- | ---: | ---: | ---: |
| Inside the range: BTC / SOL / JUP | 79.8 / 79.8 / 79.9% | 80.2 / 80.4 / 80.1% | 79.9 / 79.9 / 79.3% |
| Below the low end | 10.2 / 10.2 / 10.0% | 10.0 / 9.8 / 9.9% | 10.1 / 10.4 / 10.4% |
| Dipped below it on the way | 20.0 / 20.8 / 19.5% | 21.5 / 21.1 / 20.4% | 21.6 / 23.1 / 22.3% |
| 1-in-100 loss, as a multiple of the low end | 2.6 / 2.3 / 2.2 | 2.9 / 2.5 / 2.4 | 3.0 / 2.5 / 2.3 |
| Largest loss from any minute | -13 / -24 / -71% | -22 / -33 / -73% | -26 / -40 / -73% |

- Starting in the last quarter of a candle, when the range is oldest, changes little: 79.2 to
  80.1% inside.
- The largest losses are 2021-05-19 (BTC, SOL) and 2025-10-10 (JUP, $0.37 to $0.11 within
  minutes, with trading in every minute). They are real prices, not bad data.
- The page shows the low end ("bad"), the high end ("good") and the largest past loss, all
  after costs. When even the good result is a loss, it says so. It shows size, not direction,
  and the site stays on Wait. `tests/test_plain.py` fails if these numbers stop supporting
  the words on the page.

## 2026-12-19 · Forecast Studio, prospective monitoring

Research only. No change to the trading policy or to the historical single-asset
direction study. Three new non-trading range comparisons (15m, 1h, 4h), bringing
the combined count from 1,497 to 1,500. Neither the closed vote strategy nor
the locked period is reopened. The ledger records first issues only.

For BTC, SOL and JUP compare adaptive-1 to studio-1, correcting each endpoint by
the corresponding 10th or 90th percentile of realized endpoint errors divided
by original width. Use the most recent 240 settled positive-width timely ranges,
minimum 60, cap each adjustment at 20% of the current width. Use only results
known at issue. Evaluate once over 12 full UTC weeks from 2027-01-04 to
2027-03-29 exclusive. Use matched issues within ten seconds and exact targets.
Require at least 75% paired slots per coin, at least 2% reduction in average
interval loss and a positive 99% lower bound on improvement from 10,000
paired UTC-week resamples jointly across coins. Require each coin to cover
75–85%, with neither tail worsening by over two percentage points. No automatic
promotion. A failure or insufficient data retains adaptive-1.

Five-bin move and touch rates are descriptive references from the preceding
721 returns, not tuned strategies or additional selected candidates. Report
their proper scores separately. No inferences from an in-progress sample.

## 2026-12-19 · Desktop historical replay (specified before scoring)

Compare the existing Studio algorithms without tuning. Zero new strategy trials,
total 1,500. This is development evidence only, independent of the future trial.
Use local spot minutes for BTC, SOL and JUP. Score next candles from July 1,
2024 through February 13, 2026 UTC, with earlier data for warm-up. No downloads,
holdout scoring, live writes or promotion. Exclude gaps and unformed windows.

- Replay Studio endpoint adjustments vs adaptive-1 on 15m, 1h and 4h. Also
  reproduce the older Pulse ranges. Reuse the prospective 2% loss reduction,
  positive one-sided 99% lower bound, coverage, tail and completeness checks.
- Compare both touch probabilities on published bands against trailing observed
  touch frequencies (up to 721, at least 60 past eligible calls).
- All five horizons. Score native Studio five-bin forecasts against a trailing
  distribution of realized adaptive classes (360 observations, Jeffreys prior
  as in moves-2). For a separate fixed-target control, re-bin the same 721
  historical returns at ±0.5% and compare to unmodified moves-2. Report hit
  rates and Brier loss. A smaller loss is better. Pulse up vs non-up is
  unchanged. Report its hit rate and always non-up rate on identical rows.
- Pair by origin, aggregate by coin and timeframe, resample whole UTC weeks
  jointly across coins (10,000 draws). Treat non-range comparisons as descriptive.

**Historical result.** Retain adaptive-1. The Studio adjustment increased
interval loss by 0.93%, 0.84% and 0.79% on 15m, 1h and 4h respectively.
No range passed. Native five-bin and touch losses increased against their
rolling references. Fixed-target accuracy differences vs moves-2 were
inconclusive. Pulse direction is identical. See the [full comparison](STUDIO_BACKTEST.md)
and [replay](../scripts/studio_history.py). The first attempt stopped on UTC
parsing before scoring. The archival cross-check uses the original three-decimal
rounding of per-coin adaptive coverage. Forecast settings stayed fixed.

## 2026-12-19 · Significant next-close moves (desktop, registered before scoring)

Keep adaptive-1, Pulse and all trading rules unchanged. Predict magnitude only.
Count 5 new forecasting approaches × 5 horizons, one additional range-break
model × 3 horizons and one book overlay × 5 horizons. 33 non-trading comparisons
bring the count to 1,533. Diagnostics reuse these scores without tuning.

- Main target is an absolute spot return of at least 0.5%, including exact ties.
  Evaluate BTC, SOL, JUP jointly and separately, 1m through 4h. Hold out 2025
  and then 2026 through the last target strictly before February 14 UTC.
  Refit annually with January 2024 onward inputs for new models. Exclude the
  last two calendar months of each training year for alert calibration.
  No outcome may reach a later split. Historical archives assume timely closes.
- Compare moves-2, the 721-return Studio frequency at fixed cutoffs, and
  surge-1 (original annual recipe or frozen artifact). Alternatives are a
  trailing conditional regime frequency, a binary volatility model, volatility
  plus volume and taker flow, volatility plus synchronized peer features, and
  a combined model including compression and breakout features. Same fixed
  LightGBM settings across binary fits. No tuning. Score 15m/1h/4h closes
  outside unchanged adaptive-1 separately vs 20% and a rolling breach rate.
- Report Brier loss, average precision and alert quality. Compare strict
  exceedances of the prior validation 90th and 97.5th percentiles per coin.
  Also compare precision at equal retrospective top 10% budget per coin-year.
  Rank the three coins at each common origin by event probability. Report
  top pick event rate and largest absolute move hit rate. Slice by market
  state and year. Research review only if Brier improves at least 2% over
  Surge with positive one-sided 99% paired weekly bootstrap lower bound,
  improvement in both years and higher equal-budget precision. No promotion.
- Book test uses only stored post-lock December calls on the desktop snapshot,
  with matched timely Surge and moves-2 forecasts. Last spot depth observation
  strictly before origin and at most 60 seconds old. Multiply Surge odds by
  1.5 when absolute imbalance or spread exceeds its trailing 90th percentile
  (last 720 observations, 120 minimum). Compare probabilities on matched rows.
  Report separately as exploratory given the short and previously seen record.

**Result.** Keep adaptive-1 and current production rules. None of the new
fixed 0.5% models cleared the research screen against Surge-1. The largest
Brier gain was 0.89% for 1h trade flow. For the separate outside-range target,
15m, 1h and 4h Brier losses fell 3.99%, 5.05% and 4.15% vs rolling breach
rates. They also improved against 20% constant risk. The book overlay lost
on four horizons and its only win had 55 observations. The 2026 breach fits
are frozen for research only. [Methods and full results](SIGNIFICANT_MOVES.md).

## Breakout direction and alert recall · desktop protocol before scoring

Three pooled conditional-side classifiers, eight risk forecasts (five 0.5%
targets, three adaptive-1 breaches) and eight expanded watch policies add 19
research comparisons. Total 1,552. No single-asset tuning, trades or promotion.
Reuse the magnitude folds and original matched forecasts. Keep adaptive-1.

- Fit regularized logistic regression on training breaches only. Predict
  upper vs lower given a breach, using signed price, peer, flow, band geometry
  and candle features. Measure direction on realized breaches within the old
  standard alerts first, all breaches and expanded alerts second. Compare
  with even odds, reversal, Pulse, moves-2 and Surge-1. Also report correct
  side AND breach per issued alert. Require better conditional Brier and hit
  rate than the existing directional forecasts plus positive paired weekly
  99% lower bound vs even odds before considering prospective evaluation.
- Add a fixed binary boosted model with within-bar volatility, recent
  extremes, activity and UTC timing. Average it equally with Surge-1 or the
  existing range-break probability. Preserve all standard alerts. Add a
  watch when the blended score exceeds the 80th percentile of prior scores
  on that pair over 14 days (120–4,032 observations). No future thresholds.
- Report precision, recall and false alerts. Separate alert volume from
  ranking skill with equal top 10% and 20% per coin and test year, splitting
  ties. Compare with existing magnitude models. Require higher recall at
  both matched budgets, positive paired weekly 99% lower bound at 10% and
  improved probability loss before considering a replacement. Retrospective
  budgets are diagnostics only. Do not tune on results.

See the [matched replay](BREAKOUT_DIRECTION.md) for conditional side accuracy, additional false alarms, matched volume results and weekly bounds. Retain the existing defaults.

### 15-minute focused detector and direction follow-up

Before scoring, freeze six research comparisons. One binary movement score,
two alert thresholds, two conditional direction models and one selective
direction rule bring the trial count to 1,558. Preserve adaptive-1 and the
original 15m replay rows. These are reused development periods.

- Add seasonal, path, relative activity, market and scaled tail features to a
  binary boosted tree. Use a fixed equal average with the previous intrabar
  tree as the focused score. No parameter search.
- Pool the three coins in each calibration window. Find the highest shared
  cutoff that still catches the old number of positive cases, separately
  for Surge-1 standard and the expanded watch tier. Freeze before January.
  Also test pooled thresholds on old scores. Report overall and per-coin
  misses, false alerts, precision and recall. Compare at identical top
  10% and 20% volume per coin and equal pooled historical hits. The latter
  comparisons use hindsight. A useful operational candidate should reduce
  false alerts without losing pooled recall. Report paired week uncertainty.
- Train a symmetric regularized upper vs lower classifier on actual breaks.
  Compare with a second classifier trained across scaled band widths to
  make use of smaller moves, and shrink the latter towards even odds.
  Score both on actual adaptive-1 breaks within the unchanged standard
  range alerts. Also show all breaks and the confident half selected by
  the second model using past calibration alerts. Score all baselines on
  the identical subset. Report correct-side breaks per alert, coverage,
  accuracy and conditional Brier. Require positive paired weekly 99%
  lower bounds for accuracy gain vs the previous direction model and
  Brier gain vs even odds before considering promotion. No live change.

See the [15-minute focused replay](FOCUS_15M.md) for the false alarm and conditional direction comparisons. Existing defaults remain in place.

### Exploratory 15m per-coin controls

The shared cutoff displaced many BTC and SOL alerts. After seeing that
result, evaluate the same focused scores under the original per-coin
calibration P90 rule and the original P80 rolling watch rule. Count two
additional comparisons, bringing the total to 1,560. Preserve the first
results and compare on every original observation. No threshold search.

### Prospective 15m per-coin detector

Two frozen comparisons bring the count to 1,562. Start on the first UTC
quarter-hour after local registration and collect for 56 days. Each coin
counts once per slot. Keep BTC, SOL and JUP together. No retrospective
issuance, no target leaks, no live settings, promotion or notifications.

- Predict absolute next-close movement of at least 0.5%. Compare focused
  P90 with Surge-1 P90 per coin. Compare focused P90 plus P80 watches with
  the existing Surge-1 standard plus previous blend P80 watches. Keep the
  saved 2026 models and calibration levels fixed, including across January.
  The earlier 1,344 scores set watch cutoffs. Never use the current score.
- Score only matched forecasts issued within 10 seconds and resolve at
  the exact next 15-minute close. Warm-up uses only post-lock minutes.
  Monitor hit and false-alarm counts, recall, precision, accuracy, false
  positive rate, Brier and missed slots. Show individual coins and total.
  Extra baseline rows are descriptive. No tuning on interim scores.
- Assess whether recall increases without extra false alarms on the joint
  sample and inspect trade-offs on each coin. Treat results as preliminary
  until the fixed window ends. Retain the current models throughout.

### 15m missed moves and false-alarm limits

Eight offline comparisons bring the count to 1,570. Inspect the two
December 19 misses for diagnosis only. Keep the prospective trial frozen.
Use the same two pre-lock annual folds and the original next-close event.
Add minute ranges, recent cross-coin activity and session timing to the
focused features. Train one tree ensemble for 0.5% and another for 0.3%
as a proxy. Rank each 50/50 with the existing focused score. Use the
per-coin calibration false count of the focused standard to set new
standard levels and the same rolling P80 rule for watches.

Evaluate both rankings at both tiers with and without a running constraint.
Start each coin, year and tier at zero. Fund extra alerts only from
previously resolved savings against the corresponding focused policy.
Report hits and false counts, per-coin and annual changes and paired
weekly bounds. Compare ranking at matched historical false counts as
a diagnostic only. No threshold search or deployment.

The first capped comparisons saved 82–89 standard false alerts, with
weaker standard recall in early 2026. The hindsight ranking diagnostic
also suggests the rolling watch threshold misses opportunities. Add six
exploratory comparisons (1,576 total) with the same hard limit. For each
of the three scores and two tiers, anchor a fixed threshold to calibration
false counts. Raise it 20% at zero savings and lower it linearly to a 20%
discount at twice the target savings (10 standard, 30 including watches).
Use focused scores as a control. No search over parameters. Report low
focused scores below 10% separately for diagnosis after measuring all rules.

Neither new origin ranking alerted on the two cases. Separately count two
shorter-warning comparisons (1,578 total). Retain focused P92 and rolling
P84 at the origin, then check at minute five using a single pooled tree
ensemble with the same split and parameters. Exclude windows that already
touched 0.5% in either direction, including minute highs and lows. Keep
the original closing target. Calibrate extra decisions on remaining false
counts and enforce the same cumulative constraint. Separate on-time and
delayed hits. These comparisons cannot establish full-horizon improvement.

The broad checkpoint recovered low-score cases but reduced total hits.
Add two exploratory comparisons (1,580 total) using the existing range
proposals and only allowing the same minute-five check for focused scores
below 10%. Use the same fitted trees, limits and cumulative constraint.
Separate delayed hits and test the combined policy against the original.

The [miss review](FOCUS_15M_MISSES.md) found 36 more hits with 123 fewer
false alerts for the capped range watches. The selective checkpoint gained
55 with 77 fewer false alerts, including 38 hits with shorter warning.
Neither case was recovered. The recall gains remain uncertain. Keep the
prospective trial, recorder, adaptive-1 and all existing defaults unchanged.

### Prospective capped 15m range and order flow

Four comparisons bring the count to 1,584. Start a separate 56-day desktop
ledger on the next UTC quarter after registration. Compare capped range
with focused, and capped range plus market depth and trade imbalance with
both, at standard and inclusive watch tiers. Retain the per-coin cumulative
limit for both challengers against focused. Freeze the 2026 artifacts.
Use the same three pairs, ten-second deadline, 0.5% next-close event and
matched rows. No retrospective issuance or tuning. Monitor coverage,
recovered and lost hits, recall, precision, accuracy and false alarms.
Report the complete sample and the subset with usable live inputs.

Use a minute of public spot top-20 depth and aggressive quote volume,
ending four seconds before the origin. Compare pressure on the two sides
and raise risk when persistent book pressure agrees with executed flow.
Discount conflicting signals. Revert to the range score on missing data.
No direction bets, notifications, trading or changes to the frozen test.

### December BTC and SOL drops

Six exploratory comparisons bring the count to 1,590. Keep the frozen
trials intact. Inspect the December 20 joint move for diagnosis only.
Use the two original annual development folds, the same 0.5% absolute
next-close event and the existing Range training parameters. Report
downside hits separately. Neither December prices nor the shadow
signals enter training or calibration.

- At both tiers, test a 50/50 blend of Range and an event classifier
  with signed multi-scale taker flow, movement and peer activity.
  Match calibration quiet counts for standard alerts and use prior
  rolling P80 for watches.
- Separately test a minute-one recheck with 14 minutes remaining,
  unrestricted and requiring at least two coins moving the same way
  beyond their own trailing 90th percentile of absolute one-minute
  returns over the prior hour. Retain initial Range proposals above
  105% of each effective cutoff. Exclude rechecks that already touched
  either event boundary. Set late-score thresholds from remaining
  calibration false counts. No parameter sweep.
- Count proposed and constrained results. Fund additional alerts from
  settled false alarms saved against capped Range in the same coin,
  fold and tier. Check cumulative counts against both Range and Focus.
  Show gains and losses with paired weekly bounds. Compare Pressure
  on actual recorded observations only. No historical depth substitution.

The initial rechecks lost too many original hits. Add two exploratory
watch-only comparisons (1,592 total). Protect all capped Range standard
alerts. For the remaining watches use the geometric mean of the previous
14- and 56-day P80 scores, with the same minimum history of 120 bars.
Compare that rule alone and with a one-minute recheck when all three
coins exceed their own prior-hour P90 in the same direction. Skip any
already touched target. Retain the Range cumulative cap and report
unconstrained proposals separately. No per-coin tuning.

The three-coin recheck reduced cumulative false alarms but increased
them on 215 of 409 UTC dates. Add one stricter control (1,593 total)
that resets each coin's allowance to zero every UTC day. Use identical
watch proposals, with no changes to scores or qualification criteria.

The [BTC and SOL drop review](FOCUS_15M_DROPS.md) found 67 more hits,
including 63 more drops, with 94 fewer cumulative false alarms for
the three-coin recheck. The daily reset lost 507 hits versus Range.
Both proposals at 03:01 were blocked by the zero starting allowance.
Leave all running models and trials unchanged. These exploratory
results need validation on independent observations.

### Synchronized watches on fresh 15-minute forecasts

Two prospective comparisons bring the count to 1,595. Register before
the first common quarter-hour and stop with the existing shadow study.
Compare the synchronized policy at issuance and with the minute-one
check against Range, using Focus and Pressure as additional references.
Score the same coins and origins. Do not backfill forecasts or tune
thresholds. Keep the two existing trials and the served defaults frozen.

Preserve Range standard alerts. Compare the Range score with the geometric
mean of its prior 14- and 56-day P80 levels, using available post-lock
history and at least 120 prior scores. Recheck once after one minute.
Require all three changes to exceed their own trailing 60-minute absolute
P90 in the same direction. Exclude coins that touched either 0.5% boundary.
Record only additional warnings. Allow ten seconds at each issuance time.
Keep the original next-quarter target and the per-coin cumulative false
alarm constraint against Range watches. Start with zero savings, reserve
immediately and release savings only after two slots and actual settlement.
Report blocked proposals, missing checks, lead time and incremental hits
and false alarms separately. No direct notifications or trading.

### Earlier and later movement checks

Add 12 exploratory watch comparisons (1,607 total) before scoring. Compare
15 seconds, 30 seconds and both on top of the synchronized proposals. Test
minute two, minute three and both with a pooled classifier. Test BTC and JUP
specialists separately, both with pooled SOL, that combination plus the early
checks, the latter with a daily reset, and a recorded-depth BTC overlay on
the combination with early checks. These are research decisions only.

Reuse the original 2025 and partial 2026 evaluation rows, training strictly
before November of the previous year. Use earlier scores only for rolling
ranks. Compare checks using genuine one-second Binance spot bars on every
13th UTC day from Jan 4, 2025 through Feb 13, 2026, and on the first 40
matched desktop intervals from Dec 20, 2026 at 11:15 UTC. The latter windows
were previously reviewed and are diagnostic. Only they have recorded
Pressure decisions, depth and executed quote flow. Do not invent depth.

Score the original 15-minute close once. Exclude coins already touching
either threshold at a recheck. Reserve against every available inclusive
reference per coin and fold, starting at zero. Charge extra calls immediately
and delay credits two slots. Keep all running trials and served defaults frozen.

The first 12 candidates lost too many origin hits or tied the recorded
Synchronized result. Add four exploratory follow-ups (1,611 total).
Keep smoothed origin proposals with stronger price confirmation, or
combine the prior rolling and frozen Range cutoffs geometrically and
adjust the threshold from 110% to 75% as the minimum unspent allowance
rises from zero to 24. Compare this adjustment alone, with a daily reset,
and with early checks. Reuse the same splits and caps. This is development
on previously examined windows, with no independent selection claim.

The adaptive rule missed an initial JUP hit shared by all references
in the recorded sample. Add two sensitivity checks (1,613 total) preserving
unanimous initial watches in the cumulative and daily adaptive rules. Only
use the references available at issuance. The recorded hit motivated this
check and is not independent evidence.

The [checkpoint replay](FOCUS_15M_CHECKPOINTS.md) found 294 net additional
hits with 1,252 fewer false alarms for the adaptive watch threshold versus
Synchronized. It increased false alarms on 140 UTC dates and lost one
hit in the 120-row recorded sample. The unanimous version gained 245
historical hits and saved 26 false alarms while tying the recorded result.
No candidate improved capture in the four-way sample. Keep the trials
and live policy unchanged.

### Prospective comparison of seven movement detectors

Add three forward comparisons (1,616 total) on the desktop. Freeze the
adaptive threshold, unanimous alert and early check variants from the
[checkpoint replay](FOCUS_15M_CHECKPOINTS.md). Register before the next UTC
quarter and stop with the existing synchronized trial. Count each settled
coin interval once. Compare watches including later warnings against
Focus, Range, Pressure and Synchronized on those same quarters only.

Keep four independent allowances per coin and candidate starting at zero.
Reserve for each missing reference at issue time. Release savings after
two quarters and confirmed settlement. Preserve the original 15-minute
close. Use only public closed candles, with a ten-second deadline for each
stage. No backfill. Count missed checks separately. Compare recall, hits,
misses, false alarms, accuracy and warning timing. No production changes.

### Downside risk and earlier confirmation

Add eleven offline policies (1,627 total) before scoring. Test a negative
close classifier at issuance, then at closed minutes, two-of-three
confirmation, a confidence-based allowance rule, additional JUP liquidity
inputs and their combined minute policy. Test 45 seconds and 90 seconds
separately and together, then all stages with cumulative or UTC-day
allowances. Use the previous annual folds, 32-day sample, earlier 40
recorded quarters and the first nine settled seven-detector quarters.
Keep these windows separate and do not tune on the recorded misses.

Require a 0.5% decline at the original close. Count quiet false alarms
and all non-drop calls separately. Cap both against every available
reference for each coin with two-slot settlement. Never credit a later
warning early or recheck a touched boundary. Use real seconds only.
Pressure is available only on recorded windows. Preserve the live trials.

After the first replay, add one sensitivity test (1,628 total) for
confidence with a UTC-day reset on the full minute archive. The initial
cumulative version sometimes had more quiet alarms on individual days.
Keep the thresholds fixed. Treat inactive volume as neutral sell share
and expose qualifying proposals even when zero allowance blocks them.

The [downside study](FOCUS_15M_DOWNSIDE.md) gained 551 net drop hits
with 60 fewer quiet alarms and 1,252 fewer non-drop alerts against
Adaptive threshold in development. Resetting confidence limits daily
lost 651 hits versus Adaptive. The seven-way sample missed all three
drops after the limits, including two flagged before the boundary.
Keep all candidates offline.

Reuse the same twelve policies and saved 2026 classifiers on the next
34 complete quarters through December 21 at 09:00 UTC, starting from
zero allowance and skipping the unissued 04:00 quarter. Evaluate all
seven recorded comparators. No refit, tuning or new policies.
All missed the nine drops with one quiet alarm each. Combined with the
45-second check proposed warnings for five drops and five quiet closes.
The cap blocked five hits and four extra quiet calls.
