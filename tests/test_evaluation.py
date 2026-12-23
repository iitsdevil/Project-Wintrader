"""Evaluation and backtesting engine: windows, metrics, simulation, robustness, report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_inputs, make_ohlcv
from wintrader import metrics as M
from wintrader.backtest import funding_per_bar, run_backtest, trade_returns, trade_stats
from wintrader.config import CostConfig, MarketRegimeConfig, MonteCarloConfig
from wintrader.cv import walk_forward_splits, window_config
from wintrader.evaluation import robustness as R
from wintrader.evaluation import run
from wintrader.evaluation.engine import Market, model_position, simulate, vol_scale
from wintrader.holdout import HoldoutAccessError

FREE = CostConfig(taker_fee_bps=0, slippage_bps=0, funding_bps_per_8h=0)
H = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def close() -> pd.Series:
    return make_ohlcv(3000)["close"]


# ----------------------------------------------------------------------------- windows


def test_expanding_window_keeps_all_history_and_rolling_drops_the_oldest(cfg):
    rolling = cfg.cv.model_copy(update={"min_train_bars": 2000, "max_train_bars": 3000,
                                        "test_bars": 1000})
    roll = list(walk_forward_splits(9000, 4, window_config(rolling, "rolling")))
    grow = list(walk_forward_splits(9000, 4, window_config(rolling, "expanding")))
    assert all(f.fit[0] == 0 for f in grow)
    assert roll[-1].fit[0] > 0
    assert roll[-1].calib[-1] - roll[-1].fit[0] < 3000
    # identical test blocks, so the two windows are compared on the same bars
    assert all((a.test == b.test).all() for a, b in zip(roll, grow, strict=True))
    for f in grow:  # purge + embargo still hold with the longer window
        assert f.calib[-1] + 4 + rolling.embargo_bars < f.test[0]
        assert f.fit[-1] + 4 < f.calib[0]


def test_rolling_window_needs_a_length(cfg):
    with pytest.raises(ValueError):
        window_config(cfg.cv.model_copy(update={"max_train_bars": None}), "rolling")


# ----------------------------------------------------------------------------- metrics


def test_balanced_accuracy_and_f1_on_a_known_table():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    p = np.array([.9, .9, .9, .1, .9, .1, .1, .1, .1, .1])  # TP 3, FN 1, FP 1, TN 5
    assert M.balanced_accuracy(y, p) == pytest.approx((3 / 4 + 5 / 6) / 2)
    assert M.f1(y, p) == pytest.approx(2 * 3 / (2 * 3 + 1 + 1))
    assert M.mae(np.array([1.0, -1.0]), np.array([0.0, 0.0])) == 1.0


def test_always_up_forecast_scores_half_on_balanced_accuracy():
    y = np.array([1.0] * 80 + [0.0] * 20)
    always_up = np.full(100, 0.8)
    assert M.accuracy(y, always_up) == 0.8  # looks good on a lopsided sample...
    assert M.balanced_accuracy(y, always_up) == 0.5  # ...but has no skill


# -------------------------------------------------------------------------- simulation


def test_one_bar_latency_delays_the_first_earning_bar(close):
    pos = pd.Series(0.0, index=close.index)
    pos.iloc[10:] = 1.0
    res = run_backtest(pos, close, FREE, 8760, lag=1)
    assert res.gross.iloc[:12].abs().sum() == 0.0  # signal at 10, filled at 11, earns bar 12
    assert res.gross.iloc[12] == pytest.approx(close.iloc[12] / close.iloc[11] - 1)


def test_funding_belongs_to_the_bar_that_ends_at_the_settlement():
    idx = pd.date_range("2024-01-01", periods=24, freq="h", tz="UTC")
    stamps = pd.DatetimeIndex(["2024-01-01 08:00:00.004", "2024-01-01 16:00"], tz="UTC")
    per_bar = funding_per_bar(pd.Series([1e-4, -2e-4], index=stamps), idx, H)
    assert per_bar[idx[7]] == pytest.approx(1e-4)  # bar 07:00-08:00 carries the 08:00 rate
    assert per_bar[idx[15]] == pytest.approx(-2e-4)
    assert per_bar[idx[8]] == 0.0  # inside the stored span, no settlement
    assert np.isnan(per_bar[idx[0]]) and np.isnan(per_bar[idx[20]])  # outside: unknown


def test_longs_pay_and_shorts_receive_positive_funding(close):
    rate = pd.Series(1e-4, index=close.index)
    flat_price = pd.Series(100.0, index=close.index)
    costs = CostConfig(taker_fee_bps=0, slippage_bps=0, funding_bps_per_8h=1)
    long = run_backtest(pd.Series(1.0, index=close.index), flat_price, costs, 8760,
                        funding_rate=rate)
    short = run_backtest(pd.Series(-1.0, index=close.index), flat_price, costs, 8760,
                         funding_rate=rate)
    assert long.net.sum() == pytest.approx(-1e-4 * (len(close) - 1))
    assert short.net.sum() == pytest.approx(1e-4 * (len(close) - 1))
    # a bar without a stored rate falls back to the assumed rate, charged on |position|
    partial = rate.copy()
    partial.iloc[:1000] = np.nan
    mixed = run_backtest(pd.Series(-1.0, index=close.index), flat_price, costs, 8760,
                         funding_rate=partial)
    assert mixed.net.iloc[1:1000].sum() == pytest.approx(-1e-4 / 8 * 999)
    spot = run_backtest(pd.Series(1.0, index=close.index), flat_price, costs, 8760,
                        funding_rate=rate, charge_funding=False)
    assert spot.net.abs().sum() == 0.0


def test_trades_compound_to_the_total_return(close):
    rng = np.random.default_rng(3)
    pos = pd.Series(rng.choice([-1.0, 0.0, 1.0], len(close)), index=close.index)
    pos = pos.rolling(6, min_periods=1).mean().round(1)  # runs of several bars, some flat
    costs = CostConfig(taker_fee_bps=5, slippage_bps=2, funding_bps_per_8h=1)
    res = run_backtest(pos, close, costs, 8760, lag=1)
    # the last bar's order opens a position that never earns: not part of any trade
    total = (1 + res.net.iloc[:-1]).prod()
    open_cost = 1.0 if res.held.iloc[-1] != 0 else (1 + res.net.iloc[-1]) ** 0
    assert (1 + res.trades).prod() * open_cost == pytest.approx(total, rel=1e-3)
    assert res.stats["n_trades"] == len(res.trades) > 10


def test_trade_split_win_rate_and_profit_factor():
    idx = pd.date_range("2024-01-01", periods=9, freq="h", tz="UTC")
    held = pd.Series([0, 1, 1, 0, -1, -1, 1, 1, 0], index=idx, dtype=float)
    net = pd.Series([-.001, .02, .01, 0, -.03, .01, .005, .005, 0], index=idx)
    trades = trade_returns(net, held)
    assert len(trades) == 3  # long, short, long (a flip starts a new trade)
    assert trades.iloc[0] == pytest.approx(0.999 * 1.02 * 1.01 - 1)  # entry cost included
    assert trades.iloc[1] == pytest.approx(0.97 * 1.01 - 1)
    stats = trade_stats(trades)
    assert stats["win_rate"] == pytest.approx(2 / 3)
    assert stats["profit_factor"] == pytest.approx(
        (trades.iloc[0] + trades.iloc[2]) / -trades.iloc[1])


def test_strategy_statistics_on_a_known_path():
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    price = pd.Series([100.0, 110.0, 99.0, 99.0, 108.9], index=idx)
    res = run_backtest(pd.Series([1.0, 1.0, 0.0, 1.0, 1.0], index=idx), price, FREE, 5)
    s = res.stats
    assert s["total_return"] == pytest.approx(1.1 * 0.9 * 1.1 - 1)
    assert s["max_drawdown"] == pytest.approx(-0.1)
    assert s["exposure"] == pytest.approx(3 / 5)
    assert s["calmar"] == pytest.approx(s["cagr"] / 0.1)
    downside = np.sqrt(0.1**2 / 5)
    assert s["sortino"] == pytest.approx(res.net.mean() / downside * np.sqrt(5))


def test_vol_target_sizing_shrinks_with_predicted_vol_and_is_capped(cfg):
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    per_bar = np.array([0.001, 0.01, 0.02, np.nan])  # 1h vol; 0.01 is ~94% annualised
    size = vol_scale(pd.Series(per_bar, index=idx), 1, cfg)
    cap, target = cfg.backtest.sizing.max_leverage, cfg.backtest.sizing.target_vol
    assert size.iloc[0] == cap  # calm market: capped, never levered beyond the limit
    assert size.iloc[1] == pytest.approx(target / (0.01 * np.sqrt(8760)))
    assert size.iloc[2] == pytest.approx(size.iloc[1] / 2)
    assert size.iloc[3] == 0.0  # no forecast, no position
    # the same volatility quoted over a 4-bar horizon gives the same size
    assert vol_scale(pd.Series(per_bar * 2, index=idx), 4, cfg).iloc[1] == pytest.approx(
        size.iloc[1])


def test_model_position_uses_only_its_own_row(cfg):
    """Positions at bar t depend on predictions up to t only (sizing cannot peek)."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=300, freq="h", tz="UTC")
    preds = pd.DataFrame({"p_up": rng.uniform(0.4, 0.6, 300),
                          "vol": rng.uniform(0.005, 0.03, 300)}, index=idx)
    full = model_position(preds, 4, 0.02, "vol_target", cfg)
    part = model_position(preds.iloc[:200], 4, 0.02, "vol_target", cfg)
    pd.testing.assert_series_equal(full.iloc[:200], part)
    assert full.abs().max() <= cfg.backtest.sizing.max_leverage


# -------------------------------------------------------------------------- robustness


def test_market_regime_is_known_before_the_bar_and_labels_trends():
    idx = pd.date_range("2024-01-01", periods=400, freq="h", tz="UTC")
    up = np.exp(np.linspace(0, 1, 200))
    price = pd.Series(np.concatenate([up, up[-1] * np.exp(np.linspace(0, -1.5, 200))]), index=idx)
    rc = MarketRegimeConfig(window=50, threshold=0.10)
    regime = R.market_regime(price, rc)
    assert (regime.iloc[:51] == "unknown").all()
    assert (regime.iloc[60:200] == "bull").all() and (regime.iloc[300:] == "bear").all()
    for k in (120, 210, 333):  # truncation invariance: no later price changes a label
        assert regime.iloc[k] == R.market_regime(price.iloc[: k + 1], rc).iloc[k]
        shocked = price.copy()
        shocked.iloc[k:] *= 5  # even the bar's own close does not matter
        assert R.market_regime(shocked, rc).iloc[k] == regime.iloc[k]


def test_monte_carlo_reordering_keeps_the_return_and_is_reproducible():
    rng = np.random.default_rng(1)
    trades = pd.Series(rng.normal(0.002, 0.03, 200))
    mc = MonteCarloConfig(n_paths=300, min_trades=30, seed=7)
    a, b = R.monte_carlo(trades, mc), R.monte_carlo(trades, mc)
    assert a == b
    assert a["mc_dd_p95"] <= a["mc_dd_median"] <= 0
    assert a["mc_ret_p05"] < a["mc_ret_median"] < a["mc_ret_p95"]
    assert 0 <= a["mc_prob_loss"] <= 1
    few = R.monte_carlo(trades.iloc[:10], mc)
    assert few["n_trades"] == 10 and np.isnan(few["mc_ret_median"])
    always_winning = R.monte_carlo(pd.Series(np.full(50, 0.01)), mc)
    assert always_winning["mc_dd_median"] == 0.0 and always_winning["mc_prob_loss"] == 0.0


def test_per_year_and_per_regime_tables_cover_every_bar(close):
    net = close.pct_change().fillna(0.0) * 0.5
    bench = close.pct_change().fillna(0.0)
    preds = pd.DataFrame({"p_up": 0.6, "y_up": (bench > 0).astype(float), "y_ret": bench},
                         index=close.index)
    years = R.by_year(net, bench, preds, 8760)
    assert sum(r["bars"] for r in years) == len(close)
    assert {r["year"] for r in years} == set(close.index.year)
    regime = R.market_regime(close, MarketRegimeConfig(window=200, threshold=0.05))
    regimes = R.by_regime(net, bench, preds, regime, 8760)
    assert [r["regime"] for r in regimes] == [x for x in R.REGIMES if (regime == x).any()]
    assert sum(r["bars"] for r in regimes) == int(regime.isin(R.REGIMES).sum())


def test_a_losing_strategy_is_flagged_and_more_trials_lower_the_dsr():
    def row(symbol, variant, sharpe, ret, sr_bar=0.01):
        return {"symbol": symbol, "horizon": "1h", "variant": variant, "sharpe": sharpe,
                "total_return": ret, "sr_bar": sr_bar, "skew": 0.0, "kurt": 3.0, "n_bars": 20000}

    baselines = pd.DataFrame([
        row("A", "buy_hold", 0.5, 0.4), row("A", "buy_hold_vol_target", 0.7, 0.3),
        row("A", "ma_cross", 0.2, 0.1), row("A", "reversal", -1.0, -0.5),
    ])
    models = pd.DataFrame([
        row("A", "loser", -0.3, -0.2, -0.005),
        row("A", "better_sharpe_lower_return", 0.9, 0.2, 0.015),
        row("A", "beats_bh_not_vol_target", 0.6, 0.5, 0.012),
        row("A", "winner", 1.2, 0.9, 0.03),
    ])
    flagged = R.flag_against_baselines(models, baselines).set_index("variant")
    assert not flagged.loc["loser", "beats_buy_hold"]
    assert not flagged.loc["better_sharpe_lower_return", "beats_buy_hold"]
    assert flagged.loc["beats_bh_not_vol_target", "beats_buy_hold"]
    assert not flagged.loc["beats_bh_not_vol_target", "beats_all_baselines"]
    assert flagged.loc["winner", "beats_all_baselines"]
    assert flagged.loc["winner", "best_baseline_sharpe"] == 0.7

    few = R.deflate(models, pd.Series(dtype=float))
    rng = np.random.default_rng(0)
    many = R.deflate(models, pd.Series(rng.normal(0, 0.012, 500)))
    assert many["n_trials"].iloc[0] == 504
    assert (many["dsr"] <= few["dsr"] + 1e-12).all()
    assert many.set_index("variant").loc["loser", "dsr"] < 0.01


def test_higher_fees_never_help(cfg, close):
    rng = np.random.default_rng(2)
    pos = pd.Series(rng.choice([-1.0, 1.0], len(close)), index=close.index)
    market = Market(close, None)
    returns = [simulate(pos, market, cfg, fee_bps=f).stats["total_return"]
               for f in cfg.backtest.fee_bps]
    assert returns == sorted(returns, reverse=True)
    assert cfg.backtest.latency_bars == 1 and min(cfg.backtest.fee_bps) == 4.0


# -------------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def bt_cfg(small_cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("backtest")
    bt = small_cfg.backtest.model_copy(update={
        "horizons": ["1h", "4h"], "entry_bands": [0.0, 0.02], "fee_bps": [4.0, 10.0],
        "market_regime": MarketRegimeConfig(window=200, threshold=0.05),
        "monte_carlo": MonteCarloConfig(n_paths=100, min_trades=10, seed=1),
        "predictions_dir": out / "preds", "report": out / "report.html",
    })
    return small_cfg.model_copy(update={
        "backtest": bt,
        "cv": small_cfg.cv.model_copy(update={"max_train_bars": 2000}),
        "research": small_cfg.research.model_copy(update={"results_dir": out / "results"}),
    })


@pytest.fixture(scope="module")
def report(bt_cfg):
    inputs = make_inputs(4500)
    return run(bt_cfg, ["RND/USDT"], lambda s: inputs)


def test_random_walk_shows_no_forecasting_skill(report, bt_cfg):
    """On pure noise the forecasts must be indistinguishable from the base rate. (The
    simulated Sharpe on ~100 days of noise is itself noise - it swings between about
    -4 and +3 across seeds - so it is the flags, not its sign, that are checked below.)"""
    fc = report.forecast
    assert len(fc) == 4 and set(fc["window"]) == {"rolling", "expanding"}
    assert ((fc["acc"] - 0.5).abs() < 3 * fc["acc_se"]).all()
    assert not fc["suspected_leakage"].any()
    assert (fc["brier"] > fc["brier_prior"] - 0.002).all()
    assert fc["coverage"].between(0.6, 0.95).all()
    assert (fc["balanced_acc"] - 0.5).abs().max() < 0.06


def test_flags_follow_their_definition_and_every_variant_is_a_trial(report, bt_cfg):
    s = report.strategies
    # 2 windows x 2 sizings x 2 bands x 2 horizons, each one counted as a trial
    assert len(s) == 16 and (s["n_trials"] == 16).all() and s["primary"].sum() == 2
    base = report.baselines.pivot_table(index="horizon", columns="variant", values="sharpe")
    assert set(base.columns) == {"buy_hold", "buy_hold_vol_target", "ma_cross", "reversal",
                                 "random"}
    for r in s.itertuples():
        naive = base.loc[r.horizon].drop("random")
        beats_bh = r.sharpe > r.sharpe_buy_hold and r.total_return > r.total_return_buy_hold
        assert r.beats_buy_hold == beats_bh
        assert r.beats_all_baselines == (
            beats_bh and r.sharpe > naive.max() and r.total_return > 0)
        assert not (r.total_return <= 0 and r.beats_all_baselines)
    assert s["dsr"].between(0, 1).all()
    assert (s.loc[s["sharpe"] < 0, "dsr"] < 0.5).all()  # a losing variant is never credited
    # costs bite: net of fees, slippage and funding is below gross for every variant
    assert (s["sharpe"] < s["sharpe_gross"]).all()


def test_report_file_and_tables_are_written(report, bt_cfg):
    page = bt_cfg.backtest.report.read_text(encoding="utf-8")
    primary = report.strategies[report.strategies["primary"]]
    wins = int(primary["beats_all_baselines"].sum())
    assert f"{wins} of 2 primary configurations beat every baseline after costs" in page
    for r in primary.itertuples():  # every failing configuration is named in the verdict
        listed = f"RND/USDT {r.horizon}" in page.split("Fails to beat the baselines")[-1][:200]
        assert listed == (not r.beats_all_baselines)
    for needle in ("Wintrader backtest report", "✗ fails", "Per market regime",
                   "Monte Carlo trade resampling",
                   "Sharpe by entry threshold and taker fee", "Top features",
                   "Rolling vs expanding", "chart-data"):
        assert needle in page
    assert "http://www.w3.org" in page and "<script src" not in page  # self-contained
    results = bt_cfg.research.results_dir
    for name in ("forecast", "strategies", "baselines", "by_year", "by_regime", "monte_carlo",
                 "sensitivity", "importance"):
        assert (results / f"backtest_{name}.csv").stat().st_size > 0
    sens = pd.read_csv(results / "backtest_sensitivity.csv")
    assert len(sens) == 2 * 2 * 2  # horizons x bands x fees
    cheap, dear = (sens[sens["fee_bps"] == f].set_index(["horizon", "entry_band"])
                   for f in (4.0, 10.0))
    assert (dear["total_return"] <= cheap["total_return"]).all()


def test_cached_predictions_reproduce_the_report(report, bt_cfg, monkeypatch):
    def no_training(*args):
        raise AssertionError("reuse must not retrain")

    monkeypatch.setattr("wintrader.evaluation.predict_symbol", no_training)
    inputs = make_inputs(4500)
    again = run(bt_cfg, ["RND/USDT"], lambda s: inputs, reuse=True)
    cols = ["variant", "horizon", "sharpe", "total_return"]
    pd.testing.assert_frame_equal(again.strategies[cols], report.strategies[cols])


def test_backtest_refuses_data_from_the_holdout(bt_cfg):
    late = make_inputs(4500)
    shift = pd.Timestamp("2025-12-01", tz="UTC") - late.ohlcv.index[0]
    late.ohlcv.index = late.ohlcv.index + shift  # now runs into the locked period
    with pytest.raises(HoldoutAccessError):
        run(bt_cfg, ["RND/USDT"], lambda s: late)


# ---------------------------------------------------------------------- execution study


def _noisy_p(n: int = 3000, seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.Series(0.5 + 0.04 * np.sin(np.arange(n) / 40) + rng.normal(0, 0.02, n), index=idx)


def _runs(signal: pd.Series) -> list[int]:
    """Lengths of the completed non-flat runs of a signal."""
    change = signal != signal.shift()
    lengths = signal.groupby(change.cumsum()).agg(["first", "size"])
    return lengths[lengths["first"] != 0]["size"].iloc[:-1].tolist()


def test_sticky_signal_without_memory_is_the_plain_threshold_rule():
    from wintrader.backtest import signal_from_proba
    from wintrader.research.archive.execution import sticky_signal

    p = _noisy_p()
    for short in (True, False):
        pd.testing.assert_series_equal(sticky_signal(p, 0.02, 0.02, 0, short),
                                       signal_from_proba(p, 0.02, short))


def test_hysteresis_and_minimum_hold_trade_less_and_never_look_ahead():
    from wintrader.research.archive.execution import sticky_signal

    p = _noisy_p()
    plain = sticky_signal(p, 0.02, 0.02, 0, True)
    sticky = sticky_signal(p, 0.02, 0.0, 0, True)
    held = sticky_signal(p, 0.02, 0.02, 24, True)
    flips = lambda s: int((s.diff().abs() > 0).sum())  # noqa: E731
    assert flips(sticky) < 0.5 * flips(plain) and flips(held) < 0.5 * flips(plain)
    assert min(_runs(held)) >= 24 and min(_runs(plain)) == 1
    # a long is only ever left once P(up) is at or below 0.5
    left = (sticky.shift() == 1) & (sticky != 1)
    assert (p[left] <= 0.5).all()
    for s, args in ((sticky, (0.02, 0.0, 0)), (held, (0.02, 0.02, 24))):
        cut = sticky_signal(p.iloc[:1700], *args, True)  # the past never changes
        pd.testing.assert_series_equal(cut, s.iloc[:1700])
        changed = p.copy()
        changed.iloc[1700:] = 0.9
        pd.testing.assert_series_equal(sticky_signal(changed, *args, True).iloc[:1700], cut)


def test_cost_filter_only_blocks_new_positions(cfg):
    from wintrader.research.archive.execution import round_trip_cost, rule_position, sticky_signal

    p = _noisy_p()
    ok = pd.Series(np.arange(len(p)) % 2 == 0, index=p.index)
    s = sticky_signal(p, 0.02, 0.0, 0, True, long_ok=ok, short_ok=ok)
    entered = (s != 0) & (s != s.shift().fillna(0.0))
    assert entered.any() and ok[entered].all()
    assert round_trip_cost(cfg) == pytest.approx(
        2 * (cfg.costs.taker_fee_bps + cfg.costs.slippage_bps) / 1e4)
    preds = pd.DataFrame({"p_up": p, "vol": 0.01, "q10": -0.01, "q50": 0.0, "q90": 0.01})
    assert (rule_position(preds, 1, (0.02, 0.0, 0, 1.0), cfg) == 0).all()  # no expected move
    assert (rule_position(preds, 1, (0.02, 0.0, 0, 0.0), cfg) != 0).any()


def test_nested_choice_sees_earlier_folds_only():
    from wintrader.research.archive.execution import nested_choice

    net = pd.DataFrame({"a": [0.1, 0.1, -0.5, -0.5, 0.2], "b": [-0.1, 0.05, 0.3, 0.3, -9.0],
                        "c": [-0.2] * 5})
    chosen = nested_choice(net, min_prior=1)
    assert chosen == [None, "a", "a", "b", "b"]
    later = net.copy()
    later.iloc[3:] = 99.0  # what happens from fold 3 on cannot change choices up to fold 3
    assert nested_choice(later, 1)[:4] == chosen[:4]
    assert nested_choice(net[["c"]], 1) == [None] * 5  # nothing made money: stay flat
    assert nested_choice(net, min_prior=3)[:3] == [None] * 3


def test_execution_study_reuses_cached_forecasts_and_counts_its_trials(report, bt_cfg):
    from wintrader.research.archive.execution import rules, run_study
    from wintrader.research.common import load_trials

    inputs = make_inputs(4500)
    table = run_study(bt_cfg, ["RND/USDT"], lambda s: inputs)
    n_rules = len(rules(bt_cfg))
    assert len(table) == 2 * (n_rules + 1)  # two horizons; every rule plus "nested"
    ref = table[table["kind"] == "reference"].set_index("horizon")
    primary = report.strategies[report.strategies["primary"]].set_index("horizon")
    assert len(ref) == 2
    for col in ("sharpe", "total_return", "turnover_per_year"):  # same strategy, same number
        assert ref[col].to_dict() == pytest.approx(primary[col].to_dict(), rel=1e-4, abs=1e-6)
    assert ref["dsr"].isna().all()  # already a trial of the backtest, not a new one
    new = table[table["kind"] == "model"]
    assert len(new) == 2 * n_rules and (table["n_trials"] == 16 + len(new)).all()
    assert new["dsr"].between(0, 1).all()
    trials = load_trials(bt_cfg)  # later studies now count these too
    assert len(trials) == len(new) and set(trials["step"]) == {"execution"}
    turnover = table.set_index(["horizon", "variant"])["turnover_per_year"]
    for h in ("1h", "4h"):
        assert turnover[h, "enter=0.02/exit=0/hold=24/cost=0"] < turnover[
            h, "enter=0.02/exit=0.02/hold=0/cost=0"]
    with pytest.raises(FileNotFoundError, match="wintrader backtest"):
        run_study(bt_cfg, ["RND/USDT"], lambda s: make_inputs(4400))


# ------------------------------------------------------------------------ sizing study


def test_target_size_aims_at_the_target_and_is_capped():
    from wintrader.research.sizing import banded, target_size

    idx = pd.date_range("2022-01-01", periods=4, freq="1h", tz="UTC")
    # 24-bar vol forecasts that annualise to 80%, 40%, 20% and "unknown"
    annual = np.array([0.8, 0.4, 0.2, np.nan])
    vol_h = pd.Series(annual * np.sqrt(24 / 8760), index=idx)
    size = target_size(vol_h, 24, 0.4, 1.0, 8760)
    assert size.tolist() == pytest.approx([0.5, 1.0, 1.0, 0.0])  # capped at 1, flat when unknown
    assert target_size(vol_h, 24, 0.4, 3.0, 8760).iloc[2] == pytest.approx(2.0)

    wanted = pd.Series([0.50, 0.52, 0.54, 0.56, 0.40, 0.41], index=range(6))
    assert banded(wanted, 0.0).equals(wanted)
    # 10% band: 0.52 and 0.54 are within 10% of 0.50; 0.56 is not; then 0.40; 0.41 is within
    assert banded(wanted, 0.1).tolist() == [0.50, 0.50, 0.50, 0.56, 0.40, 0.40]


def test_sizing_study_compares_like_with_like_and_counts_its_trials(report, bt_cfg):
    from wintrader.config import SizingStudyConfig
    from wintrader.research.common import load_trials
    from wintrader.research.sizing import run_study, verdicts

    sizing = SizingStudyConfig(symbols=["RND/USDT"], horizons=["1h", "4h"], targets=[0.2, 0.4],
                               rebalance_bands=[0.0, 0.1], primary_band=0.1, max_leverage=1.0)
    c = bt_cfg.model_copy(update={"research": bt_cfg.research.model_copy(update={
        "sizing": sizing, "results_dir": bt_cfg.research.results_dir / "sizing"})})
    inputs = make_inputs(4500)
    table = run_study(c, lambda s: inputs)
    # per horizon: buy-and-hold + 2 targets x 2 bands x (model, naive, constant)
    assert len(table) == 2 * (1 + 2 * 2 * 3)
    model = table[table["kind"] == "model"]
    assert len(model) == 8 and len(load_trials(c)) == 8  # only the model rows are trials
    hold = table[table["variant"] == "buy_hold"].set_index("horizon")
    # one entry trade, annualised over a short sample; fully invested otherwise
    assert (hold["turnover_per_year"] < 5).all() and (hold["avg_abs_position"] > 0.99).all()
    by = table.set_index(["horizon", "variant"])
    for h in ("1h", "4h"):
        # a band trades less than following the forecast exactly; less target, less exposure
        assert by.loc[(h, "model/target=0.4/band=0.1"), "turnover_per_year"] < by.loc[
            (h, "model/target=0.4/band=0"), "turnover_per_year"]
        assert by.loc[(h, "model/target=0.2/band=0.1"), "avg_abs_position"] < by.loc[
            (h, "model/target=0.4/band=0.1"), "avg_abs_position"]
        # the constant benchmark holds the model's own average size and barely trades
        const, mod = by.loc[(h, "constant/target=0.4/band=0.1")], by.loc[
            (h, "model/target=0.4/band=0.1")]
        assert const["avg_abs_position"] == pytest.approx(mod["avg_abs_position"], rel=1e-2)
        assert const["turnover_per_year"] < mod["turnover_per_year"]
        assert mod["realised_vol"] < hold.loc[h, "realised_vol"]
    v = verdicts(table)
    assert len(v) == 2 and set(v.columns) >= {"useful", "better_than_naive"}
    assert (model["max_drawdown"] <= 0).all() and model["sharpe_naive"].notna().all()


def test_spot_positions_never_pay_funding_but_perpetuals_do(cfg, close):
    from wintrader.evaluation.engine import Market

    funding = pd.Series(1e-3, index=close.index)  # a large rate on every bar
    market = Market(close, funding)
    hold = pd.Series(1.0, index=close.index[:500])
    spot = cfg.model_copy(update={"costs": cfg.costs.model_copy(update={"market": "spot"})})
    perp = cfg.model_copy(update={"costs": cfg.costs.model_copy(update={"market": "perp"})})
    s, p = simulate(hold, market, spot), simulate(hold, market, perp)
    assert s.net.sum() > p.net.sum() + 0.1  # ~500 bars x 0.1% of funding
    assert cfg.costs.market == "spot" and cfg.strategy.allow_short is False  # shipped config
