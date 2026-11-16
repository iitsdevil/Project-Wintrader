"""Feature registry, stationarity, fractional differencing and target definitions."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from wintrader.features.build import build_feature_matrix
from wintrader.features.indicators import atr, fracdiff, fracdiff_weights
from wintrader.targets import build_targets, triple_barrier


@pytest.fixture(scope="module")
def full(inputs, cfg):
    return build_feature_matrix(inputs, cfg)


# --- registry -------------------------------------------------------------------------
def test_registry_describes_every_column(full, cfg):
    x, registry = full
    assert list(x.columns) == [s.name for s in registry]
    meta = registry.to_frame()
    assert set(meta["group"]) == set(cfg.features.groups)
    assert registry["rsi_14"].group == "momentum" and registry["rsi_14"].lookback == 14
    weekly = registry["htf1w_rsi_14"]
    assert weekly.timeframe == "1w" and weekly.source == "ohlcv"
    assert registry.lookback_bars("1h")["htf1w_rsi_14"] == 14 * 168
    assert registry["funding_rate"].source == "derivatives"
    assert set(registry.names(group="calendar")) >= {"hour_sin", "time_to_funding"}


def test_long_windows_are_dropped_on_coarse_timeframes(full):
    _, registry = full
    assert "htf4h_ema_dist_200" in registry.names()
    assert "htf1w_ema_dist_200" not in registry.names()  # 200 weeks exceeds the 52-bar cap
    assert "htf1w_ema_dist_50" in registry.names()


def test_features_do_not_depend_on_the_price_level(inputs, cfg, full):
    """Stationarity proxy: re-denominating the asset (price x1000) must not move any
    feature. The one deliberate exception is the fractionally differenced log price,
    which keeps a fraction of the level by design."""
    scaled = inputs.ohlcv.copy()
    scaled[["open", "high", "low", "close"]] *= 1000.0
    perp = inputs.perp.copy()
    perp[["open", "high", "low", "close"]] *= 1000.0
    x_scaled, _ = build_feature_matrix(replace(inputs, ohlcv=scaled, perp=perp), cfg)
    exempt = [c for c in full[0].columns if "fracdiff" in c]
    assert exempt == ["fracdiff_close"]
    pd.testing.assert_frame_equal(
        x_scaled.drop(columns=exempt), full[0].drop(columns=exempt),
        check_exact=False, rtol=1e-6, atol=1e-9,
    )


def test_unknown_group_is_rejected(inputs, cfg):
    bad = cfg.model_copy(update={
        "features": cfg.features.model_copy(update={"groups": ["trend", "astrology"]})
    })
    with pytest.raises(ValueError, match="astrology"):
        build_feature_matrix(inputs, bad)


def test_groups_can_be_switched_off(inputs, cfg):
    only = cfg.model_copy(update={"features": cfg.features.model_copy(update={
        "groups": ["returns"],
        "multi_timeframe": cfg.features.multi_timeframe.model_copy(update={"timeframes": []}),
    })})
    _, registry = build_feature_matrix(inputs, only)
    assert {s.group for s in registry} == {"returns"}


# --- fractional differencing ----------------------------------------------------------
def test_fracdiff_weights_and_limits():
    w = fracdiff_weights(0.4, 1e-4, 500)
    assert w[0] == 1.0 and w[1] == pytest.approx(-0.4) and (np.abs(w[1:]) < 1).all()
    assert len(fracdiff_weights(0.4, 1e-4, 50)) == 50  # capped by max_window
    s = pd.Series(np.cumsum(np.random.default_rng(0).normal(size=300)))
    # d = 1 is the ordinary first difference
    pd.testing.assert_series_equal(fracdiff(s, 1.0, 1e-9, 100).iloc[1:], s.diff().iloc[1:])


def test_fracdiff_is_more_stationary_than_the_price_but_keeps_memory(inputs):
    log_c = np.log(inputs.ohlcv["close"])
    fd = fracdiff(log_c, 0.4, 1e-4, 500).dropna()
    # variance of a random walk grows across halves; the fractional difference's much less
    def drift(x: pd.Series) -> float:
        a, b = x.iloc[: len(x) // 2], x.iloc[len(x) // 2:]
        return abs(a.mean() - b.mean()) / x.std()
    assert drift(fd) < drift(log_c)
    assert fd.corr(log_c.loc[fd.index]) > 0.3  # still correlated with the level (memory)
    assert log_c.diff().corr(log_c) < fd.corr(log_c.loc[fd.index])


# --- targets --------------------------------------------------------------------------
def test_targets_are_strictly_future(ohlcv, cfg):
    y = build_targets(ohlcv, cfg.targets)
    log_c = np.log(ohlcv["close"])
    for name, h in cfg.targets.horizons.items():
        ret = y[f"y_ret_{name}"]
        assert ret.iloc[-h:].isna().all() and ret.iloc[:-h].notna().all()
        for col in ("up", "dir", "vol", "tb", "tb_ret", "tb_bars"):
            assert y[f"y_{col}_{name}"].iloc[-h:].isna().all(), col
        t = 1000
        assert ret.iloc[t] == pytest.approx(log_c.iloc[t + h] - log_c.iloc[t])
        expected_vol = np.sqrt((log_c.diff().iloc[t + 1: t + h + 1] ** 2).sum())
        assert y[f"y_vol_{name}"].iloc[t] == pytest.approx(expected_vol)


def test_dead_zone_marks_small_moves_neutral(ohlcv, cfg):
    y = build_targets(ohlcv, cfg.targets)
    width = atr(ohlcv, cfg.targets.atr_window) / ohlcv["close"]
    for name, h in cfg.targets.horizons.items():
        ret, direction = y[f"y_ret_{name}"], y[f"y_dir_{name}"]
        ok = direction.notna()
        small = ret.abs() < cfg.targets.dead_zone.k * width * np.sqrt(h)
        assert (direction[ok & small] == 0).all()
        assert (direction[ok & ~small] == np.sign(ret[ok & ~small])).all()
        assert 0.02 < (direction[ok] == 0).mean() < 0.6  # the neutral class is really used
    # k = 0 reduces to the plain sign label
    plain = cfg.targets.model_copy(update={"dead_zone": cfg.targets.dead_zone.model_copy(
        update={"k": 0.0})})
    y0 = build_targets(ohlcv, plain)
    ok = y0["y_dir_1h"].notna()
    assert (y0.loc[ok, "y_dir_1h"] == np.sign(y0.loc[ok, "y_ret_1h"])).all()


def test_threshold_uses_only_information_known_at_decision_time(ohlcv, cfg):
    """The dead-zone / barrier width at bar t must not change when the future changes."""
    k = 3000
    shocked = ohlcv.copy()
    shocked.iloc[k + 1:, :4] *= 2.0
    a = atr(ohlcv, cfg.targets.atr_window).iloc[: k + 1]
    b = atr(shocked, cfg.targets.atr_window).iloc[: k + 1]
    pd.testing.assert_series_equal(a, b)


def test_triple_barrier_matches_a_brute_force_walk(ohlcv):
    log_c = np.log(ohlcv["close"].iloc[:600])
    width = pd.Series(0.01, index=log_c.index)
    h, up, down = 12, 1.5, 1.0
    tb = triple_barrier(log_c, width, h, up, down)
    x = log_c.to_numpy()
    for t in range(0, len(x) - h, 7):
        label, bars, exit_ret = 0.0, h, x[t + h] - x[t]
        for j in range(1, h + 1):
            r = x[t + j] - x[t]
            if r >= up * 0.01 or r <= -down * 0.01:
                label, bars, exit_ret = (1.0 if r > 0 else -1.0), j, r
                break
        assert tb["label"].iloc[t] == label
        assert tb["bars"].iloc[t] == bars
        assert tb["ret"].iloc[t] == pytest.approx(exit_ret)
    assert tb.iloc[-h:].isna().all().all()
    assert (tb["bars"].dropna() <= h).all()  # never looks beyond the horizon => purge holds
    assert set(tb["label"].dropna().unique()) == {-1.0, 0.0, 1.0}


# ------------------------------------------------------------------------- order flow


def test_taker_imbalance_is_volume_weighted_and_bounded():
    from wintrader.features.orderflow import flow_features, imbalance

    buy = pd.Series([6.0, 0.0, 10.0, 0.0])
    vol = pd.Series([10.0, 10.0, 10.0, 0.0])
    one = imbalance(buy, vol, 1)
    assert one.iloc[:3].tolist() == pytest.approx([0.2, -1.0, 1.0]) and np.isnan(one.iloc[3])
    # two bars: (6 + 0) bought of 20 traded -> -0.4, not the mean of 0.2 and -1.0
    assert imbalance(buy, vol, 2).iloc[1] == pytest.approx(-0.4)
    flow = pd.DataFrame({"taker_buy_base": buy, "volume": vol, "quote_volume": vol * 100,
                         "trades": [5.0, 5.0, 0.0, 0.0]})
    native, lookbacks = flow_features(flow, [2], 3, "perp_")
    assert set(native) == set(lookbacks) == {
        "perp_flow_imb_1", "perp_flow_imb_2", "perp_flow_imb_z_3",
        "perp_flow_trade_size_z_3", "perp_flow_trades_z_3"}
    assert lookbacks["perp_flow_imb_2"] == 2 and native.abs().max().max() <= 3  # no inf


def test_order_flow_group_covers_spot_perp_and_their_gap(full, inputs, cfg):
    x, registry = full
    names = registry.names(group="orderflow")
    assert len(names) == 15 and "flow_spot_perp_gap_24" in names
    assert {registry[n].source for n in names} == {"orderflow"}
    assert x["flow_imb_1"].between(-1, 1).all()
    # the newest bar's flow is the row stamped with that bar, nothing later
    flow = inputs.series["taker_flow"]
    expected = 2 * flow["taker_buy_base"] / flow["volume"] - 1
    pd.testing.assert_series_equal(x["flow_imb_1"], expected.reindex(x.index),
                                   check_names=False, check_freq=False)


def test_a_switched_off_group_does_not_invalidate_cached_predictions(inputs, cfg):
    from wintrader.evaluation.engine import run_fingerprint

    def with_flow(c, **changes):
        flow = c.features.orderflow.model_copy(update=changes)
        return c.model_copy(update={"features": c.features.model_copy(update={"orderflow": flow})})

    off = cfg.model_copy(update={"features": cfg.features.model_copy(update={
        "groups": [g for g in cfg.features.groups if g != "orderflow"]})})
    assert run_fingerprint(inputs, with_flow(off, z_window=99)) == run_fingerprint(inputs, off)
    assert run_fingerprint(inputs, with_flow(cfg, z_window=99)) != run_fingerprint(inputs, cfg)
    assert run_fingerprint(inputs, cfg) != run_fingerprint(inputs, off)
