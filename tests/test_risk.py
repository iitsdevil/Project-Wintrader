"""Risk-sizing aid: the arithmetic, its limits and its labelling."""

from __future__ import annotations

import numpy as np
import pytest

from wintrader import risk


def _plan(cfg, **kw):
    args = dict(price=100.0, vol_h=0.02, q_low=-0.03, q_high=0.025, h=4, cfg=cfg,
                account=10_000.0, risk_pct=1.0, stop_mult=2.0, target_vol=0.3)
    return risk.plan(**{**args, **kw})


def test_stop_and_risk_based_size_lose_exactly_the_chosen_share(cfg):
    p = _plan(cfg, risk_pct=0.5)  # small enough not to hit the leverage cap
    stop, rb = p["stop"], p["risk_based"]
    assert stop["long_stop_price"] == pytest.approx(100 * np.exp(-0.04))
    assert stop["short_stop_price"] == pytest.approx(100 * np.exp(0.04))
    assert stop["distance_pct"] == pytest.approx(100 * (1 - np.exp(-0.04)))
    assert rb["risk_amount"] == 50.0 and not rb["capped"]
    # being stopped out costs the chosen share of the account, no more
    assert rb["loss_if_stopped"] == pytest.approx(50.0)
    assert rb["units"] * (100 - stop["long_stop_price"]) == pytest.approx(50.0)
    assert rb["leverage"] == pytest.approx(rb["notional"] / 10_000)
    assert p["range_low"] == pytest.approx(100 * np.exp(-0.03))
    assert p["range_high_pct"] == pytest.approx(100 * np.expm1(0.025))
    assert stop["inside_forecast_range"] is False  # 4% away; the range ends at -3% / +2.5%
    assert _plan(cfg, stop_mult=1.0)["stop"]["inside_forecast_range"] is True


def test_sizes_shrink_as_forecast_volatility_rises_and_are_capped(cfg):
    calm, wild = _plan(cfg, vol_h=0.004, risk_pct=0.5), _plan(cfg, vol_h=0.04, risk_pct=0.5)
    assert wild["risk_based"]["notional"] < calm["risk_based"]["notional"]
    assert wild["vol_target"]["exposure"] < calm["vol_target"]["exposure"]
    annual = 0.04 / np.sqrt(4) * np.sqrt(cfg.evaluation.bars_per_year)
    assert wild["forecast_vol_annualised_pct"] == pytest.approx(100 * annual)
    assert wild["vol_target"]["exposure"] == pytest.approx(0.3 / annual)
    # a tight stop would need more than the whole account: capped, and the loss is smaller
    tight = _plan(cfg, vol_h=0.001, risk_pct=1.0)
    assert tight["risk_based"]["capped"] and tight["risk_based"]["leverage"] == pytest.approx(
        cfg.risk.max_leverage)
    assert tight["risk_based"]["loss_if_stopped"] < tight["risk_based"]["risk_amount"]
    assert tight["vol_target"]["capped"] and tight["vol_target"]["exposure"] == cfg.risk.max_leverage


def test_bad_requests_are_refused(cfg):
    for bad in ({"risk_pct": cfg.risk.max_risk_pct + 1}, {"risk_pct": 0.0}, {"account": 0.0},
                {"vol_h": 0.0}, {"stop_mult": -1.0}, {"target_vol": 0.0}):
        with pytest.raises(ValueError):
            _plan(cfg, **bad)


def test_the_tool_never_mentions_direction(cfg):
    p = _plan(cfg)
    flat = str(p).lower()
    assert "p_up" not in flat and "signal" not in flat and "buy" not in flat
    assert "not a trade signal" in risk.LABEL and "direction" in risk.LABEL
