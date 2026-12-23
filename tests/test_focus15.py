import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader import focus15 as fx


def test_threshold_uses_only_existing_positives_and_includes_ties():
    scores = np.array([0.1, 0.1, 0.8, 0.3, 0.3, 0.9])
    events = np.array([0, 1, 0, 1, 1, 1])
    assert fx.cutoff(scores, events, 2) == 0.3
    assert (scores >= fx.cutoff(scores, events, 0)).sum() == 0
    with pytest.raises(ValueError):
        fx.cutoff(scores, events, 5)
    with pytest.raises(ValueError):
        fx.cutoff(np.full(6, np.nan), events, 2)


def test_scaled_training_and_symmetry():
    rng = np.random.default_rng(8)
    d = pd.DataFrame(rng.normal(size=(300, len(fx.SIGNED))), columns=fx.SIGNED)
    d["up_edge"] = 0.005
    d["down_edge"] = -0.005
    d["future_return"] = np.tile([0.003, -0.003, 0.01, -0.01, 0.005, -0.005], 50)
    model = fx.direction_fit(d, False)
    assert model["training_rows"] == 100
    augmented = fx.direction_fit(d, True)
    assert augmented["training_rows"] > 100
    for m in (model, augmented):
        p = fx.direction(d, m)
        np.testing.assert_allclose(fx.direction(-d, m), 1 - p)
        changed = d.copy()
        changed["future_return"] = 0
        np.testing.assert_allclose(p, fx.direction(changed, m))


def test_15m_causality_and_finite_features():
    idx = pd.date_range("2024-01-01", freq="min", periods=14400, tz="UTC")
    rng = np.random.default_rng(90)
    p = 100 + np.cumsum(rng.normal(scale=0.1, size=len(idx)))
    minute = pd.DataFrame(dict(close=p, volume=10.0, quote=10 * p, buy=6.0), index=idx)
    b = minute.iloc[::15].copy()
    b["high"] = b.close + 1
    b["low"] = b.close - 1
    b[["volume", "quote", "buy"]] *= 15
    market = pd.DataFrame(dict(a=b.close, b=b.close * 0.5, c=b.close * 2))
    band = b[["high", "low"]].copy()
    t = b.index[-4]

    def calc():
        return fx.features(b, market, minute, "a", 0, band).loc[t, fx.RISK + fx.SIGNED]

    before = calc()
    assert np.isfinite(before).all()
    assert "future_return" not in before and len(set(fx.RISK)) == len(fx.RISK)
    for frame in (minute, b, band, market):
        frame.loc[frame.index > t] = 1.0
    pd.testing.assert_series_equal(before, calc())


def test_replay_and_thresholds():
    root = Path("results/focus15")
    static = Path("src/wintrader/web/static")
    result = json.loads((static / "studio.focus15.json").read_text())
    old = json.loads((static / "studio.15m.json").read_text())
    for pair, s in result["sample"].items():
        assert s["times"] == old[pair]["times"]
        assert len(s["times"]) == 120
        assert (np.array(s["focus_standard"]) <= s["focus_wide"]).all()
        assert (np.array(s["per_coin"]) <= s["per_coin_wide"]).all()
        assert (np.array(s["confident"]) <= s["b_standard"]).all()
    for year in [2025, 2026]:
        fit = json.loads((root / f"{year}.json").read_text())
        assert fit["models"]["multi"]["features"] == fx.SIGNED
        assert fit["levels"]["standard"]["focus"] >= fit["levels"]["wide"]["focus"]
    a = pd.DataFrame(result["alerts"])
    a = a[a.pair == "all"]
    base = a[a.policy == "original"].iloc[0]
    assert (base.n, base.events, base.hits, base.false_alerts) == (117786, 19762, 3777, 4192)
    assert a[a.policy == "top10"].alerts.round(6).nunique() == 1
    for name, hits, false_alerts in [("per_coin", 3932, 4153), ("per_coin_wide", 8619, 17609)]:
        local = a[a.policy == name].iloc[0]
        assert (local.hits, local.false_alerts) == (hits, false_alerts)
    sides = pd.DataFrame(result["direction"])
    sides = sides[sides.pair == "all"]
    for _, part in sides.groupby("policy"):
        assert part.breaks.nunique() == part.issued.nunique() == 1
    assert sides[sides.policy == "standard"].breaks.iloc[0] == 5032
