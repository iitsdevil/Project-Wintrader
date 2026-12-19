import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader import breakout as br


def test_prior_only_policy():
    scores = pd.Series(np.linspace(0.1, 0.5, 200))
    scores.iloc[2] = 0.95
    other = pd.Series(0.25, index=scores.index)
    s = br.policy(scores, other, 0.75, "4h")
    assert s.standard.sum() == 1 and s.expanded.iloc[2]
    assert s.limit.iloc[:120].isna().all()
    assert s.limit.iloc[120] == pytest.approx(s.blend.iloc[:120].quantile(0.8))
    assert (s.standard <= s.expanded).all() and s.expanded.iloc[120]
    assert br.policy(scores, other + 1, 0.75, "4h").standard.equals(s.standard)
    other.iloc[120:] = 0
    changed = br.policy(scores, other, 0.75, "4h")
    assert changed.limit.iloc[120] == s.limit.iloc[120]
    assert not changed.expanded.iloc[120]
    with pytest.raises(ValueError):
        br.policy(scores, other.iloc[::-1], 0.75, "4h")


def test_budget():
    x = np.array([1, 2, 2, 2, 3, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(br.budget(x, 20), [0, 1 / 3, 1 / 3, 1 / 3, 1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(br.budget(x * 0, 10), 0.1)


def test_inputs_observe_only_closed_candles():
    idx = pd.date_range("2025-01-01", periods=3601, freq="min", tz="UTC")
    p = 100 + np.sin(np.arange(len(idx)) * 0.1)
    minute = pd.DataFrame(dict(close=p, volume=1.0), index=idx)
    b = minute.iloc[::15].copy()
    b["volume"] = 15.0
    b["quote"] = 15 * b.close
    b["buy"] = 6.0
    b["high"] = b.close + 1
    b["low"] = b.close - 1
    bands = b[["high", "low"]].copy()
    market = pd.DataFrame({"a": b.close, "b": b.close * 2, "c": b.close / 2})

    def calc():
        return br.inputs(b, market, minute, "a", 0, "15m", bands)

    t = b.index[-3]
    before = calc().loc[t, br.RISK + br.SIDE]
    assert np.isfinite(before).all()
    for obj in [b, minute, bands, market]:
        obj.loc[obj.index > t] = 50.0
    pd.testing.assert_series_equal(before, calc().loc[t, br.RISK + br.SIDE])
    minute.loc[t - pd.Timedelta(minutes=1)] = np.nan
    assert np.isnan(calc().loc[t, "realized"])
    minute.drop(index=t, inplace=True)
    with pytest.raises(ValueError):
        calc()


def test_direction_artifacts():
    for h in ["15m", "1h", "4h"]:
        fit = json.loads(Path(f"results/breakout/models/{h}.json").read_text())["direction"]
        assert fit["features"] == br.SIDE
        p = br.direction(pd.DataFrame([np.zeros(len(br.SIDE))] * 3, columns=br.SIDE), fit)
        assert np.all((0 < p) & (p < 1))
        parts = br.forecast_parts(np.array([0, 0.3, 1]), p)
        np.testing.assert_allclose(parts.sum(axis=1), 1)
        np.testing.assert_allclose(parts[:, 1], [1, 0.7, 0])
        np.testing.assert_allclose(parts[1, 2], 0.3 * p[1])


def test_published_replay():
    root = Path("src/wintrader/web/static")
    report = json.loads((root / "studio.breakout.json").read_text())
    for h, examples in report["examples"].items():
        old = json.loads((root / f"studio.{h}.json").read_text())
        for pair, a in examples.items():
            assert a["times"] == old[pair]["times"]
            assert all(not s or w for s, w in zip(a["standard"], a["expanded"], strict=True))
            if "side" in a:
                assert a["breach"] == old[pair]["outside"]
                np.testing.assert_allclose(
                    np.array(a["inside"]) + a["higher"] + a["lower"], 1, atol=2e-7
                )
    for a in report["alerts"]:
        if a["policy"] == "expanded":
            base = next(
                r
                for r in report["alerts"]
                if r["policy"] == "p90"
                and r["model"] in ("surge", "breakout")
                and all(r[k] == a[k] for k in ("pair", "target", "h"))
            )
            assert a["hits"] >= base["hits"] and a["false_alerts"] >= base["false_alerts"]
