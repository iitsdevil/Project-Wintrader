from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import market_state


def test_trend_holding_delay_and_gap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from trend_hold import trades

    idx = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC").delete(5)
    f = pd.DataFrame(
        dict(
            state=[1, 1, 1, 0, 1, 1, 0],
            score=[1, -1, -1, 1, 1, -1, 1],
            target=idx + pd.Timedelta(hours=1),
            ret=[1, 0.01, 0.02, -0.01, 1, 1, 1],
        ),
        index=idx,
    )
    events, stats = trades(f, "score")
    assert len(events) == 1 and stats["held"] == 3
    assert events.opened.iloc[0] == idx[1] and events.closed.iloc[0] == idx[4]
    np.testing.assert_allclose(stats["total"], 1.01 * 1.02 * 0.99 * 0.999**2 - 1)


def test_regime():
    x = pd.Series(100.0 + np.arange(120))
    assert market_state.current(x)["name"] == "Uptrend"
    assert market_state.current(400 - x)["name"] == "Downtrend"
    assert market_state.current(x * 0 + 100)["name"] == "Range"
    original = market_state.detect(x)
    x.iloc[-1] = 500
    assert market_state.current(x)["name"] == "High volatility"
    pd.testing.assert_frame_equal(original.iloc[:-1], market_state.detect(x).iloc[:-1])
    x.iloc[-10] = np.nan
    assert market_state.detect(x).index.max() < x.index[-10]


def test_purge_and_freeze(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from regime_replay import prior

    idx = pd.to_datetime(
        ["2025-01-30", "2025-01-31", "2025-02-01", "2026-11-20", "2026-12-01"], utc=True
    )
    f = pd.DataFrame(
        dict(
            state=1,
            base=0.05,
            ret=[0.01, -0.01, 0.02, -0.1, 0.1],
            target=idx + pd.Timedelta(days=1),
            recent=[False] * 3 + [True] * 2,
        ),
        index=idx,
    )
    a = prior(f)
    assert a["count"].tolist() == [0, 0, 1, 2, 2]
    assert a.score.iloc[-1] == a.score.iloc[-2]
    assert not a.gate.any()
    f.loc[idx[-1], "state"] = 3
    assert prior(f)["count"].iloc[-1] == 0


def test_summary():
    r = pd.read_csv("results/regime.csv")
    assert len(r[r.state == "All"]) == 45
    for _, part in r.groupby(["pair", "h", "period"]):
        for col in ["bars", "n", "correct", "model_calls", "filter_calls"]:
            assert part[part.state == "All"][col].item() == part[part.state != "All"][col].sum()
