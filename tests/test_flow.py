import numpy as np
import pandas as pd
import pytest

from wintrader import collector, evidence, flow, pulse


def test_past_only():
    rng = np.random.default_rng(23)
    bars = pd.DataFrame(
        dict(
            close=rng.uniform(95, 105, 820),
            volume=10,
            high=106,
            low=93,
            quote=rng.uniform(900, 1100, 820),
            buy=rng.uniform(0, 10, 820),
        )
    )
    a = flow.signals(bars)
    assert a.joint.first_valid_index() == 743
    assert a.reference.iloc[-1] == pulse.estimate(bars.close).p.iloc[-1]
    pd.testing.assert_series_equal(flow.signals(bars.iloc[:760]).iloc[-1], a.iloc[759])
    bars.loc[755, "volume"] = 0
    assert pd.isna(flow.signals(bars).joint.iloc[-1])


def test_orderbook():
    assert collector.book(dict(bids=[[99, 30]], asks=[[101, 10]])) == (99, 101, 200, 0.5)
    for bad in [98, float("nan")]:
        with pytest.raises(ValueError):
            collector.book(dict(bids=[[99, 30]], asks=[[bad, 10]]))


def test_events_group_and_wait():
    t = pd.Timestamp("2026-12-14 12:00", tz="UTC")
    frame = pd.DataFrame(
        [
            dict(
                first_seen=t,
                published=t - pd.Timedelta(minutes=m),
                link="https://example.org",
                title="market",
                source="test",
            )
            for m in [1, 2, 180]
        ]
    )
    origin = int(t.timestamp()) + 60
    prices = {origin: 100, origin + 60: 105, origin - 86400: 100, origin + 60 - 86400: 99}
    assert evidence.events(frame, prices, origin - 1) == []
    assert evidence.events(frame, prices, origin)[0]["windows"] == {}
    e = evidence.events(frame, prices, origin + 60)[0]
    assert e["count"] == 2
    assert e["windows"]["1m"] == pytest.approx(dict(move=0.05, n=1, normal=0.01))


def test_background_records_settle_without_browser(tmp_path, monkeypatch):
    db = tmp_path / "pulse.sqlite"
    end = 750 * 60
    bars = [
        dict(time=i * 60, close=100 + i % 3, high=105, low=95, volume=20, quote=2000, buy=12)
        for i in range(752)
    ]
    monkeypatch.setattr(collector.summary, "fetch_candles", lambda *a, **k: bars)
    monkeypatch.setattr(collector.time, "time", lambda: end + 1)
    collector.forecast(db, "BTCUSDT", "1m")
    end += 60
    collector.forecast(db, "BTCUSDT", "1m")
    with collector.sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM shadow").fetchone()[0] == 2
        assert con.execute("SELECT COUNT(outcome) FROM calls").fetchone()[0] == 1
        assert con.execute("SELECT MAX(t) FROM closes").fetchone()[0] == end
