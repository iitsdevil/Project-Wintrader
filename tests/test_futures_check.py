import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import futures_monitor as fm


def test_snapshot_age_and_duplicates():
    con = sqlite3.connect(":memory:")
    o = dict(s="BTCUSDT", T=100000, S="SELL", ap="100", z="2")
    for now in [101, 102]:
        fm.record(con, dict(e="forceOrder", o=o), ["BTCUSDT"], now)
    assert fm.snapshot(con, {"forced_orders"}, "BTCUSDT", 105)["events"] == [
        dict(side="SELL", n=1, usd=200)
    ]
    assert not fm.snapshot(con, {"forced_orders"}, "BTCUSDT", 3800)["events"]


def test_lags_and_missing_day(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import futures_replay as f

    start = pd.Timestamp("2024-01-01", tz="UTC")
    monkeypatch.setattr(f, "ROOT", tmp_path)
    for k in ["BTCUSDT-metrics", "BTCUSD_PERP-liquidationSnapshot"]:
        (tmp_path / f"{k}-2024-01-01.zip").touch()
    ms = start.value // 10**6

    def read(path):
        if "metrics" in path.name:
            return pd.DataFrame(
                dict(
                    create_time=pd.date_range(start, periods=13, freq="5min"),
                    sum_open_interest=np.arange(13) + 1,
                )
            )
        if "funding" in path.name:
            return pd.DataFrame(
                dict(calc_time=[ms], funding_interval_hours=[8], last_funding_rate=[0.01])
            )
        return pd.DataFrame(
            dict(time=[ms + 3600000] * 2, side=["SELL"] * 2, accumulated_fill_quantity=[2] * 2)
        )

    monkeypatch.setattr(f, "read", read)
    x = f.factors("BTCUSDT", start, start + pd.Timedelta(days=2), True)
    assert x.oi.first_valid_index() == x.index[66]
    assert x.funding.first_valid_index() == x.index[1]
    assert x.liquidations.iloc[61] == 0 and x.liquidations.iloc[62] == -1
    assert x.liquidations.iloc[1450:].isna().all()


def test_replay_matched():
    r = pd.read_csv("results/futures.csv")
    assert len(r) == 95
    assert (r.n <= r.matched).all() and (r.matched <= r.eligible).all()
    assert (r.groupby(["pair", "h", "month"]).original.nunique() == 1).all()
    assert set(r.loc[r.model == "All", "month"]) == {"2024-03"}
