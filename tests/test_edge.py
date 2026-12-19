from pathlib import Path

import pandas as pd


def test_prior_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import edge_replay as e

    idx = pd.date_range("2025-01-27 19:00", periods=104, freq="h", tz="UTC")
    f = pd.DataFrame(
        dict(target=idx + pd.Timedelta(hours=1), score=0.1, group=0, ret=0.01), index=idx
    )
    f.loc[idx[100] :, "ret"] = -0.9
    out = e.estimate(f, f)
    assert not out.enter.iloc[:101].any()
    assert out.history.iloc[-1] == 100 and out.enter.iloc[-1]
    f.loc[idx[0], "score"] = -0.1
    assert not e.estimate(f, f).enter.any()


def test_results():
    r = pd.read_csv("results/edge.csv")
    assert len(r) == 60
    assert r.loc[r.calls == 0, "net_bp"].isna().all()
    assert (r.calls <= r.bars).all()
    assert ((r.net_bp - r.stress_bp).dropna() - 10).abs().max() < 1e-6
