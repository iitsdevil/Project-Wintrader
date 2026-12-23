import numpy as np
import pandas as pd


def test_confirmations_and_first_touch(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gap_direction import signals

    idx = pd.date_range("2025-01-01 00:01", periods=55, tz="UTC", freq="min")
    b = pd.DataFrame(dict(low=99.0, high=101.0, close=100.0), index=idx)
    b.iloc[43:44] = [100.0, 105.0, 104.0]
    b.iloc[44] = [102.0, 106.0, 105.0]
    b.iloc[45:47] = [98.0, 105.0, 101.0]
    r = signals(b, "1m")
    assert r.index.tolist() == [idx[45]]
    assert r.iloc[0][["sweep", "structure", "higher"]].all()
    assert r.iloc[0].age == 1
    b.iloc[46:] = [10.0, 15.0, 11.0]
    changed = signals(b, "1m").loc[idx[45]]
    assert changed.ret != r.iloc[0].ret
    assert changed.drop("ret").equals(r.iloc[0].drop("ret"))
    b.iloc[38] = np.nan
    assert idx[45] not in signals(b, "1m").index


def test_adjustment_excludes_current_month_and_boundary(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gap_direction import adjust

    idx = pd.date_range("2025-01-30", periods=4, tz="UTC")
    b = pd.DataFrame(
        dict(
            sweep=True,
            structure=False,
            higher=True,
            score=0.0,
            side=1,
            ret=[1.0, -1.0, -1.0, -1.0],
            target=idx + pd.Timedelta(days=1),
        ),
        index=idx,
    )
    np.testing.assert_allclose(adjust(b, b), [0, 0, 1 / 1001, 1 / 1001])
