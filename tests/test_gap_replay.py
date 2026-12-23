from pathlib import Path

import numpy as np
import pandas as pd


def test_touch_boundaries(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gap_replay import outcomes

    b = pd.DataFrame({"low": [9] + [14] * 23, "close": [15] * 24})

    def run():
        return outcomes(b, np.array([0]), np.array([12]), np.array([10]), 1)

    assert run()["touch"] == 0
    b.loc[20, "low"] = 11
    assert run() == dict(n=1, touch=1, half=1, filled=0, broken=0, bounce=1, wait=20)
    b.loc[20, ["close", "low"]] = 9
    assert run()["broken"] == run()["filled"] == 1


def test_paired_counts():
    rows = pd.read_csv("results/gaps.csv")
    assert len(rows) == 60
    assert rows.groupby(["pair", "h", "side"]).n.nunique().eq(1).all()
    assert ((rows.filled <= rows.half) & (rows.half <= rows.touch) & (rows.touch <= rows.n)).all()
