"""Options prices and announcement dates: only what was known at each close is used."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import outside_data  # noqa: E402
import outside_range as study  # noqa: E402

HOUR = 3600


def close(step: int, n: int = 600) -> pd.Series:
    gen = np.random.default_rng(3)
    return pd.Series(100 * np.exp(np.cumsum(gen.normal(0, 0.004, n))), np.arange(1, n + 1) * step)


def index(n: int = 700) -> pd.Series:
    gen = np.random.default_rng(4)
    return pd.Series(60 * np.exp(np.cumsum(gen.normal(0, 0.01, n))), np.arange(1, n + 1) * HOUR)


@pytest.mark.parametrize("step", [300, 900, HOUR, 4 * HOUR])
def test_options_use_only_hours_that_had_closed(step):
    c, dvol = close(step), index(2500)
    t = int(c.index[400])
    later = dvol.copy()
    later[later.index > t] *= 3
    a, b = study.options(c, dvol, step), study.options(c, later, step)
    pd.testing.assert_frame_equal(a.loc[:t], b.loc[:t])
    assert not a.loc[t + 1:].equals(b.loc[t + 1:])
    known = dvol[dvol.index <= t]
    assert a.dvol1[t] == pytest.approx(np.log(known.iloc[-1] / known.iloc[-2]))


def test_a_stale_options_price_is_missing_not_reused():
    c, dvol = close(HOUR), index().drop(300 * HOUR)
    f = study.options(c, dvol, HOUR)
    assert f.loc[300 * HOUR].isna().all() and f.loc[301 * HOUR, "dvol"] == f.loc[301 * HOUR, "dvol"]


def test_an_announcement_counts_only_in_the_candle_that_contains_it():
    t = pd.Index(np.arange(1, 400) * 4 * HOUR)
    event = int(t[50]) + 2 * HOUR
    on_open = int(t[90])
    f = study.dates(t, 4 * HOUR, {"fed": np.array([event, on_open]), "cpi": np.array([], int)})
    assert list(f.index[f.inside_fed == 1]) == [t[50], t[90]]
    assert f.to_fed[t[50]] == 2 and f.to_fed[t[49]] == 6
    assert f.since_fed[t[51]] == 2
    assert f.to_fed[t[0]] == study.CAP and (f.inside_cpi == 0).all() and (f.to_cpi == study.CAP).all()


def test_announcement_times_follow_new_york_and_skip_what_was_not_known(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    e = {k: pd.to_datetime(v, unit="s", utc=True) for k, v in study.announcements().items()}
    assert set(e["fed"].hour) == {18, 19} and set(e["cpi"].hour) == {12, 13}
    assert len(e["fed"]) == 41 and len(e["cpi"]) == 58
    moved = e["cpi"][(e["cpi"] >= "2025-10-01") & (e["cpi"] < "2026-01-01")]
    lock = pd.Timestamp("2026-02-13", tz="UTC")
    assert len(moved) == 0 and max(e["cpi"].max(), e["fed"].max()) < lock
    assert pd.Timestamp("2025-08-22 18:00", tz="UTC") not in e["fed"]


def test_the_locked_period_is_never_requested():
    with pytest.raises(ValueError, match="locked"):
        outside_data.fetch(None, outside_data.LOCK - HOUR, outside_data.LOCK + 1)


def test_every_model_is_trained_on_the_same_rows_before_the_cut(monkeypatch, tmp_path):
    n, step = 900, HOUR
    c = close(step, n)
    b = pd.DataFrame({"high": c * 1.002, "low": c * 0.998, "close": c, "quote": 1e6})
    f = study.features(b, "BTCUSDT", "1h", index(n), {"fed": np.array([500 * HOUR]),
                                                      "cpi": np.array([600 * HOUR])})
    seen = {}
    monkeypatch.setattr(study.study, "fit",
                        lambda kind, x, y, h, folder: seen.update({folder.name: (x, y)}))
    end = 700 * HOUR
    study.train({"BTCUSDT": (b, f)}, ["learned-1", *study.CANDIDATES], "1h", end, tmp_path)
    rows = {name: list(x.index) for name, (x, _) in seen.items()}
    assert all(r == rows["learned-1"] for r in rows.values())
    assert max(rows["learned-1"]) == end - 2 * HOUR  # its target closed before the cut
    assert not set(study.OPTIONS + study.DATES) & set(seen["learned-1"][0].columns)
    assert set(study.OPTIONS + study.DATES) <= set(seen["both"][0].columns)
