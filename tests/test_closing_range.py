"""Tightening ranges: only past prices, the same live as in the test, and nothing on gaps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader import closing_range as cr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import closing_range as study  # noqa: E402

OPEN = 1_760_400_000 // 14400 * 14400


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"1h": {"share": [0.95 - 0.07 * i for i in range(11)],
                                       "power": 0.4}}))
    return path


def prices(n=400, end=OPEN + 3600):
    gen = np.random.default_rng(2)
    at = end - 300 * np.arange(n - 1, -1, -1)
    return pd.Series(np.exp(np.cumsum(gen.standard_t(4, n) * 0.001)), index=at)


def test_live_equals_the_test_and_ignores_later_prices(table):
    five = prices()
    opening = pd.DataFrame({"price": five[OPEN], "low": five[OPEN] * 0.99,
                            "high": five[OPEN] * 1.012}, index=[OPEN])
    replay = study.running(five, opening, "1h", "X").set_index("slot")
    assert list(replay.index) == list(range(1, 12))
    for slot in (1, 5, 11):
        now = OPEN + slot * 300
        got = cr.current(five[five.index <= now], "1h", OPEN, -0.01, 0.012, table)
        r = replay.loc[slot]
        g = cr.share("1h", slot, r.calmer, table)
        assert got["price"] == r.price and got["at"] == now
        assert got["low"] == pytest.approx(r.price * (1 - 0.01 * g))
        assert got["high"] == pytest.approx(r.price * (1 + 0.012 * g))


def test_no_range_before_the_first_step_after_the_close_or_with_a_gap(table):
    five = prices()

    def ask(x):
        return cr.current(x, "1h", OPEN, -0.01, 0.01, table)

    assert ask(five[five.index <= OPEN]) is None
    assert ask(five) is None  # the candle has closed
    running = five[five.index <= OPEN + 1500]
    assert ask(running) is not None
    assert ask(running.drop(OPEN - 3000)) is None
    assert ask(running.tail(150)) is None
    assert cr.current(running, "5m", OPEN, -0.01, 0.01, table) is None


def test_clock_shares_match_a_random_walk():
    """On a pure random walk the fitted table must recover the square root of time left."""
    gen = np.random.default_rng(1)
    n = 60_000
    steps = gen.normal(0, 0.001, (n, 12))
    path = np.cumprod(1 + steps, axis=1)
    d = pd.concat([pd.DataFrame({
        "slot": j, "price": path[:, j - 1], "outcome": path[:, -1], "open": 1.0, "down": -0.004,
        "up": 0.004, "calmer": 1.0}) for j in range(1, 12)])
    want = np.sqrt(1 - np.arange(1, 12) / 12)
    np.testing.assert_allclose(study.shares(d, 0.0), want, atol=0.02)
