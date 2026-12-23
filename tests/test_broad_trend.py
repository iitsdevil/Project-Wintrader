"""The many-coin test: no hindsight in the coin list, honest wallets, dead coins kept."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import broad_data  # noqa: E402
import broad_trend as bt  # noqa: E402


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), tz="UTC"),
                     dtype=float)


def frame(days, start, volume=1.0, price=1.0):
    i = pd.date_range(start, periods=days, tz="UTC")
    return pd.DataFrame({"close": price, "volume": volume}, index=i)


def test_wallet_earns_only_after_buying_and_pays_both_ways():
    got = bt.sleeve(series([100, 200, 400, 100]), series([0, 1, 0, 0]), cost=0.01)
    assert got.tolist() == pytest.approx([1, 0.99, 2 * 0.99**2, 2 * 0.99**2])


def test_dead_coin_held_to_the_end_takes_the_haircut():
    close, held = series([100, 100, 50]), series([1, 1, 1])
    assert bt.sleeve(close, held, 0.0).iloc[-1] == pytest.approx(0.5)
    assert bt.sleeve(close, held, 0.0, 0.9, dead=True).iloc[-1] == pytest.approx(0.05)
    assert bt.sleeve(close, held, 0.0, 0.9, dead=False).iloc[-1] == pytest.approx(0.5)


def test_coin_list_ignores_everything_after_the_date():
    start = pd.Timestamp("2021-01-01", tz="UTC")
    panel = {"OLD": frame(500, "2020-01-01", 5), "BIG": frame(500, "2020-01-01", 9),
             "NEW": frame(500, "2020-12-01", 99), "GONE": frame(300, "2020-01-01", 50)}
    assert bt.members(panel, start, 30) == ["BIG", "OLD"]
    panel["OLD"].loc[panel["OLD"].index > start, "volume"] = 1e9
    assert bt.members(panel, start, 1) == ["BIG"]


def test_portfolio_keeps_a_coin_that_dies():
    panel = {"A": frame(800, "2019-01-01"), "DEAD": frame(500, "2019-01-01")}
    panel["DEAD"].iloc[-1, 0] = 0.5
    ones = {n: d.close * 0 + 1 for n, d in panel.items()}
    days, coins = bt.run(panel, ones, None, cost=0.0)
    first = days[days.year == 2020]
    assert bt.total(first.hold) == pytest.approx(-0.25)
    assert coins[coins.year == 2020].set_index("coin").died.to_dict() == {"A": False, "DEAD": True}
    assert "DEAD" not in set(coins[coins.year == 2021].coin)


def test_no_edge_for_a_rule_that_always_holds():
    gen = np.random.default_rng(3)
    df = frame(1200, "2019-01-01")
    df["close"] = 100 * np.exp(np.cumsum(gen.normal(0, 0.03, len(df))))
    days, _ = bt.run({"A": df}, {"A": df.close * 0 + 1}, None, cost=0.0)
    assert days.rule.equals(days.hold)


def test_leveraged_tokens_are_left_out_but_jup_and_syrup_are_not():
    assert broad_data.leveraged("BTCUP") and broad_data.leveraged("BEAR")
    assert not broad_data.leveraged("JUP") and not broad_data.leveraged("SYRUP")