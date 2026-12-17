from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from wintrader.backtest import overlap_position, run_backtest, signal_from_proba
from wintrader.config import CostConfig

FREE = CostConfig(taker_fee_bps=0, slippage_bps=0, funding_bps_per_8h=0)
COSTLY = CostConfig(taker_fee_bps=5, slippage_bps=2, funding_bps_per_8h=1)


@pytest.fixture(scope="module")
def close() -> pd.Series:
    return make_ohlcv(2000)["close"]


def test_flat_position_earns_nothing(close):
    res = run_backtest(pd.Series(0.0, index=close.index), close, COSTLY, 8760)
    assert res.stats["total_return"] == 0.0


def test_buy_and_hold_matches_asset_return_minus_entry_cost(close):
    pos = pd.Series(1.0, index=close.index)
    free = run_backtest(pos, close, FREE, 8760)
    assert free.stats["total_return"] == pytest.approx(close.iloc[-1] / close.iloc[0] - 1)
    fee_only = CostConfig(taker_fee_bps=5, slippage_bps=2, funding_bps_per_8h=0)
    paid = run_backtest(pos, close, fee_only, 8760)
    expected = (1 - 7e-4) * close.iloc[-1] / close.iloc[0] - 1
    assert paid.stats["total_return"] == pytest.approx(expected)


def test_signal_cannot_profit_from_its_own_bar(close):
    """A 'signal' equal to the sign of the SAME bar's return is not tradable in time.
    With correct timing it earns ~nothing on a random walk; with a timing bug it would
    capture every move."""
    ret = close.pct_change().fillna(0)
    res = run_backtest(np.sign(ret), close, FREE, 8760)
    perfect = ret.abs().sum()
    assert abs(res.gross.sum()) < 0.1 * perfect


def test_costs_and_funding_reduce_returns(close):
    rng = np.random.default_rng(1)
    pos = pd.Series(rng.choice([-1.0, 1.0], len(close)), index=close.index)
    free, paid = run_backtest(pos, close, FREE, 8760), run_backtest(pos, close, COSTLY, 8760)
    assert paid.stats["total_return"] < free.stats["total_return"]
    assert (paid.net <= free.net + 1e-15).all()


def test_execution_lag_delays_the_position(close):
    pos = pd.Series(0.0, index=close.index)
    pos.iloc[10:] = 1.0
    res = run_backtest(pos, close, FREE, 8760, lag=2)
    assert res.gross.iloc[:13].abs().sum() == 0.0  # first earning bar is 10 + lag + 1
    assert res.gross.iloc[13] == pytest.approx(close.iloc[13] / close.iloc[12] - 1)


def test_signal_band_and_overlap():
    p = pd.Series([0.50, 0.53, 0.47, 0.515])
    assert signal_from_proba(p, 0.02, True).tolist() == [0.0, 1.0, -1.0, 0.0]
    assert signal_from_proba(p, 0.02, False).tolist() == [0.0, 1.0, 0.0, 0.0]
    held = overlap_position(pd.Series([1.0, 0.0, 0.0, 0.0]), 2)
    assert held.tolist() == [1.0, 0.5, 0.0, 0.0]
