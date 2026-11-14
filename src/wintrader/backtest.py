"""Vectorised backtest with fees, slippage and funding.

Timing: ``position[t]`` is decided with information available at the close of bar t and
is entered at that close. It earns the return of bar t+1 (close[t] -> close[t+1]).
A position can therefore never profit from the bar that produced its signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wintrader.config import CostConfig


@dataclass(frozen=True)
class BacktestResult:
    net: pd.Series
    gross: pd.Series
    position: pd.Series
    stats: dict[str, float]


def signal_from_proba(p_up: pd.Series, band: float, allow_short: bool) -> pd.Series:
    signal = pd.Series(0.0, index=p_up.index)
    signal[p_up > 0.5 + band] = 1.0
    if allow_short:
        signal[p_up < 0.5 - band] = -1.0
    return signal


def overlap_position(signal: pd.Series, horizon: int) -> pd.Series:
    """Hold each signal for ``horizon`` bars with 1/horizon of capital (overlapping
    sub-portfolios). Equals the trailing mean of the last ``horizon`` signals."""
    return signal.rolling(horizon, min_periods=1).mean()


def run_backtest(
    position: pd.Series,
    close: pd.Series,
    costs: CostConfig,
    bars_per_year: int,
    lag: int = 0,
) -> BacktestResult:
    """``position`` in [-1, 1] over a contiguous slice of ``close``'s index."""
    ret = close.pct_change().reindex(position.index).fillna(0.0)
    target = position.shift(lag).fillna(0.0) if lag else position.fillna(0.0)
    held = target.shift(1).fillna(0.0)  # what was held while bar t formed

    gross = held * ret
    turnover = (target - held).abs()  # trade executed at close of bar t
    trade_cost = turnover * (costs.taker_fee_bps + costs.slippage_bps) / 1e4
    bar_hours = 8760 / bars_per_year
    funding = held.abs() * costs.funding_bps_per_8h / 1e4 * bar_hours / 8
    net = gross - trade_cost - funding

    return BacktestResult(net, gross, target, _stats(net, gross, turnover, target, bars_per_year))


def _sharpe(r: pd.Series, bars_per_year: int) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0


def _stats(
    net: pd.Series, gross: pd.Series, turnover: pd.Series, position: pd.Series, bars_per_year: int
) -> dict[str, float]:
    equity = (1 + net).cumprod()
    years = len(net) / bars_per_year
    total = float(equity.iloc[-1] - 1)
    return {
        "total_return": total,
        "ann_return": float((1 + total) ** (1 / years) - 1) if total > -1 else -1.0,
        "sharpe": _sharpe(net, bars_per_year),
        "sharpe_gross": _sharpe(gross, bars_per_year),
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "turnover_per_year": float(turnover.sum() / years),
        "avg_abs_position": float(position.abs().mean()),
    }
