"""Vectorised backtest with fees, slippage, funding and execution latency.

Timing: ``position[t]`` is decided with information available at the close of bar t and
is entered at that close. It earns the return of bar t+1 (close[t] -> close[t+1]).
A position can therefore never profit from the bar that produced its signal. With
``lag`` = 1 the order is filled one bar later still (signal at close t, fill at close
t+1, first earning bar t+2).

Funding: with ``funding_rate`` (the rate settled at the END of each bar, signed) a long
pays and a short receives a positive rate, as on the exchange. Bars without a stored
rate are charged the assumed constant rate on |position|.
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
    held: pd.Series  # position carried while each bar formed
    trades: pd.Series  # net return of each completed trade, in order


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


def funding_per_bar(rates: pd.Series, index: pd.DatetimeIndex, bar: pd.Timedelta) -> pd.Series:
    """Funding settled at time T belongs to the bar that ENDS at T (the position was
    carried into the settlement). Returns the signed rate per bar open time: 0 for bars
    without a settlement inside the stored span, NaN outside it (no data)."""
    if rates.empty:
        return pd.Series(np.nan, index=index)
    stamps = pd.DatetimeIndex(rates.index).floor(bar) - bar
    per_bar = rates.groupby(stamps).sum().reindex(index)
    inside = (index >= stamps.min()) & (index <= stamps.max())
    return per_bar.where(per_bar.notna() | ~inside, 0.0)


def trade_returns(net: pd.Series, held: pd.Series) -> pd.Series:
    """Net return of each trade. A trade is a run of bars on one side of the market
    (long or short); it ends when the position goes flat or changes sign. Costs paid
    while flat (the entry order) are booked to the trade they open, so the trades
    compound to the strategy's total return."""
    side = np.sign(held)
    starts = (side != 0) & (side != side.shift(1).fillna(0.0))
    trade_id = starts.cumsum() + (side == 0)
    log_net = np.log1p(net.clip(lower=-0.999999))
    per_trade = log_net.groupby(trade_id).sum()
    per_trade = per_trade[(per_trade.index >= 1) & (per_trade.index <= int(starts.sum()))]
    return np.expm1(per_trade).rename("trade_return")


def run_backtest(
    position: pd.Series,
    close: pd.Series,
    costs: CostConfig,
    bars_per_year: int,
    lag: int = 0,
    funding_rate: pd.Series | None = None,
    charge_funding: bool = True,
) -> BacktestResult:
    """``position`` in [-1, 1] over a contiguous slice of ``close``'s index.
    ``charge_funding=False`` models a spot holding (no perpetual funding)."""
    ret = close.pct_change().reindex(position.index).fillna(0.0)
    target = position.shift(lag).fillna(0.0) if lag else position.fillna(0.0)
    held = target.shift(1).fillna(0.0)  # what was held while bar t formed

    gross = held * ret
    turnover = (target - held).abs()  # trade executed at close of bar t
    trade_cost = turnover * (costs.taker_fee_bps + costs.slippage_bps) / 1e4
    bar_hours = 8760 / bars_per_year
    funding = held.abs() * costs.funding_bps_per_8h / 1e4 * bar_hours / 8
    if not charge_funding:
        funding = funding * 0.0
    elif funding_rate is not None:
        rate = funding_rate.reindex(position.index)
        funding = (held * rate).where(rate.notna(), funding)
    net = gross - trade_cost - funding

    trades = trade_returns(net, held)
    stats = _stats(net, gross, turnover, target, held, trades, bars_per_year)
    return BacktestResult(net, gross, target, stats, held, trades)


def _sharpe(r: pd.Series, bars_per_year: int) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0


def _sortino(r: pd.Series, bars_per_year: int) -> float:
    """Mean over downside deviation (root mean square of the negative returns)."""
    downside = float(np.sqrt((r.clip(upper=0.0) ** 2).mean()))
    return float(r.mean() / downside * np.sqrt(bars_per_year)) if downside > 0 else 0.0


def trade_stats(trades: pd.Series) -> dict[str, float]:
    wins, losses = trades[trades > 0], trades[trades < 0]
    return {
        "n_trades": float(len(trades)),
        "win_rate": float((trades > 0).mean()) if len(trades) else float("nan"),
        # gross profit / gross loss over trades; NaN when there is no losing trade
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else float("nan"),
    }


def _stats(
    net: pd.Series, gross: pd.Series, turnover: pd.Series, position: pd.Series,
    held: pd.Series, trades: pd.Series, bars_per_year: int,
) -> dict[str, float]:
    equity = (1 + net).cumprod()
    years = len(net) / bars_per_year
    total = float(equity.iloc[-1] - 1)
    cagr = float((1 + total) ** (1 / years) - 1) if total > -1 else -1.0
    max_dd = float((equity / equity.cummax() - 1).min())
    return {
        "total_return": total,
        "ann_return": cagr,
        "cagr": cagr,
        "sharpe": _sharpe(net, bars_per_year),
        "sharpe_gross": _sharpe(gross, bars_per_year),
        "sortino": _sortino(net, bars_per_year),
        "calmar": float(cagr / -max_dd) if max_dd < 0 else 0.0,
        "max_drawdown": max_dd,
        "turnover_per_year": float(turnover.sum() / years),
        "avg_abs_position": float(position.abs().mean()),
        "exposure": float((held != 0).mean()),  # share of bars with a position on
        **trade_stats(trades),
    }
