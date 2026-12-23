"""Do simple daily trend rules beat holding, after fees? Spot, long or cash.

Rules: docs/RESEARCH_LOG.md (2026-12-17). Writes results/daily_trend.csv.
Run from the checkout root: python scripts/daily_trend.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from wintrader.backtest import BacktestResult, run_backtest
from wintrader.config import load_config
from wintrader.metrics import deflated_sharpe
from wintrader.trend import positions

STOP = pd.Timestamp("2026-02-14", tz="UTC")
RECENT = pd.Timestamp("2022-01-01", tz="UTC")
CORE = ("BTC", "ETH", "SOL")
RULES = ("sma50", "sma200", "cross", "mom28", "breakout", "vote")
YEAR, TRIALS = 365, 1495


def fetch(coin: str) -> pd.Series:
    """Daily closes indexed by close time. The request itself ends before the lock."""
    rows: list[tuple[int, float]] = []
    start, stop = 0, int(STOP.timestamp() * 1000)
    while start < stop:
        r = requests.get("https://api.binance.com/api/v3/klines", timeout=20, params={
            "symbol": f"{coin}USDT", "interval": "1d", "startTime": start,
            "endTime": stop - 1, "limit": 1000})
        r.raise_for_status()
        got = [(int(k[0]) + 86_400_000, float(k[4])) for k in r.json()]
        if not got:
            break
        rows += got
        start = got[-1][0]
    s = pd.Series(dict(rows))
    s.index = pd.to_datetime(s.index, unit="ms", utc=True)
    assert s.index.max() <= STOP and s.index.to_series().diff().dropna().eq("1D").all()
    return s


def total(net: pd.Series) -> float:
    return float((1 + net).prod() - 1)


def sharpe(net: pd.Series) -> float:
    return float(net.mean() / net.std() * np.sqrt(YEAR))


def drawdown(net: pd.Series) -> float:
    equity = (1 + net).cumprod()
    return float((equity / equity.cummax().clip(lower=1)).min() - 1)


def low95(net: pd.Series, block: int = 60) -> float:
    x = net.to_numpy()
    rng = np.random.default_rng(23)
    first = rng.integers(0, len(x) - block + 1, size=(4000, len(x) // block))
    return float(np.quantile(x[first[:, :, None] + np.arange(block)].mean(axis=(1, 2)), 0.025))


def portfolio(runs: dict[str, BacktestResult]) -> pd.Series:
    return pd.DataFrame({c: runs[c].net for c in CORE}).mean(axis=1)


def self_test() -> None:
    gen = np.random.default_rng(2)
    i = pd.date_range("2020-01-01", periods=700, tz="UTC")
    a = pd.Series(100 * np.exp(np.cumsum(gen.normal(0, 0.03, 700))), index=i)
    b = a.copy()
    b.iloc[500:] *= gen.uniform(0.5, 2, 200)
    pd.testing.assert_frame_equal(positions(a).loc[:i[499]], positions(b).loc[:i[499]])
    assert not positions(a).equals(positions(b))
    print("leak check passed: later prices never change an earlier decision", flush=True)


def main() -> None:
    self_test()
    costs = load_config("configs/default.yaml").costs
    double = costs.model_copy(update={"taker_fee_bps": 2 * costs.taker_fee_bps,
                                      "slippage_bps": 2 * costs.slippage_bps})
    closes = {c: fetch(c) for c in (*CORE, "JUP")}
    pos = {c: positions(s) for c, s in closes.items()}
    runs = {r: {c: run_backtest(pos[c][r], closes[c], costs, YEAR, charge_funding=False)
                for c in closes} for r in RULES}
    hold = {c: run_backtest(pos[c]["vote"] * 0 + 1, closes[c], costs, YEAR, charge_funding=False)
            for c in closes}
    rows = []
    for rule, by in (*runs.items(), ("hold", hold)):
        for c, run in by.items():
            t = run.trades
            days = int((run.held > 0).sum())
            rows.append({"rule": rule, "coin": c, "from": run.net.index[0].date(),
                         "total_pct": 100 * total(run.net),
                         "since_2022_pct": 100 * total(run.net[run.net.index >= RECENT]),
                         "sharpe": sharpe(run.net), "max_drawdown_pct": 100 * drawdown(run.net),
                         "trades": len(t), "win_pct": 100 * float((t > 0).mean()),
                         "avg_win_pct": 100 * float(t[t > 0].mean()),
                         "avg_loss_pct": 100 * float(t[t <= 0].mean()),
                         "avg_days": days / max(1, len(t)), "days_in_pct": 100 * days / len(run.net)})
        p = portfolio(by)
        rows.append({"rule": rule, "coin": "BTC+ETH+SOL", "from": p.index[0].date(),
                     "total_pct": 100 * total(p), "since_2022_pct": 100 * total(p[p.index >= RECENT]),
                     "sharpe": sharpe(p), "max_drawdown_pct": 100 * drawdown(p)})
    out = pd.DataFrame(rows)
    out.to_csv("results/daily_trend.csv", index=False, float_format="%.3f")
    print(out.round(2).to_string(index=False))

    vote, held = portfolio(runs["vote"]), portfolio(hold)
    half = len(vote) // 2
    stress = portfolio({c: run_backtest(pos[c]["vote"], closes[c], double, YEAR, lag=1,
                                        charge_funding=False) for c in CORE})
    checks = {
        "positive on every coin": all(total(runs["vote"][c].net) > 0 for c in CORE),
        "sharpe above holding": sharpe(vote) > sharpe(held),
        "drawdown 25% smaller": drawdown(vote) > 0.75 * drawdown(held),
        "positive first half": total(vote.iloc[:half]) > 0,
        "positive second half": total(vote.iloc[half:]) > 0,
        "positive since 2022": total(vote[vote.index >= RECENT]) > 0,
        "95% interval above zero": low95(vote) > 0,
        "survives delay and double costs": total(stress[stress.index >= RECENT]) > 0,
    }
    for k, v in checks.items():
        print(f"{'ok  ' if v else 'FAIL'} {k}")
    print("by year, vote | hold:")
    for y, x in vote.groupby(vote.index.year):
        print(f"  {y}: {100 * total(x):7.1f}% | {100 * total(held[held.index.year == y]):7.1f}%")
    daily = [float(r.net.mean() / r.net.std()) for by in runs.values() for r in by.values()]
    for n in (24, TRIALS):
        print(f"deflated Sharpe, {n} trials:", round(deflated_sharpe(
            float(vote.mean() / vote.std()), len(vote), float(vote.skew()),
            float(vote.kurtosis() + 3), n, float(np.var(daily))), 3))
    print("stress since 2022:", f"{100 * total(stress[stress.index >= RECENT]):.1f}%")
    print("PASSED" if all(checks.values()) else "NOT PASSED")


if __name__ == "__main__":
    main()
