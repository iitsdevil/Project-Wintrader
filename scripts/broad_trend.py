"""Does the frozen daily `vote` rule hold up on coins picked without hindsight?

Rules: docs/RESEARCH_LOG.md (2026-12-17). Needs data/broad/daily.parquet.
Run from the checkout root: python scripts/broad_trend.py [--audit]
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from wintrader.trend import WARMUP, positions

KNOWN = ("BTC", "ETH", "SOL", "JUP")
END = pd.Timestamp("2026-02-01", tz="UTC")  # close time of the last candle used
COST = 0.0020  # per side
BLOCK = 60


def sleeve(close: pd.Series, want: pd.Series, cost: float = COST, crash: float = 0.0,
           dead: bool = False) -> pd.Series:
    """Daily value of 1.00 put on one coin. ``close`` starts at the first decision.

    Everything is sold at the last close. ``crash`` is lost first if the coin died there
    while still held.
    """
    cash, units, out = 1.0, 0.0, []
    last = len(close) - 1
    for i, (p, w) in enumerate(zip(close.to_numpy(), want.to_numpy(), strict=True)):
        if i == last:
            if units:
                cash, units = units * p * (1 - (crash if dead else 0.0)) * (1 - cost), 0.0
        elif w and not units:
            cash, units = 0.0, cash * (1 - cost) / p
        elif not w and units:
            cash, units = units * p * (1 - cost), 0.0
        out.append(cash + units * p)
    return pd.Series(out, index=close.index)


def members(panel: dict[str, pd.DataFrame], start: pd.Timestamp, top: int | None) -> list[str]:
    """Coins trading at ``start`` with a full warm-up, by the dollar volume of the month
    before. Uses nothing after ``start``."""
    size = {}
    for name, df in panel.items():
        past = df[df.index <= start]
        if len(past) >= WARMUP and past.index[-1] == start:
            size[name] = float(past.volume.iloc[-31:].sum())
    return sorted(size, key=lambda n: -size[n])[:top]


def daily(equity: pd.Series) -> pd.Series:
    """Returns of one year's portfolio, counting the entry cost on its first day."""
    return equity / equity.shift(1).fillna(1.0) - 1


def run(panel: dict[str, pd.DataFrame], votes: dict[str, pd.Series], top: int | None,
        cost: float = COST, lag: int = 0, crash: float = 0.0,
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily portfolio returns and time in market, and one row per coin and year."""
    days, rows = [], []
    for year in range(2020, END.year + 1):
        start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
        stop = min(pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC"), END)
        calendar = pd.date_range(start, stop, freq="D")
        rule, hold, used = {}, {}, {}
        for name in members(panel, start, top):
            close = panel[name].close.loc[start:stop]
            dead = close.index[-1] < stop
            want = votes[name].shift(lag).reindex(close.index).fillna(0.0)
            r = sleeve(close, want, cost, crash, dead)
            h = sleeve(close, want * 0 + 1, cost, crash, dead)
            rule[name] = r.reindex(calendar).ffill()
            hold[name] = h.reindex(calendar).ffill()
            inside = want.copy()
            inside.iloc[-1] = 0
            used[name] = inside.reindex(calendar).fillna(0.0)
            rows.append({"year": year, "coin": name, "died": dead, "rule": r.iloc[-1] - 1,
                         "hold": h.iloc[-1] - 1, "time_in": inside.iloc[:-1].mean()})
        days.append(pd.DataFrame({
            "rule": daily(pd.DataFrame(rule).mean(axis=1)),
            "hold": daily(pd.DataFrame(hold).mean(axis=1)),
            "time_in": pd.DataFrame(used).mean(axis=1), "year": year}))
    return pd.concat(days), pd.DataFrame(rows)


def edge(d: pd.DataFrame) -> pd.Series:
    """Rule minus holding the same coins at the rule's average size."""
    return d.rule - d.time_in.mean() * d.hold


def interval(x: pd.Series) -> tuple[float, float]:
    v = x.to_numpy()
    rng = np.random.default_rng(31)
    first = rng.integers(0, len(v) - BLOCK + 1, size=(5000, len(v) // BLOCK))
    means = v[first[:, :, None] + np.arange(BLOCK)].mean(axis=(1, 2))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def total(r: pd.Series) -> float:
    return float((1 + r).prod() - 1)


def drop(r: pd.Series) -> float:
    e = (1 + r).cumprod()
    return float((e / e.cummax().clip(lower=1)).min() - 1)


def sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std() * np.sqrt(365))


def load() -> dict[str, pd.DataFrame]:
    df = pd.read_parquet("data/broad/daily.parquet")
    df["closed"] = df.day + pd.Timedelta("1D")  # index by close time
    assert df.closed.max() <= END
    return {n: g.set_index("closed")[["close", "volume"]] for n, g in df.groupby("name")}


def audit(panel: dict[str, pd.DataFrame]) -> None:
    """Data problems only. Prints no strategy result."""
    print("tickers that restarted:", sorted(n for n in panel if "#" in n))
    print("one-day moves beyond x3 after the warm-up:")
    for name, df in panel.items():
        move = df.close / df.close.shift()
        for t, m in move.iloc[WARMUP - 60:][lambda s: (s > 3) | (s < 1 / 3)].items():
            print(f"  {name:12s} {t.date()} x{m:.4g} -> {df.close[t]:.6g}, "
                  f"volume {df.volume[t]:,.0f}")
    for year in range(2020, 2027):
        start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
        every = members(panel, start, None)
        print(year, f"{len(every)} eligible, main list:", " ".join(every[:30]))


def main() -> None:
    panel = load()
    if "--audit" in sys.argv:
        audit(panel)
        return
    panel = {n: d for n, d in panel.items() if n.split("#")[0] not in KNOWN}
    votes = {n: positions(d.close)["vote"] for n, d in panel.items() if len(d) >= WARMUP}
    for label, top in (("MAIN: 30 most traded", 30), ("SECOND: every coin", None)):
        d, coins = run(panel, votes, top)
        low, high = interval(edge(d))
        print(f"\n{label}: {coins.coin.nunique()} coins, {len(coins)} coin-years, "
              f"in the market {100 * d.time_in.mean():.0f}%")
        for k in ("rule", "hold"):
            print(f"  {k}: total {100 * total(d[k]):8.1f}%  sharpe {sharpe(d[k]):5.2f}  "
                  f"worst drop {100 * drop(d[k]):6.1f}%")
        print(f"  edge over same-size holding: {1e4 * edge(d).mean():.2f} bp a day "
              f"(95% {1e4 * low:.2f} to {1e4 * high:.2f})")
        for year, g in d.groupby("year"):
            print(f"    {year}: rule {100 * total(g.rule):7.1f}%  hold {100 * total(g.hold):7.1f}%")
        for name, g in (("all", coins), ("died that year", coins[coins.died])):
            print(f"  {name}: {len(g)} coin-years, rule made money in "
                  f"{100 * (g.rule > 0).mean():.0f}%, beat holding in "
                  f"{100 * (g.rule > g.hold).mean():.0f}%, median rule {100 * g.rule.median():.1f}%, "
                  f"median hold {100 * g.hold.median():.1f}%")
        slow, _ = run(panel, votes, top, cost=2 * COST, lag=1)
        harsh, _ = run(panel, votes, top, crash=0.9)
        checks = {
            "edge interval above zero": low > 0,
            "positive after costs": total(d.rule) > 0,
            "holds with delay and double costs": edge(slow).mean() > 0 and total(slow.rule) > 0,
            "holds if dead coins lose 90% more": edge(harsh).mean() > 0 and total(harsh.rule) > 0,
        }
        print(f"  stress totals: delay and double costs {100 * total(slow.rule):.1f}%, "
              f"90% haircut {100 * total(harsh.rule):.1f}%")
        for k, v in checks.items():
            print(f"  {'ok  ' if v else 'FAIL'} {k}")
        print("  " + ("PASSED" if all(checks.values()) else "NOT PASSED"))
        coins.to_csv(f"results/broad_trend_{'main' if top else 'all'}.csv", index=False,
                     float_format="%.4f")


if __name__ == "__main__":
    main()