"""Test ranges that tighten while a candle runs.

Rules: docs/RESEARCH_LOG.md, 2026-12-22, "Narrower ranges", part B. Needs the caches made by
learned_range.py, five_minutes.py and many_coins.py. Each step runs once, in this order:
  python scripts/closing_range.py choose    fit before 2024-07, pick on July to December 2024
  python scripts/closing_range.py decide    score on later data and on 55 other coins
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import learned_range as study  # noqa: E402
import many_coins  # noqa: E402

from wintrader import closing_range as cr  # noqa: E402
from wintrader import learned_range as lr  # noqa: E402
from wintrader import pulse  # noqa: E402

OUT = cr.TABLE.parent
KINDS = ("clock", "table", "table-vol")
POWERS = np.round(np.arange(0, 1.01, 0.1), 1)


def ratio(path: Path) -> pd.Series:
    return pd.read_parquet(path).close


def running(five: pd.Series, opening: pd.DataFrame, h: str, coin: str) -> pd.DataFrame:
    """One row per 5-minute close inside each candle: the price then, the candle's opening
    range as moves (down, up), and its close. ``opening`` has price, low, high by open time."""
    steps = pulse.STEPS[h] // cr.STEP
    five = five.reindex(range(int(five.index[0]), int(five.index[-1]) + 1, cr.STEP))
    vol = lr.base_scale(five).where(five.rolling(cr.NEEDED).count() == cr.NEEDED)
    o = opening.index.to_numpy()
    final = five.reindex(o + pulse.STEPS[h]).to_numpy()
    start = vol.reindex(o).to_numpy()
    parts = []
    for slot in range(1, steps):
        at = o + slot * cr.STEP
        parts.append(pd.DataFrame({
            "coin": coin, "origin": o, "slot": slot, "price": five.reindex(at).to_numpy(),
            "outcome": final, "down": (opening.low / opening.price - 1).to_numpy(),
            "up": (opening.high / opening.price - 1).to_numpy(),
            "open": opening.price.to_numpy(), "calmer": vol.reindex(at).to_numpy() / start}))
    return pd.concat(parts, ignore_index=True).dropna()


def openings(h: str, start: int, end: int, which: str, folder: Path | None = None
             ) -> pd.DataFrame:
    """Running candles of BTC, SOL and JUP. ``which`` is old (adaptive-1) or new (learned-1)."""
    parts = []
    for pair in lr.PAIRS:
        b = pd.read_parquet(study.CACHE / f"{pair}-{h}.parquet")
        if which == "new":
            d = study.compare(b, pair, h, lr.load(h, folder), start, end).set_index("origin")
            o = pd.DataFrame({"price": d.price, "low": d.new_low, "high": d.new_high})
        else:
            m = many_coins.ranges(b.close)
            o = pd.DataFrame({"price": b.close, "low": b.close * (1 + m.low),
                              "high": b.close * (1 + m.high)}).dropna()
            o = o[(o.index >= start) & (o.index + pulse.STEPS[h] <= end)]
        parts.append(running(ratio(study.CACHE / f"{pair}-5m.parquet"), o, h, pair[:-4]))
    return pd.concat(parts, ignore_index=True)


def shares(d: pd.DataFrame, power: float) -> list[float]:
    """The 80% quantile of the move still to come, over that of the whole candle's move."""
    width = (d.up - d.down) / 2
    left = (d.outcome / d.price - 1).abs() / (width * d.calmer**power)
    first = d[d.slot == 1]
    full = ((first.outcome / first.open - 1).abs() / ((first.up - first.down) / 2)).quantile(0.8)
    return [float(x) for x in left.groupby(d.slot).quantile(0.8) / full]


def score(d: pd.DataFrame, g: pd.Series | np.ndarray) -> pd.DataFrame:
    """Coverage and interval loss of the tightened range, and of the untouched opening one."""
    low, high = d.price * (1 + d.down * g), d.price * (1 + d.up * g)
    low0, high0 = d.open * (1 + d.down), d.open * (1 + d.up)

    def loss(a: pd.Series, b: pd.Series) -> pd.Series:
        return (b - a + 10 * ((a - d.outcome).clip(lower=0) + (d.outcome - b).clip(lower=0))
                ) / d.price

    return pd.DataFrame({
        "coin": d.coin, "slot": d.slot, "inside": d.outcome.between(low, high),
        "below": d.outcome < low, "loss": loss(low, high), "loss_open": loss(low0, high0),
        "width": (high - low) / d.price, "width_open": (high0 - low0) / d.price,
        "stage": 3 * d.slot // (d.slot.max() + 1), "level": d.up - d.down})


def factor(d: pd.DataFrame, h: str, kind: str, saved: dict[str, dict[str, object]]) -> np.ndarray:
    if kind == "clock":
        return np.sqrt(1 - d.slot.to_numpy() * cr.STEP / pulse.STEPS[h])
    s = saved[f"{h}/{kind}"]
    return np.asarray(s["share"])[d.slot - 1] * d.calmer.to_numpy() ** float(s["power"])


def by_coin(s: pd.DataFrame, column: str) -> pd.Series:
    return s.groupby("coin")[column].mean()


def choose() -> None:
    saved: dict[str, dict[str, object]] = {}
    rows = []
    for h in cr.FRAMES:
        early = openings(h, 0, study.CHOOSE[0], "old")
        assert early.origin.max() + pulse.STEPS[h] <= study.CHOOSE[0]
        saved[f"{h}/table"] = {"share": shares(early, 0.0), "power": 0.0}
        tried = {}
        for p in POWERS:
            saved[f"{h}/table-vol"] = {"share": shares(early, p), "power": float(p)}
            s = score(early, factor(early, h, "table-vol", saved))
            tried[p] = by_coin(s, "loss").mean()
        best = min(tried, key=lambda p: tried[p])
        saved[f"{h}/table-vol"] = {"share": shares(early, best), "power": float(best)}
        late = openings(h, *study.CHOOSE, "old")
        for kind in KINDS:
            s = score(late, factor(late, h, kind, saved))
            rows.append({"horizon": h, "kind": kind, "loss": by_coin(s, "loss").mean(),
                         "inside": by_coin(s, "inside").mean(),
                         "width_pct": 100 * by_coin(s, "width").mean(),
                         "opening_width_pct": 100 * by_coin(s, "width_open").mean(),
                         "power": saved.get(f"{h}/{kind}", {}).get("power")})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "choose.csv", index=False, float_format="%.6f")
    mean = t.assign(rel=t.loss / t.groupby("horizon").loss.transform("min")).groupby("kind").rel
    kind = str(mean.mean().idxmin())
    print(t.round(5).to_string(), "\nchosen:", kind)
    table = {h: saved[f"{h}/{kind}"] if kind != "clock" else {
        "share": [float(np.sqrt(1 - i * cr.STEP / pulse.STEPS[h]))
                  for i in range(1, pulse.STEPS[h] // cr.STEP)], "power": 0.0} for h in cr.FRAMES}
    cr.TABLE.write_text(json.dumps({"kind": kind, **table}, indent=1), encoding="utf8")


def judge(s: pd.DataFrame, h: str, group: str, share_needed: float) -> list[dict[str, object]]:
    inside, below = by_coin(s, "inside"), by_coin(s, "below")
    third = s.groupby("coin")["level"].rank(pct=True).mul(3).clip(upper=2.999).astype(int)
    parts = {f"stage {i + 1} of 3": s[s.stage == i] for i in range(3)}
    parts |= {n: s[third == i] for i, n in enumerate(("calm", "normal", "stormy"))}
    parts = {n: x for n, x in parts.items() if len(x)}
    ok = (0.77 <= inside.mean() <= 0.83 and 0.08 <= below.mean() <= 0.125
          and inside.between(0.75, 0.85).mean() >= share_needed
          and all(0.75 <= by_coin(x, "inside").mean() <= 0.85 for x in parts.values())
          and by_coin(s, "loss").mean() < by_coin(s, "loss_open").mean())

    def row(name: str, x: pd.DataFrame) -> dict[str, object]:
        c = by_coin(x, "inside")
        return {"group": group, "horizon": h, "slice": name, "ranges": len(x), "coins": len(c),
                "inside": c.mean(), "lowest": c.min(), "highest": c.max(),
                "below": by_coin(x, "below").mean(),
                "width_pct": 100 * by_coin(x, "width").mean(),
                "opening_width_pct": 100 * by_coin(x, "width_open").mean(),
                "loss_vs_opening": by_coin(x, "loss").mean() / by_coin(x, "loss_open").mean() - 1,
                "passed": bool(ok)}
    return [row("all", s), *(row(n, x) for n, x in parts.items())]


def decide() -> None:
    saved = cr.load()
    out = []
    for h in cr.FRAMES:
        def g(d: pd.DataFrame, h: str = h) -> np.ndarray:
            s = saved[h]
            return np.asarray(s["share"])[d.slot - 1] * d.calmer.to_numpy() ** float(s["power"])

        own = openings(h, *study.DECIDE, "new", study.CACHE / "decide-trees")
        out += judge(score(own, g(own)), h, "own", 1.0)
        parts = []
        for path in sorted(many_coins.CACHE.glob("*.parquet")):
            five = ratio(path)
            five = five.reindex(range(int(five.index[0]), int(five.index[-1]) + 1, cr.STEP))
            step = pulse.STEPS[h]
            group = (five.index - 1) // step * step + step
            q = five.groupby(group)
            close = q.last().where(q.count() == step // cr.STEP)
            m = many_coins.ranges(close)
            o = pd.DataFrame({"price": close, "low": close * (1 + m.low),
                              "high": close * (1 + m.high)}).dropna()
            o = o[(o.index >= many_coins.START) & (o.index + step <= many_coins.END)]
            if len(o) >= 100:
                d = running(five, o, h, path.stem)
                parts.append(score(d, g(d)))
        out += judge(pd.concat(parts, ignore_index=True), h, "others", 0.95)
        print(pd.DataFrame(out[-14:]).round(4).to_string(), flush=True)
    pd.DataFrame(out).to_csv(OUT / "decide.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"choose": choose, "decide": decide}[sys.argv[1]]()
