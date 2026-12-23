"""Test the learned range against adaptive-1 on past candles.

Rules: docs/RESEARCH_LOG.md, 2026-12-22. Steps, each run once and in this order:
  python scripts/learned_range.py choose    July to December 2024: pick the model
  python scripts/learned_range.py decide    2025-01 to 2026-02-13: pass or fail
  python scripts/learned_range.py ship      train the final model, check it after the lock
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from loss_check import INSIDE, WORSE, by_close, starts  # noqa: E402
from multiframe_direction_cost import read  # noqa: E402
from range_history import seconds  # noqa: E402

from wintrader import learned_range as lr  # noqa: E402
from wintrader import pulse, range_trial  # noqa: E402

FRAMES = range_trial.FRAMES
CACHE, OUT = Path("reports/learned_range"), Path("results/learned_range")
WEEK = 7 * 86400


def at(day: str) -> int:
    return seconds(pd.Timestamp(day, tz="UTC"))


CHOOSE = (at("2024-07-01"), at("2025-01-01"))
DECIDE = (at("2025-01-01"), at("2026-02-14"))
PARTS = {"2025-H1": (DECIDE[0], at("2025-07-01")), "2025-H2": (at("2025-07-01"), at("2026-01-01")),
         "2026": (at("2026-01-01"), DECIDE[1])}
AFTER = {"5m": (at("2026-11-18"), at("2026-12-22")), "15m": (at("2026-11-23"), at("2026-12-22")),
         "1h": (at("2026-12-16"), at("2026-12-22"))}
LOCK_END = at("2026-11-15")


def bars_of(minutes: pd.DataFrame, step: int) -> pd.DataFrame:
    """Complete candles on a regular grid, indexed by close time in seconds."""
    g = minutes.resample(f"{step}s")
    b = g.agg(high=("hi", "max"), low=("lo", "min"), close=("c", "last"), quote=("q", "sum"))
    b = b.where(g.c.count() == step // 60)
    b.index = (b.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1) + step
    return b


def prepare(pair: str) -> None:
    raw = read(pair)
    CACHE.mkdir(parents=True, exist_ok=True)
    by_close(raw).to_parquet(CACHE / f"{pair}-minutes.parquet")
    for h in FRAMES:
        b = bars_of(raw, pulse.STEPS[h])
        assert b.index.max() <= DECIDE[1]
        b.to_parquet(CACHE / f"{pair}-{h}.parquet")


def stored(h: str) -> dict[str, pd.DataFrame]:
    return {p: pd.read_parquet(CACHE / f"{p}-{h}.parquet") for p in lr.PAIRS}


def training(data: dict[str, pd.DataFrame], h: str, end: int) -> tuple[pd.DataFrame, pd.Series]:
    """Rows whose next candle, the target, had closed before ``end``."""
    xs, ys = [], []
    for pair, b in data.items():
        b = b[b.index < end]  # nothing later can reach a feature or a target
        d = lr.features(b, pair, h).assign(y=lr.ratio_target(b.close)).dropna()
        xs.append(d.drop(columns="y"))
        ys.append(d.y)
    return pd.concat(xs), pd.concat(ys)


def fit(kind: str, x: pd.DataFrame, y: pd.Series, h: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "trees":
        import lightgbm as lgb

        lgb.train(dict(objective="gamma", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200,
                       lambda_l2=5.0, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                       seed=17, deterministic=True, force_row_wise=True, num_threads=3,
                       verbosity=-1), lgb.Dataset(x, y), 400).save_model(folder / f"{h}.txt")
        return
    from sklearn.linear_model import GammaRegressor

    z = lr.design(x, h)
    mean, std = z.mean(axis=0), z.std(axis=0)
    std[std < 1e-9] = 1.0
    m = GammaRegressor(alpha=1e-3, max_iter=1000).fit((z - mean) / std, y)
    (folder / f"{h}.json").write_text(json.dumps(dict(
        weights=m.coef_.tolist(), intercept=float(m.intercept_), mean=mean.tolist(),
        std=std.tolist())), encoding="utf8")


def compare(b: pd.DataFrame, pair: str, h: str, factor: lr.Factor, start: int, end: int
            ) -> pd.DataFrame:
    """Both ranges at the same closes, with what happened next. "old" is adaptive-1."""
    r = b.close.pct_change(fill_method=None)
    scale = lr.base_scale(b.close)
    past = (r / scale.shift()).rolling(lr.SAMPLE)
    new = lr.bounds(b, pair, h, factor)
    d = pd.DataFrame({
        "pair": pair, "origin": b.index, "price": b.close, "outcome": b.close.shift(-1),
        "old_low": b.close * (1 + (past.quantile(0.1) * scale).clip(lower=-0.999999)),
        "old_high": b.close * (1 + past.quantile(0.9) * scale),
        "new_low": new.low, "new_high": new.high}).dropna()
    return d[(d.origin >= start) & (d.origin + pulse.STEPS[h] <= end)]


def gain(d: pd.DataFrame) -> float:
    """How much lower the average interval loss is, each coin counting equally."""
    new, old = (range_trial.loss(d, s).groupby(d.pair).mean().mean() for s in ("new", "old"))
    return float(1 - new / old)


def lower_bound(d: pd.DataFrame, start: int, end: int, q: float = 0.01) -> float:
    """One-sided bound (99% by default) from whole weeks, drawn for all coins together."""
    weeks = -(-(end - start) // WEEK)
    total = np.zeros((weeks, 3, 3))
    week = ((d.origin - start) // WEEK).to_numpy()
    coin = d.pair.map(lr.PAIRS.index).to_numpy()
    for k, v in enumerate((range_trial.loss(d, "old"), range_trial.loss(d, "new"),
                           pd.Series(1.0, d.index))):
        np.add.at(total[:, :, k], (week, coin), v.to_numpy())
    draw = np.random.default_rng(17).integers(0, weeks, size=(10000, weeks))
    s = total[draw].sum(axis=1)
    mean = (s[..., :2] / s[..., 2:]).mean(axis=1)
    return float(np.quantile(1 - mean[:, 1] / mean[:, 0], q))


def describe(d: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {"candles": len(d), "gain": gain(d)}
    for s in ("old", "new"):
        out[f"inside_{s}"] = d.outcome.between(d[f"{s}_low"], d[f"{s}_high"]).mean()
        out[f"below_{s}"] = (d.outcome < d[f"{s}_low"]).mean()
        out[f"width_{s}_pct"] = 100 * ((d[f"{s}_high"] - d[f"{s}_low"]) / d.price).mean()
    return out


def choose_one(job: tuple[str, str]) -> dict[str, object]:
    kind, h = job
    data, folder = stored(h), CACHE / f"choose-{kind}"
    fit(kind, *training(data, h, CHOOSE[0]), h, folder)
    f = lr.load(h, folder)
    d = pd.concat([compare(b, p, h, f, *CHOOSE) for p, b in data.items()])
    return {"model": kind, "horizon": h, **describe(d)}


def decide_one(job: tuple[str, str]) -> list[dict[str, object]]:
    kind, h = job
    data, folder = stored(h), CACHE / f"decide-{kind}"
    fit(kind, *training(data, h, DECIDE[0]), h, folder)
    f = lr.load(h, folder)
    d = pd.concat([compare(b, p, h, f, *DECIDE) for p, b in data.items()])
    rows = [{"horizon": h, "slice": "all", **describe(d), "gain_low": lower_bound(d, *DECIDE)}]
    ok = rows[0]["gain"] >= 0.02 and rows[0]["gain_low"] > 0
    for name, (a, z) in PARTS.items():
        rows.append({"horizon": h, "slice": name,
                     **describe(d[(d.origin >= a) & (d.origin < z)])})
        ok &= rows[-1]["gain"] > 0
    for p, x in d.groupby("pair"):
        minute = pd.read_parquet(CACHE / f"{p}-minutes.parquet")
        s = starts(minute, x, pulse.STEPS[h])
        s = s[(s.index >= DECIDE[0]) & (s.index + pulse.STEPS[h] <= DECIDE[1])].dropna()
        row = {"horizon": h, "slice": p, **describe(x),
               "any_minute_inside": s.move.between(s.low, s.high).mean(),
               "any_minute_below": (s.move < s.low).mean()}
        rows.append(row)
        ok &= (row["gain"] > 0 and 0.77 <= row["inside_new"] <= 0.83
               and 0.08 <= row["below_new"] <= 0.125
               and INSIDE[0] <= row["any_minute_inside"] <= INSIDE[1]
               and WORSE[0] <= row["any_minute_below"] <= WORSE[1])
    # Context only: calm to stormy thirds of the volatility adaptive-1 saw.
    width = (d.old_high - d.old_low) / d.price
    third = width.groupby(d.pair).rank(pct=True).mul(3).clip(upper=2.999).astype(int)
    for i, name in enumerate(("calm", "normal", "stormy")):
        rows.append({"horizon": h, "slice": name, **describe(d[third == i])})
    return [{**r, "passed": bool(ok)} for r in rows]


def fetched(pair: str, h: str) -> pd.DataFrame:
    """Candles from the exchange that opened after the lock ended."""
    import requests

    step, rows, t = pulse.STEPS[h], [], LOCK_END
    while t < AFTER[h][1]:
        r = requests.get("https://api.binance.com/api/v3/klines", timeout=15, params={
            "symbol": pair, "interval": h, "startTime": t * 1000,
            "endTime": AFTER[h][1] * 1000 - 1, "limit": 1000})
        r.raise_for_status()
        got = r.json()
        if not got:
            break
        rows += [(k[0] // 1000 + step, float(k[2]), float(k[3]), float(k[4]), float(k[7]))
                 for k in got]
        t = rows[-1][0]
    b = pd.DataFrame(rows, columns=["t", "high", "low", "close", "quote"]).set_index("t")
    b = b[b.index <= time.time()]  # the newest candle may still be open
    return b.reindex(range(b.index[0], b.index[-1] + 1, step))


def main() -> None:
    step = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    if step == "choose":
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(prepare, lr.PAIRS))
            jobs = [(k, h) for k in ("linear", "trees") for h in FRAMES]
            out = pd.DataFrame(list(pool.map(choose_one, jobs)))
        out.to_csv(OUT / "choose.csv", index=False, float_format="%.6f")
        print(out.round(4).to_string())
        print(out.groupby("model").gain.mean())
        return
    kind = str(pd.read_csv(OUT / "choose.csv").groupby("model").gain.mean().idxmax())
    if step == "decide":
        with ProcessPoolExecutor(3) as pool:
            out = pd.DataFrame(sum(pool.map(decide_one, [(kind, h) for h in FRAMES]), []))
        out.to_csv(OUT / "decide.csv", index=False, float_format="%.6f")
        print(kind)
        print(out.round(4).to_string())
        return
    rows = []
    for h in FRAMES:
        fit(kind, *training(stored(h), h, DECIDE[1]), h, OUT)
        if h in AFTER:
            f = lr.load(h, OUT)
            d = pd.concat([compare(fetched(p, h), p, h, f, *AFTER[h]) for p in lr.PAIRS])
            rows.append({"horizon": h, "model": kind, **describe(d)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "after.csv", index=False, float_format="%.6f")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
