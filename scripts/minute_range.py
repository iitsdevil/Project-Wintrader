"""Test the range with minute-by-minute volatility against learned-1.

Rules: docs/RESEARCH_LOG.md, 2026-12-22, "Narrower ranges", part A. Needs the cache made by
learned_range.py and five_minutes.py. Steps, each run once and in this order:
  python scripts/minute_range.py choose    July to December 2024: pick the candidate
  python scripts/minute_range.py decide    2025-01 to 2026-02-13: pass or fail
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import learned_range as study  # noqa: E402
import minute_range_model as mr  # noqa: E402

from wintrader import learned_range as lr  # noqa: E402

OUT, MODELS = mr.FOLDER, Path("reports/minute_range")
PARAMS = {"learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200, "lambda_l2": 5.0,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 17,
          "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbosity": -1}
KINDS = {"gamma": {"objective": "gamma"}, "q80": {"objective": "quantile", "alpha": 0.8}}


def rows(h: str) -> pd.DataFrame:
    """Features, target and close for every candle of every coin, cached on disk."""
    path = MODELS / f"features-{h}.parquet"
    if not path.exists():
        btc = pd.read_parquet(study.CACHE / "BTCUSDT-minutes.parquet").c
        parts = []
        for pair in lr.PAIRS:
            b = pd.read_parquet(study.CACHE / f"{pair}-{h}.parquet")
            minute = pd.read_parquet(study.CACHE / f"{pair}-minutes.parquet").c
            f = mr.features(b, minute, btc, pair, h).astype("float32")
            parts.append(f.assign(y=lr.ratio_target(b.close), close=b.close, pair=pair))
        pd.concat(parts).to_parquet(path)
        del parts, btc
        gc.collect()
    return pd.read_parquet(path)


def inputs(d: pd.DataFrame, kind: str) -> pd.DataFrame:
    drop = ["y", "close", "pair"]
    if kind == "old":  # what learned-1 sees
        drop += [c for c in d.columns if c.startswith(("minute", "btc"))]
    return d.drop(columns=drop)


def fit(d: pd.DataFrame, kind: str, h: str, end: int, folder: Path) -> mr.Factor:
    """Train on candles whose target had closed before ``end``."""
    step = study.pulse.STEPS[h]
    d = d[d.index + step < end].dropna()
    params = {**PARAMS, **KINDS["gamma" if kind == "old" else kind]}
    folder.mkdir(parents=True, exist_ok=True)
    lgb.train(params, lgb.Dataset(inputs(d, kind), d.y), 400).save_model(folder / f"{h}.txt")
    return mr.load(h, folder)


def compare(d: pd.DataFrame, h: str, old: mr.Factor, new: mr.Factor, kind: str, start: int,
            end: int) -> pd.DataFrame:
    """Both ranges at the same closes with the next close. "old" is learned-1."""
    parts = []
    for pair, x in d.groupby("pair"):
        x = x[x.index <= end]
        a = mr.bounds(x.close, inputs(x, "old"), old)
        b = mr.bounds(x.close, inputs(x, kind), new)
        parts.append(pd.DataFrame({
            "pair": pair, "origin": x.index, "price": x.close, "outcome": x.close.shift(-1),
            "old_low": a.low, "old_high": a.high, "new_low": b.low, "new_high": b.high,
            "level": lr.base_scale(x.close)}).dropna())
    out = pd.concat(parts)
    return out[(out.origin >= start) & (out.origin + study.pulse.STEPS[h] <= end)]


def describe(d: pd.DataFrame) -> dict[str, float]:
    out = study.describe(d)
    for s in ("old", "new"):
        out[f"median_{s}_pct"] = 100 * ((d[f"{s}_high"] - d[f"{s}_low"]) / d.price).median()
    return out


def choose() -> None:
    out = []
    for h in lr.FRAMES:
        d = rows(h)
        old = fit(d, "old", h, study.CHOOSE[0], MODELS / "choose-old")
        for kind in KINDS:
            new = fit(d, kind, h, study.CHOOSE[0], MODELS / f"choose-{kind}")
            out.append({"model": kind, "horizon": h,
                        **describe(compare(d, h, old, new, kind, *study.CHOOSE))})
            print(out[-1], flush=True)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "choose.csv", index=False, float_format="%.6f")
    print(t.groupby("model").gain.mean())


def decide() -> None:
    kind = str(pd.read_csv(OUT / "choose.csv").groupby("model").gain.mean().idxmax())
    out = []
    for h in lr.FRAMES:
        d = rows(h)
        old = lr.load(h, study.CACHE / "decide-trees")  # the frozen model already scored
        new = fit(d, kind, h, study.DECIDE[0], MODELS / "decide")
        c = compare(d, h, old, new, kind, *study.DECIDE)
        whole = {**describe(c), "gain_low": study.lower_bound(c, *study.DECIDE)}
        slices = {n: c[(c.origin >= a) & (c.origin < z)] for n, (a, z) in study.PARTS.items()}
        coins = {p: x for p, x in c.groupby("pair")}
        third = c.groupby("pair")["level"].rank(pct=True).mul(3).clip(upper=2.999).astype(int)
        calm = {n: c[third == i] for i, n in enumerate(("calm", "normal", "stormy"))}
        got = {n: describe(x) for n, x in {**slices, **coins, **calm}.items()}
        ok = (whole["gain"] >= 0.01 and whole["gain_low"] > 0
              and all(got[n]["gain"] > 0 for n in (*slices, *coins))
              and all(0.77 <= got[n]["inside_new"] <= 0.83 for n in coins)
              and all(0.75 <= got[n]["inside_new"] <= 0.85 for n in calm)
              and whole["width_new_pct"] <= 1.01 * whole["width_old_pct"])
        out += [{"model": kind, "horizon": h, "slice": n, **v, "passed": ok}
                for n, v in {"all": whole, **got}.items()]
        print(pd.DataFrame(out[-10:]).round(4).to_string(), flush=True)
    pd.DataFrame(out).to_csv(OUT / "decide.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    np.seterr(all="ignore")
    {"choose": choose, "decide": decide}[sys.argv[1]]()
