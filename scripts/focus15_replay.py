"""Rebuild the focused 15m desktop replay from the pre-lock caches."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from breakout_replay import CUT, PAIRS, YEARS, read
from breakout_replay import OUT as PRIOR
from studio_history import bounds

from wintrader import breakout
from wintrader import focus15 as fx
from wintrader import significant

CACHE = Path("reports/focus15")
OUT = Path("results/focus15")
STEP = pd.Timedelta(minutes=15)


def inputs():
    bars = {pair: read(pair, "15m") for pair in PAIRS}
    market = pd.DataFrame({p: b.close for p, b in bars.items()})
    frames = []
    for i, (pair, b) in enumerate(bars.items()):
        band = bounds(b)
        x = fx.features(b, market, read(pair, "1m"), pair, i, band).copy()
        x["event"] = significant.event(b.close)
        x["future_return"] = b.close.shift(-1) / b.close - 1
        x["up_edge"] = band.high / b.close - 1
        x["down_edge"] = band.low / b.close - 1
        x["upper"] = (b.close.shift(-1) > band.high).astype(float)
        x["breach"] = (~b.close.shift(-1).between(band.low, band.high)).astype(float)
        frames.append(x)
    return frames


def cutoffs(cal):
    result = {}
    for tier, flag in [("standard", "standard"), ("wide", "expanded")]:
        n = int(cal.loc[cal[flag], "event"].sum())
        result[tier] = {
            col: fx.cutoff(cal[col].to_numpy(), cal.event.to_numpy(), n)
            for col in ["surge", "blend", "boost", "focus"]
        }
    subset = cal.loc[cal.b_standard, "multi"]
    if subset.empty:
        raise ValueError("Empty calibration sample")
    result["confidence"] = float((subset - 0.5).abs().median())
    return result


def replay():
    frames = inputs()
    for year in YEARS:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        cutoff = start - pd.DateOffset(months=2)
        end = min(CUT, start + pd.DateOffset(years=1))
        train = pd.concat(
            [
                x.loc[x.index + STEP < cutoff].dropna(
                    subset=list(
                        set(fx.RISK + fx.SIGNED + ["event", "up_edge", "down_edge", "future_return"])
                    )
                )
                for x in frames
            ]
        )
        if train.index.max() + STEP >= cutoff:
            raise ValueError("Training crosses calibration")
        params = dict(
            objective="binary",
            learning_rate=0.045,
            num_leaves=16,
            min_data_in_leaf=130,
            lambda_l2=12,
            num_threads=3,
            seed=7,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        tree = lgb.train(params, lgb.Dataset(train[fx.RISK], label=train.event), num_boost_round=115)
        side = {name: fx.direction_fit(train, name == "multi") for name in ("symmetric", "multi")}
        old = pd.read_parquet(PRIOR / f"15m-{year}.parquet")
        if (
            (old.index < cutoff).any()
            or (old.index + STEP >= end).any()
            or (old.evaluation != (old.index >= start)).any()
            or (old.index[~old.evaluation] + STEP >= start).any()
        ):
            raise ValueError("Invalid prior split")
        parts = []
        local_levels = {}
        for i, frame in enumerate(frames):
            d = old.loc[old.coin == i].copy()
            if not d.index.is_unique or not d.index.is_monotonic_increasing:
                raise ValueError("Need unique ordered observations")
            x = frame.loc[d.index]
            for col in ["event", "breach", "upper"]:
                np.testing.assert_array_equal(d[col], x[col])
            d["tree"] = tree.predict(x[fx.RISK], validate_features=True, num_threads=3)
            d["focus"] = (d.tree + d.boost) * 0.5
            for name, model in side.items():
                d[name] = fx.direction(x, model)
            level = float(d.loc[~d.evaluation, "focus"].quantile(0.9))
            local_levels[PAIRS[i]] = level
            local = breakout.policy(d.focus, d.focus, level, "15m")
            d["per_coin"] = local.standard
            d["per_coin_wide"] = local.expanded
            parts.append(d)
        d = pd.concat(parts)
        if (
            len(d) != len(old)
            or not np.isfinite(d[["tree", "focus", "symmetric", "multi"]]).all().all()
        ):
            raise ValueError("Incomplete scores")
        levels = cutoffs(d.loc[~d.evaluation])
        levels["per_coin"] = local_levels
        test = d.loc[d.evaluation].copy()
        for tier in ("standard", "wide"):
            for col, level in levels[tier].items():
                test[f"{col}_{tier}"] = test[col] >= level
        test["confident"] = test.b_standard & ((test.multi - 0.5).abs() >= levels["confidence"])
        test["year"] = str(year)
        test.to_parquet(CACHE / f"{year}.parquet")
        if year == 2026:
            tree.save_model(str(OUT / "tree.txt"))
        meta = dict(
            cutoff=cutoff.isoformat(), levels=levels, models=side, train=len(train), test=len(test)
        )
        (OUT / f"{year}.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        print(year, len(train), len(test), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    replay()
