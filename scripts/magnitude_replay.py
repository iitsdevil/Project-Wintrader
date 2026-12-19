"""Rebuild pre-lock predictions from local minute archives. No production writes."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from flow_replay import CUT, aggregate, minutes
from studio_history import bounds
from surge_replay import FEATURES, PARAMS, make_frame, split

from wintrader import moves, pulse, range_trial, significant, surge

CACHE = Path("reports/magnitude")
PAIRS = surge.PAIRS
YEARS = (2025, 2026)


def prepare():
    # Reject unexpected archives before the original loader's glob can open them.
    for pair in PAIRS:
        start = "2024-01" if pair == "JUPUSDT" else "2021-01"
        names = [d.strftime("%Y-%m") for d in pd.date_range(start, "2026-01-01", freq="MS")]
        names.extend(f"2026-02-{i:02d}" for i in range(1, 14))
        root = Path("data/minutes")
        paths = {root / f"{pair}-1m-{key}.zip" for key in names}
        if (
            paths != set(root.glob(f"{pair}-1m-*.zip"))
            or any(p.is_symlink() for p in paths)
            or CUT != pd.Timestamp("2026-02-14", tz="UTC")
        ):
            raise ValueError("Unexpected archive inventory or cutoff")
        raw = minutes(pair)
        raw.index.name = "origin"
        valid = raw.dropna()
        if (
            not raw.index.is_unique
            or not np.isfinite(valid.values).all()
            or (valid.low <= 0).any()
            or not valid.close.between(valid.low, valid.high).all()
            or (valid.quote < 0).any()
            or not valid.buy.between(0, valid.volume + 1e-7).all()
        ):
            raise ValueError(pair)
        for h, step in pulse.STEPS.items():
            aggregate(raw, step).to_parquet(CACHE / f"{pair}-{h}.parquet")
        print("Prepared", pair, flush=True)


def original(h):
    fit = []
    for pair in PAIRS:
        bars = pd.read_parquet(CACHE / f"{pair}-{h}.parquet")
        frame = make_frame(bars, pair, pulse.STEPS[h])
        fit.append(split(frame, 2025)[0])
        del bars, frame
    train = pd.concat(fit)
    return lgb.train(PARAMS, lgb.Dataset(train[FEATURES], label=train.label), num_boost_round=48)


def pool(h):
    bars = {pair: pd.read_parquet(CACHE / f"{pair}-{h}.parquet").loc["2024":] for pair in PAIRS}
    market = pd.DataFrame({p: b.close for p, b in bars.items()})
    parts = []
    for i, (pair, b) in enumerate(bars.items()):
        f = significant.features(b, market, pair, i)
        f["event"] = significant.event(b.close)
        f["size"] = b.close.pct_change(fill_method=None).shift(-1).abs()
        f["regime"] = significant.conditional(f.event, f.state)
        f["studio"] = f.event.shift().rolling(721).mean()
        m = moves.predict(b, market.BTCUSDT if i else None)
        f["moves"] = m.up + m.down
        f.loc[b.close.rolling(722).count() != 722, "moves"] = np.nan
        if h in range_trial.FRAMES:
            band = bounds(b)
            future = b.close.shift(-1)
            f["breach"] = (
                (~future.between(band.low, band.high))
                .astype(float)
                .where(band.low.notna() & future.notna())
            )
            f["rolling"] = f.breach.shift().rolling(360, min_periods=60).mean()
            f["nominal"] = 0.2
        f["target"] = b.index + pd.Timedelta(seconds=pulse.STEPS[h])
        parts.append(f)
    return bars, pd.concat(parts)


def fit_binary(train, cols, label, year):
    if len(train) > 420000:
        train = train.sample(420000, random_state=year)
    params = {k: v for k, v in PARAMS.items() if k != "num_class"}
    params["objective"] = "binary"
    return lgb.train(params, lgb.Dataset(train[cols], label=train[label]), num_boost_round=48)


def binary(train, score, cols, label, year):
    return fit_binary(train, cols, label, year).predict(score[cols], num_threads=3)


def replay(h):
    model = original(h)
    bars, all_rows = pool(h)
    for year in YEARS:
        boundary = pd.Timestamp(f"{year}-01-01", tz="UTC")
        cutoff = boundary - pd.DateOffset(months=2)
        end = min(CUT, boundary + pd.DateOffset(years=1))
        train = all_rows.loc[all_rows.target < cutoff].dropna(
            subset=significant.MODELS["combined"] + ["event"]
        )
        valid = (all_rows.index >= cutoff) & (all_rows.target < boundary)
        test = (all_rows.index >= boundary) & (all_rows.target < end)
        x = all_rows.loc[valid | test].dropna().copy()
        if train.target.max() >= cutoff or x.target.max() >= end or x.index.min() < cutoff:
            raise ValueError("Fold crosses cutoff")
        if year == 2026:
            model = lgb.Booster(model_file=f"results/surge-1/{h}-2026.txt")
        for i, pair in enumerate(PAIRS):
            mask = x.coin == i
            inputs = surge.features(bars[pair], pair).loc[x.index[mask], FEATURES]
            p = model.predict(inputs, validate_features=True, num_threads=3)
            x.loc[mask, "surge"] = p[:, 0] + p[:, 2]
        for name, cols in significant.MODELS.items():
            x[name] = binary(train, x, cols, "event", year)
        export = [
            "coin",
            "state",
            "event",
            "size",
            "moves",
            "studio",
            "surge",
            "regime",
            *significant.MODELS,
        ]
        if h in range_trial.FRAMES:
            x["breakout"] = binary(
                train.dropna(subset=["breach"]), x, significant.MODELS["combined"], "breach", year
            )
            export += ["breach", "nominal", "rolling", "breakout"]
        x["evaluation"] = x.index >= boundary
        x[export + ["evaluation"]].to_parquet(CACHE / f"predictions-{h}-{year}.parquet")
        print("Scored", h, year, int(x.evaluation.sum()), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    prepare()
    for horizon in reversed(pulse.STEPS):
        replay(horizon)
