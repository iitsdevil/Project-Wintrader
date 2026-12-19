"""Offline only. Rebuild the original folds and replay two alternative rankings."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from breakout_replay import read
from focus15_checkpoint import FIELDS, combine
from focus15_replay import CACHE, CUT, PAIRS, PRIOR, STEP, YEARS, inputs

from wintrader import breakout, focus15
from wintrader.focus_review import (
    checkpoint,
    constrained,
    cross_features,
    false_limit,
    minute_features,
)

WORK = Path("reports/focus15-review")
NEW = ("ranges", "proxy")
TIERS = ["standard", "wide"]


def fit(train, names, y):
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
    return lgb.train(params, lgb.Dataset(train[names], label=y), num_boost_round=115)


def decisions(d, score, threshold):
    p = breakout.policy(d[score], d[score], threshold, "15m")
    return p.loc[d.evaluation, ["standard", "expanded"]].to_numpy()


def evaluate(d, prior):
    cal = d.loc[~d.evaluation]
    test = d.loc[d.evaluation].copy()
    pd.testing.assert_index_equal(test.index, prior.index)
    np.testing.assert_array_equal(test.event, prior.event)
    np.testing.assert_allclose(test.focus, prior.focus, rtol=1e-8)
    level = cal.focus.quantile(0.9)
    base = decisions(d, "focus", level)
    np.testing.assert_array_equal(base, prior[["per_coin", "per_coin_wide"]])
    cal_policy = breakout.policy(cal.focus, cal.focus, level, "15m")
    budgets = cal_policy.loc[cal.event.eq(0), ["standard", "expanded"]].sum()
    y = test.event.to_numpy()
    for tier, on in zip(TIERS, base.T, strict=True):
        test[f"focus_{tier}"] = on
    for name in ("focus", *NEW):
        limits = np.array(
            [false_limit(cal[name].to_numpy(), cal.event.to_numpy(), int(n)) for n in budgets]
        )
        test[f"{name}_threshold"] = limits[0]
        raw = decisions(d, name, limits[0])
        policies = {
            "feedback": constrained(
                test.index, y, base, raw, feedback=(test[name].to_numpy(), limits)
            )
        }
        if name in NEW:
            policies["cap"] = constrained(test.index, y, base, raw)
            for k, tier in enumerate(TIERS):
                test[f"{name}_{tier}"] = raw[:, k]
        for rule, safe in policies.items():
            if (np.cumsum((safe.astype(int) - base) * (y == 0)[:, None], axis=0) > 0).any():
                raise ValueError("Cumulative false budget exceeded")
            for k, tier in enumerate(TIERS):
                test[f"{name}_{rule}_{tier}"] = safe[:, k]
    for name in (
        "surge",
        "boost",
        "blend",
        "tree",
        "moves",
        "studio",
        "regime",
        "volatility",
        "flow",
        "peers",
        "combined",
    ):
        test[name + "_standard"] = test[name] > cal[name].quantile(0.9)
    np.testing.assert_array_equal(test.surge_standard, test.standard)
    test["blend_wide"] = test.expanded
    combine(d, test, cal_policy, base)
    return test


def replay():
    frames = inputs()
    local = {p: minute_features(read(p, "1m"), x.index) for p, x in zip(PAIRS, frames, strict=True)}
    for i, pair in enumerate(PAIRS):
        extra = cross_features(local, pair)
        frames[i] = frames[i].join(extra, validate="one_to_one")
    features = focus15.RISK + list(extra.columns)
    delayed = [x.join(checkpoint(read(p, "1m"), x.index)) for p, x in zip(PAIRS, frames, strict=True)]
    for year in YEARS:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        cutoff = start - pd.DateOffset(months=2)
        end = min(CUT, start + pd.DateOffset(years=1))
        required = focus15.RISK + focus15.SIGNED + ["event", "up_edge", "down_edge", "future_return"]
        train = pd.concat([x.loc[x.index + STEP < cutoff].dropna(subset=required) for x in frames])
        sample = pd.concat(
            [x.loc[x.index + STEP < cutoff].dropna(subset=FIELDS + ["event"]) for x in delayed]
        )
        sample = sample.loc[sample.excursion.round(12) < 0.005]
        check_tree = fit(sample, FIELDS, sample.event)
        trees = {
            "tree": (fit(train, focus15.RISK, train.event), focus15.RISK),
            "ranges": (fit(train, features, train.event), features),
            "proxy": (fit(train, features, train.future_return.round(12).abs().ge(0.003)), features),
        }
        if year == 2026:
            check_tree.save_model(str(WORK / "checkpoint.txt"))
            for name in NEW:
                trees[name][0].save_model(str(WORK / f"{name}.txt"))
        old = pd.read_parquet(PRIOR / f"15m-{year}.parquet")
        ref = pd.read_parquet(CACHE / f"{year}.parquet")
        if (
            (old.index < cutoff).any()
            or (old.index + STEP >= end).any()
            or (old.evaluation != (old.index >= start)).any()
            or (old.index[~old.evaluation] + STEP >= start).any()
        ):
            raise ValueError("Invalid split")
        parts = []
        for i, frame in enumerate(frames):
            d = old.loc[old.coin == i].copy()
            x = frame.loc[d.index]
            np.testing.assert_array_equal(d.event, x.event)
            z = delayed[i].loc[d.index, FIELDS]
            d["excursion"] = z.excursion
            d["check_score"] = pd.Series(
                check_tree.predict(z, validate_features=True, num_threads=3), index=d.index
            ).where(z.notna().all(axis=1))
            for name, (model, columns) in trees.items():
                d[name] = model.predict(x[columns], validate_features=True, num_threads=3)
            d["focus"] = (d.tree + d.boost) * 0.5
            for name in NEW:
                d[name] = (d[name] + d.focus) * 0.5
            parts.append(evaluate(d, ref.loc[ref.coin == i]))
        test = pd.concat(parts)
        if len(test) != len(ref):
            raise ValueError("Incomplete replay")
        test["year"] = str(year)
        test.to_parquet(WORK / f"{year}.parquet")
        print(year, len(train), len(test), flush=True)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    replay()
