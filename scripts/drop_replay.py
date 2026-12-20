"""Development-only BTC/SOL miss follow-up. No trial data is used by this replay."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from breakout_replay import read
from drop_features import build, eligible
from focus15_replay import CUT, PAIRS, PRIOR, STEP, YEARS, inputs
from focus15_review import WORK as ARCHIVE
from focus15_review import fit
from shadow_models import ART

from wintrader import focus15
from wintrader.focus_review import constrained, false_limit

WORK = Path("reports/drop-review")
OUT = Path("results/drop-review")
TIERS = ("standard", "watch")
NEW = ("cross", "minute", "joint")
WATCH = ("smooth", "consensus")


def limits(score, standard):
    wide = score.shift().rolling(1344, min_periods=120).quantile(0.8).fillna(standard)
    return np.column_stack([np.full(len(score), standard), np.minimum(standard, wide)])


def late_limits(cal, early, allowed, score, reference):
    """Use remaining calibration false counts. Fund standard upgrades first."""
    quiet = cal.event.eq(0).to_numpy()
    rules = []
    available = allowed & quiet
    for k in (0, 1):
        issued = early[:, k].copy()
        if k:
            issued |= allowed & (score > rules[0])
        slots = max(0, int(reference[quiet, k].sum() - issued[quiet].sum()))
        pool = score[available & ~issued]
        if not slots or not len(pool):
            rules.append(1.0)
        elif slots >= len(pool):
            rules.append(0.0)
        else:
            rules.append(false_limit(pool, np.zeros(len(pool)), slots))
    return rules


def learn(cal, range_level):
    ref = cal.ranges.to_numpy()[:, None] > limits(cal.ranges, range_level)
    quiet = cal.event.eq(0).to_numpy()
    settings = dict(
        ranges=float(range_level),
        cross=false_limit(cal.cross.to_numpy(), cal.event.to_numpy(), int(ref[quiet, 0].sum())),
    )
    early = cal.ranges.to_numpy()[:, None] > 1.05 * limits(cal.ranges, range_level)
    for name in ("minute", "joint"):
        settings[name] = late_limits(
            cal, early, cal[name + "_ok"].to_numpy(), cal.check.to_numpy(), ref
        )
    return settings


def proposals(d, config):
    """Only the second array of each returned pair can use the minute-one candle."""
    cross = d.cross.to_numpy()[:, None] > limits(d.cross, config["cross"])
    result = {"cross": (cross, cross)}
    early = d.ranges.to_numpy()[:, None] > 1.05 * limits(d.ranges, config["ranges"])
    for name in ("minute", "joint"):
        extra = d[name + "_ok"].to_numpy()[:, None] & (d.check.to_numpy()[:, None] > config[name])
        combined = early | extra
        combined[:, 1] |= combined[:, 0]
        result[name] = (early, combined)
    return result


def watch_control(t, d, z, cap):
    """Protect standard alerts and only redistribute the inclusive watch budget."""
    prior = d.ranges.shift()
    level = np.sqrt(
        prior.rolling(1344, min_periods=120).quantile(0.8)
        * prior.rolling(5376, min_periods=120).quantile(0.8)
    )
    t["smooth_level"] = level.reindex(t.index)
    x = z.loc[t.index]
    moves = x[[f"coin{i}_step_next" for i in range(3)]].to_numpy()
    tails = x[[f"coin{i}_tail60" for i in range(3)]].to_numpy()
    shock = (moves > tails).all(axis=1) | (moves < -tails).all(axis=1)
    t["consensus_ok"] = shock & t.minute_ok
    early = cap[:, 0] | (d.ranges.loc[t.index] > t.smooth_level).to_numpy()
    for name in WATCH:
        wide = early if name == "smooth" else early | t.consensus_ok.to_numpy()
        raw = np.column_stack([cap[:, 0], wide])
        safe = constrained(t.index, t.event.to_numpy(), cap, raw)
        np.testing.assert_array_equal(safe[:, 0], cap[:, 0])
        quiet = t.event.eq(0).to_numpy()
        if ((safe[quiet, 1].cumsum() - cap[quiet, 1].cumsum()) > 0).any():
            raise ValueError("Watch savings exceeded")
        t[name + "_raw_watch"] = wide
        t[name + "_watch"] = safe[:, 1]
        t[name + "_early_watch"] = safe[:, 1] & early


def evaluate(d, ref, config, x):
    mask = d.evaluation.to_numpy()
    t = d.loc[mask, ["event", "future_return", "cross", "check", "minute_ok", "joint_ok"]].copy()
    pd.testing.assert_index_equal(t.index, ref.index)
    for col in ("event", "ranges", "focus"):
        np.testing.assert_allclose(d.loc[mask, col], ref[col], rtol=1e-8)
    base = ref[["focus_standard", "focus_wide"]].to_numpy()
    cap = ref[["ranges_cap_standard", "ranges_cap_wide"]].to_numpy()
    actual = d.ranges.to_numpy()[:, None] > limits(d.ranges, config["ranges"])
    y = t.event.to_numpy()
    np.testing.assert_array_equal(constrained(t.index, y, base, actual[mask]), cap)
    for k, tier in enumerate(TIERS):
        t["focus_" + tier] = base[:, k]
        t["range_" + tier] = cap[:, k]
        t["previous_" + tier] = ref["standard" if k == 0 else "expanded"]
    for name, (early, raw) in proposals(d, config).items():
        safe = constrained(t.index, y, cap, raw[mask])
        for compare in [cap, base]:
            diff = (safe.astype(int) - compare) * (y == 0)[:, None]
            if (diff.cumsum(axis=0) > 0).any():
                raise ValueError("Cumulative false count exceeded")
        for k, tier in enumerate(TIERS):
            t[name + "_raw_" + tier] = raw[mask, k]
            t[name + "_" + tier] = safe[:, k]
            t[name + "_early_" + tier] = safe[:, k] & early[mask, k]
    watch_control(t, d, x, cap)
    return t


def replay():
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    frames = inputs()
    before, after = build({p: read(p, "1m") for p in PAIRS}, frames[0].index)
    # Keep t+1 inputs out of the origin feature set and label columns out of both.
    original = lgb.Booster(model_file=str(ART / "ranges.txt")).feature_name()
    fields = focus15.RISK + list(before[PAIRS[0]])
    delayed = fields + list(after[PAIRS[0]])
    for i, p in enumerate(PAIRS):
        frames[i] = frames[i].join(before[p]).join(after[p])
    required = focus15.RISK + focus15.SIGNED + ["event", "up_edge", "down_edge", "future_return"]
    for year in YEARS:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        cut = start - pd.DateOffset(months=2)
        end = min(CUT, start + pd.DateOffset(years=1))
        train = pd.concat([x.loc[x.index + STEP < cut].dropna(subset=required) for x in frames])
        sample = train.loc[eligible(train[list(after[PAIRS[0]])], False)]
        trees = {
            name: fit(train, cols, train.event)
            for name, cols in [("tree", focus15.RISK), ("ranges", original), ("cross", fields)]
        }
        trees["check"] = fit(sample, delayed, sample.event)
        old = pd.read_parquet(PRIOR / f"15m-{year}.parquet")
        archive = pd.read_parquet(ARCHIVE / f"{year}.parquet")
        if (
            train.index.max() + STEP >= cut
            or old.index.min() < cut
            or old.index.max() + STEP >= end
            or (old.evaluation != (old.index >= start)).any()
            or (old.index[~old.evaluation] + STEP >= start).any()
        ):
            raise ValueError("Invalid split")
        configs = {}
        parts = []
        for i, p in enumerate(PAIRS):
            d = old.loc[old.coin == i, ["evaluation", "boost", "event"]].copy()
            x = frames[i].loc[d.index]
            np.testing.assert_array_equal(d.event, x.event)
            d["future_return"] = x.future_return
            for key, model in trees.items():
                d[key] = model.predict(x[model.feature_name()], num_threads=3, validate_features=True)
            d["focus"] = (d.tree + d.boost) * 0.5
            d["ranges"] = (d.focus + d.ranges) * 0.5
            d["cross"] = (d.ranges + d.cross) * 0.5
            for name in ("minute", "joint"):
                d[name + "_ok"] = eligible(after[p].loc[d.index], name == "joint")
            cal = d.loc[~d.evaluation]
            focus_budget = int((cal.event.eq(0) & (cal.focus > cal.focus.quantile(0.9))).sum())
            level = false_limit(cal.ranges.to_numpy(), cal.event.to_numpy(), focus_budget)
            configs[p] = learn(cal, level)
            ref = archive.loc[archive.coin == i]
            np.testing.assert_allclose(ref.ranges_threshold, level)
            test = evaluate(d, ref, configs[p], x)
            test["pair"] = p
            parts.append(test)
        pd.concat(parts).to_parquet(WORK / f"{year}.parquet")
        if year == 2026:
            for name in ("cross", "check"):
                trees[name].save_model(str(WORK / f"{name}.txt"))
        (OUT / f"limits-{year}.json").write_text(
            json.dumps(configs, indent=2, allow_nan=False) + "\n"
        )
        print(year, len(train), len(sample), sum(map(len, parts)), flush=True)


if __name__ == "__main__":
    replay()
