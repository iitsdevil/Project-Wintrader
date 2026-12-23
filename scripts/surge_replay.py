"""Annual pooled walk-forward tests. No model selection or threshold sweep."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from flow_replay import CFG, CUT
from surge_inputs import OUT

from wintrader import pulse, surge
from wintrader.holdout import guard_development, holdout_end

PARAMS = dict(
    objective="multiclass",
    num_class=3,
    learning_rate=0.07,
    num_leaves=12,
    min_data_in_leaf=80,
    num_threads=3,
    verbosity=-1,
    seed=91,
    deterministic=True,
    force_col_wise=True,
    lambda_l2=5,
)
FEATURES = list(
    surge.features(
        pd.DataFrame(columns=["high", "low", "close", "buy", "volume"], dtype=float), "BTCUSDT"
    ).columns
)


def make_frame(bars, pair, step):
    dt = pd.Timedelta(seconds=step)
    if not bars.index.to_series().diff().iloc[1:].eq(dt).all():
        raise ValueError("Expected a regular time grid with explicit gaps")
    f = surge.features(bars, pair)
    f["price"] = bars.close
    f["outcome"] = bars.close.shift(-1)
    f["ret"] = f.outcome / f.price - 1
    f["label"] = surge.labels(f.ret)
    f["target"] = f.index + dt
    return f.dropna(subset=["label"])


def split(f, year):
    boundary = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
    cal = boundary - pd.DateOffset(months=2)
    train = f.loc[f.target < cal]
    if len(train) > 180000:
        train = train.sample(180000, random_state=year).sort_index()
    validation = f.loc[(f.index >= cal) & (f.target < boundary)]
    test = f.loc[(f.index >= boundary) & (f.target < boundary + pd.DateOffset(years=1))]
    return train, validation, test


def scored(model, f, gates):
    p = model.predict(f[FEATURES], num_threads=3)
    r = f[["target", "price", "outcome", "ret", "label", "last", "risk4"]].copy()
    r[["down", "inside", "up"]] = p
    r["watch"] = surge.classify(p, gates["model"])
    r["vol_watch"] = r.risk4 > gates["risk"]
    return r


def summarize(r):
    y = r.label
    event = y != 1
    active = r.watch != 1
    vol = r.vol_watch
    hit = r.watch == y
    long = r.watch == 2
    down = r.watch == 0
    move = event & active
    momentum = np.where(r["last"] > 0, 2, 0)
    return dict(
        n=len(r),
        events=event.sum(),
        prevalence=event.mean(),
        alerts=active.sum(),
        coverage=active.mean(),
        precision=event[active].mean(),
        recall=active[event].mean(),
        false_alerts=(active & ~event).sum(),
        correct_side_and_size=hit[active].mean(),
        side_given_move=hit[move].mean(),
        momentum=(momentum == y)[move].mean(),
        reversal=(momentum != y)[move].mean(),
        up_calls=long.sum(),
        up_hits=hit[long].sum(),
        up_recall=hit[y == 2].mean(),
        down_calls=down.sum(),
        down_hits=hit[down].sum(),
        down_recall=hit[y == 0].mean(),
        vol_coverage=vol.mean(),
        vol_precision=event[vol].mean(),
        vol_recall=vol[event].mean(),
        brier=((1 - r.inside - event.astype(float)) ** 2).mean(),
        long_net_bp=(r.ret[long].mean() - pulse.COST) * 10000,
    )


def evaluate(h, step):
    frames = {}
    rows = []
    for pair in surge.PAIRS:
        bars = pd.read_parquet(OUT / f"{pair}-{h}.parquet")
        guard_development(bars.index, CFG)
        frames[pair] = make_frame(bars, pair, step)
    output = {p: [] for p in frames}
    for year in range(2022, CUT.year + 1):
        splits = {p: split(f, year) for p, f in frames.items()}
        fit = pd.concat([a for a, b, c in splits.values() if len(a)])
        model = lgb.train(PARAMS, lgb.Dataset(fit[FEATURES], label=fit.label), num_boost_round=48)
        gates = {}
        for pair, (_, valid, test) in splits.items():
            if len(valid) < 100 or test.empty:
                continue
            p = model.predict(valid[FEATURES], num_threads=3)
            gates[pair] = dict(
                model=float(np.quantile(p[:, 0] + p[:, 2], 0.9)),
                risk=float(valid.risk4.quantile(0.9)),
            )
            r = scored(model, test, gates[pair])
            r["fold"] = year
            output[pair].append(r)
            rows.append(dict(pair=pair, h=h, period=str(year), **summarize(r)))
        model.save_model(str(OUT / f"{h}-{year}.txt"))
        (OUT / f"{h}-{year}.json").write_text(json.dumps(gates))
        print(h, year, len(fit), flush=True)
        del fit, splits
    for pair, parts in output.items():
        all_rows = pd.concat(parts)
        all_rows.index.name = "origin"
        all_rows.to_parquet(OUT / f"scored-{pair}-{h}.parquet")
        rows.append(dict(pair=pair, h=h, period="all", **summarize(all_rows)))
        raw = pd.read_parquet(f"reports/flow/recent-{pair}.parquet")
        raw = raw.loc[: pd.Timestamp("2026-12-14 15:33", tz="UTC")]
        if raw.index.min() < holdout_end(CFG):
            raise ValueError("Locked data")
        groups = raw.resample(pd.Timedelta(seconds=step), closed="right", label="right")
        recent = groups.agg(dict(high="max", low="min", close="last", volume="sum", buy="sum"))
        recent.loc[groups.close.count() != step // 60] = np.nan
        f = make_frame(recent, pair, step)
        if not f.empty:
            current = scored(model, f, gates[pair])
            current.to_parquet(OUT / f"recent-check-{pair}-{h}.parquet")
            rows.append(dict(pair=pair, h=h, period="recent", **summarize(current)))
    return rows


if __name__ == "__main__":
    metrics = []
    for h in reversed(pulse.STEPS):
        metrics += evaluate(h, pulse.STEPS[h])
        pd.DataFrame(metrics).to_csv(OUT / "progress.csv", index=False)
    pd.DataFrame(metrics).to_csv("results/surge.csv", index=False, float_format="%.8f")
