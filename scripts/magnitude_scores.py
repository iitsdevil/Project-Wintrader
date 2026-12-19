"""Score fixed next-candle probability models and threshold policies on matched rows."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from wintrader import moves, pulse, range_trial, significant, surge

ROOT = Path("results/magnitude")
CACHE = Path("reports/magnitude")
NAMES = ["surge", "moves", "studio", "regime", *significant.MODELS]
PAIRS = surge.PAIRS
BREAK = ["rolling", "nominal", "breakout"]
YEARS = (2025, 2026)


def fraction(x, y):
    return float(x / y) if y else np.nan


def quality(y, p):
    return dict(
        n=len(y),
        events=int(y.sum()),
        rate=y.mean(),
        mean_p=p.mean(),
        brier=np.square(p - y).mean(),
        ap=average_precision_score(y, p) if y.sum() else np.nan,
    )


def alarms(y, on):
    actual = int(y.sum())
    hits = float(y @ on)
    count = float(on.sum())
    return dict(
        alerts=count,
        hits=hits,
        false_alerts=count - hits,
        coverage=count / len(y),
        precision=fraction(hits, count),
        recall=fraction(hits, actual),
    )


def budget(p):
    """Diagnostic only. Share the last slot fractionally across tied candidates."""
    n = max(1, len(p) // 10)
    threshold = np.partition(p, -n)[-n]
    above = p > threshold
    tied = p == threshold
    return above.astype(float) + tied * ((n - above.sum()) / tied.sum())


def tail_policies(frame, name):
    val = frame.loc[~frame.evaluation, name]
    test = frame.loc[frame.evaluation, name].to_numpy()
    if val.empty or not np.isfinite(test).all() or not np.isfinite(val).all():
        raise ValueError("Incomplete score series")
    return {
        "p90": test > val.quantile(0.90),
        "p975": test > val.quantile(0.975),
        "top10": budget(test),
    }


def lower_bound(data, y, model, ref):
    """Resample UTC weeks jointly across coins and models."""
    if model == ref:
        return 0.0, 0.0
    err = np.square(data[[ref, model]].to_numpy() - y[:, None])
    periods = (data.index - pd.Timestamp("2024-12-30", tz="UTC")).days // 7
    block = pd.DataFrame(err).groupby(periods).sum().to_numpy()
    count = len(block)
    weights = np.random.default_rng(7).multinomial(count, np.full(count, 1 / count), size=10000)
    draws = weights @ block
    return 1 - err[:, 1].mean() / err[:, 0].mean(), np.quantile(1 - draws[:, 1] / draws[:, 0], 0.01)


def rankings(d, names):
    """Tie-aware top pick. All coins must have the same origin and horizon."""
    indexes = [d.loc[d.coin == i].sort_index() for i in range(3)]
    common = indexes[0].index.intersection(indexes[1].index).intersection(indexes[2].index)
    parts = [f.loc[common] for f in indexes]

    def matrix(k):
        return np.column_stack([f[k] for f in parts])

    size = matrix("size").round(12)
    winners = size == size.max(axis=1, keepdims=True)
    credit = winners / winners.sum(axis=1, keepdims=True)
    event = matrix("event")
    for name in names:
        p = matrix(name)
        best = p == p.max(axis=1, keepdims=True)
        weight = best / best.sum(axis=1, keepdims=True)
        yield dict(
            model=name,
            n=len(common),
            largest=(weight * credit).sum(axis=1).mean(),
            event_rate=(weight * event).sum(axis=1).mean(),
            equally_weighted=event.mean(),
            mean_size=(weight * size).sum(axis=1).mean(),
        )


def summarize(frames, h, label, names):
    scored = []
    yearly = []
    for year, frame in zip(YEARS, frames, strict=True):
        for i, pair in enumerate(PAIRS):
            one = frame.loc[frame.coin == i]
            test = one.loc[one.evaluation].copy()
            test["year"] = year
            for name in names:
                for policy, on in tail_policies(one, name).items():
                    test[name + "_" + policy] = on
                yearly.append(
                    dict(
                        pair=pair,
                        year=year,
                        h=h,
                        model=name,
                        **quality(test[label].to_numpy(), test[name].to_numpy()),
                    )
                )
            scored.append(test)
    d = pd.concat(scored)
    ref = names[0]
    overall = []
    slices = []
    policy_rows = []
    for pair, f in [("all", d)] + [(pair, d.loc[d.coin == i]) for i, pair in enumerate(PAIRS)]:
        y = f[label].to_numpy()
        for model in names:
            p = f[model].to_numpy()
            key = dict(pair=pair, h=h, model=model)
            for policy in ("p90", "p975", "top10"):
                policy_rows.append(
                    dict(**key, policy=policy, **alarms(y, f[model + "_" + policy].to_numpy()))
                )
            row = dict(**key, **quality(y, p))
            if pair == "all":
                gain, low = lower_bound(f, y, model, ref)
                stable = True
                for year in YEARS:
                    mask = f.year.to_numpy() == year
                    stats = quality(y[mask], p[mask])
                    stable &= stats["brier"] < np.square(f[ref].to_numpy()[mask] - y[mask]).mean()
                    yearly.append(dict(**key, year=year, **stats))
                better = (y @ f[model + "_top10"].to_numpy()) > (y @ f[ref + "_top10"].to_numpy())
                row.update(
                    gain=gain,
                    lower99=low,
                    review=bool(gain >= 0.02 and low > 0 and stable and better),
                )
                for i, state in enumerate(significant.STATES):
                    mask = f.state.to_numpy() == i
                    if mask.any():
                        slices.append(
                            dict(
                                **key,
                                state=state,
                                **quality(y[mask], p[mask]),
                                **alarms(y[mask], f[model + "_p90"].to_numpy()[mask]),
                            )
                        )
            overall.append(row)
    return dict(scores=overall, alerts=policy_rows, regimes=slices, years=yearly)


def depth_test(path):
    """Desktop snapshot only. No interaction with the live recorder."""
    records = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        for pair in PAIRS:
            depth = pd.read_sql_query(
                """SELECT seen,spread_bp,imbalance FROM depth
                WHERE pair=? AND seen>=unixepoch('2026-12-14') ORDER BY seen""",
                con,
                params=[pair],
            )
            calls = pd.read_sql_query(
                """SELECT c.origin*1.0 origin,c.horizon h,
               abs(round(c.outcome/c.price-1,12))>=0.005 event,w.down+w.up surge,
               json_extract(m.forecast,'$.up')+json_extract(m.forecast,'$.down') moves
               FROM calls c JOIN watches w ON c.pair=w.pair AND c.origin=w.origin AND c.horizon=w.h
               JOIN moves m ON c.pair=m.pair AND c.origin=m.origin AND c.horizon=m.horizon
               WHERE c.pair=? AND c.version=? AND m.version=? AND w.version=?
               AND c.origin>=unixepoch('2026-12-14') AND c.outcome IS NOT NULL
               AND c.issued-c.origin BETWEEN 0 AND 10 AND w.issued-c.origin BETWEEN 0 AND 10
               AND m.issued-c.origin BETWEEN 0 AND 10""",
                con,
                params=[pair, pulse.VERSION, moves.VERSION, surge.VERSION],
            )
            records.append(significant.orderbook(calls, depth).assign(pair=pair))
    data = pd.concat(records)
    for h, d in data.groupby("h"):
        for pair, subset in [("all", d), *d.groupby("pair")]:
            for model in ("surge", "moves", "book"):
                yield dict(
                    h=h,
                    pair=pair,
                    model=model,
                    changed=(subset.book != subset.surge).sum(),
                    **quality(subset.event.to_numpy(), subset[model].to_numpy()),
                )


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    tables = {}
    for h in reversed(pulse.STEPS):
        frames = [pd.read_parquet(CACHE / f"predictions-{h}-{year}.parquet") for year in YEARS]
        d = pd.concat([f.loc[f.evaluation] for f in frames])
        tables.setdefault("ranking", []).extend(dict(h=h, **r) for r in rankings(d, NAMES))
        tasks = [("event", NAMES)]
        if h in range_trial.FRAMES:
            tasks.append(("breach", BREAK))
        for target, names in tasks:
            for key, rows in summarize(frames, h, target, names).items():
                tables.setdefault(target + "_" + key, []).extend(rows)
        print("Checked", h, len(d), flush=True)
    tables["depth"] = list(depth_test(Path("data/pulse.sqlite")))
    for name, rows in tables.items():
        result = pd.DataFrame(rows)
        result.to_csv(ROOT / f"{name}.csv", index=False, float_format="%.10g")
    publish()


def publish():
    output = {}
    for name in (
        "event_scores",
        "event_alerts",
        "breach_scores",
        "breach_alerts",
        "depth",
        "ranking",
    ):
        result = pd.read_csv(ROOT / f"{name}.csv")
        output[name] = json.loads(result.to_json(orient="records"))
    Path("src/wintrader/web/static/studio.moves.json").write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
