"""Read-only diagnostic on the first 50 matched slots, including Dec 20 at 03:00 UTC."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from drop_features import build, eligible
from drop_replay import NEW, OUT, PAIRS, TIERS, WORK, proposals, watch_control
from drop_scores import daily_control, save, scores
from focus15_live_models import aggregate
from shadow_models import Candidates, credits
from shadow_stream import adjusted
from studio_history import bounds

from wintrader import focus15
from wintrader.focus_review import constrained

ORIGIN = 1797735600
START = 1797718500
LAST = START + 49 * 900
CASE = pd.Timestamp(ORIGIN, unit="s", tz="UTC")


def load():
    uri = Path("data/focus15-shadow.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        rows = pd.read_sql_query(
            """SELECT i.*,o.event,o.price as target,s.payload FROM issued i
                JOIN signals s USING(origin,pair) JOIN outcomes o USING(origin,pair)
                WHERE i.origin BETWEEN ? AND ? ORDER BY i.origin,i.pair,i.model""",
            db,
            params=(START, LAST),
        )
        assert all(v == 0 for v in credits(db, ORIGIN).values())
    assert len(rows) == 50 * 3 * 6 and rows.alert.sum() == 0
    rows.index = pd.to_datetime(rows.origin, unit="s", utc=True)
    return rows


def audit():
    rows = load()
    minute = {
        p: pd.read_parquet(f"reports/focus15-forward/{p}.parquet").loc[
            : pd.Timestamp(LAST + 900, unit="s", tz="UTC")
        ]
        for p in PAIRS
    }
    bars = {p: aggregate(m, LAST + 900) for p, m in minute.items()}
    market = pd.DataFrame({p: b.close for p, b in bars.items()})
    before, after = build(minute, market.index)
    config = json.loads((OUT / "limits-2026.json").read_text())
    c = Candidates()
    trees = {
        "focus_tree": c.old.trees["focus"],
        "intrabar": c.old.trees["boost"],
        "range_tree": c.new,
        **{k: lgb.Booster(model_file=str(WORK / f"{k}.txt")) for k in ("cross", "check")},
    }
    parts = []
    effects = []
    cases = []
    counter = []
    for i, p in enumerate(PAIRS):
        cfg = config[p]
        group = rows.loc[rows.pair == p]
        base = group.loc[group.model == "focus"]
        signals = base.payload.map(json.loads)
        index = base.index
        b = bars[p]
        x = (
            focus15.features(b, market, minute[p], p, i, bounds(b))
            .join(before[p])
            .dropna(subset=c.new.feature_name())
        )
        z = x.join(after[p])
        d = pd.DataFrame(index=x.index)
        for name, tree in trees.items():
            a = (z if name == "check" else x)[tree.feature_name()]
            d[name] = tree.predict(a, num_threads=2, validate_features=True)
            if i < 2 and name in ("focus_tree", "range_tree", "intrabar"):
                row = a.loc[[CASE]]
                v = tree.predict(row, pred_contrib=True, num_threads=2)[0]
                prob = d.at[CASE, name]
                np.testing.assert_allclose(v.sum(), np.log(prob / (1 - prob)))
                for key, num in zip(tree.feature_name(), v[:-1], strict=True):
                    effects.append(
                        dict(pair=p, tree=name, feature=key, value=row[key].iat[0], log_odds=num)
                    )
        d["focus"] = (d.focus_tree + d.intrabar) * 0.5
        d["ranges"] = (d.focus + d.range_tree) * 0.5
        d["cross"] = (d.ranges + d.cross) * 0.5
        for name in ("minute", "joint"):
            d[name + "_ok"] = eligible(after[p].loc[x.index], name == "joint")
        test = d.loc[index].copy()
        test["pair"] = p
        test["event"] = base.event
        test["future_return"] = base.target / base.price - 1
        np.testing.assert_array_equal(test.event, (test.future_return.round(12).abs() >= 0.005))
        np.testing.assert_allclose(b.close.loc[index], base.price)
        np.testing.assert_allclose(b.close.shift(-1).loc[index], base.target)
        for m in ("focus", "range", "pressure"):
            source = "focus" if m == "focus" else "ranges"
            score = test[source].to_numpy()
            if m == "pressure":
                score = np.array([adjusted(r, s) for r, s in zip(score, signals, strict=True)])
            for k, tier in enumerate(TIERS):
                recorded = group.loc[group.model == m + ("_watch" if k else "")]
                np.testing.assert_allclose(score, recorded.probability, atol=1e-8)
                limit = (
                    d[source].shift().rolling(1344).quantile(0.8).loc[index]
                    if k
                    else c.old.levels[p]["focus"]
                    if m == "focus"
                    else cfg["ranges"]
                )
                np.testing.assert_allclose(limit, recorded.threshold, atol=1e-8)
                test[m + "_" + tier] = recorded.alert.astype(bool)
        cap = test[["range_standard", "range_watch"]].to_numpy()
        period = d.index.isin(index)
        for name, (early, raw) in proposals(d, cfg).items():
            safe = constrained(index, test.event.to_numpy(), cap, raw[period])
            for k, tier in enumerate(TIERS):
                test[name + "_" + tier] = safe[:, k]
                test[name + "_early_" + tier] = early[period, k] & safe[:, k]
                test[name + "_raw_" + tier] = raw[period, k]
        watch_control(test, d, z, cap)
        parts.append(test)
        if not test.at[CASE, "event"]:
            continue
        observed = group.loc[[CASE]].set_index("model")
        signal = signals.at[CASE]
        initial = base.at[CASE, "price"]
        path = minute[p].loc[CASE : CASE + pd.Timedelta(minutes=15)] / initial - 1
        crossing = path.close.round(12).abs() >= 0.005
        touch = np.maximum(path.high, -path.low).round(12).iloc[1:] >= 0.005
        assert crossing.any() and touch.any()
        cases.append(
            dict(
                pair=p,
                origin=CASE,
                delay=base.at[CASE, "issued"] - ORIGIN,
                price=initial,
                target=base.at[CASE, "target"],
                change=test.at[CASE, "future_return"],
                first_close=crossing.idxmax(),
                first_touch_minute_end=touch.idxmax(),
                move_one=path.close.iloc[1],
                move_three=path.close.iloc[3],
                prior_return=b.close.pct_change().at[CASE],
                prior_span=x.span.at[CASE],
                prior_hour=x.h1.at[CASE],
                prior_30m=x.m30.at[CASE],
                smooth_level=test.smooth_level.at[CASE],
                consensus=test.consensus_ok.at[CASE],
                consensus_proposed=test.consensus_raw_watch.at[CASE],
                consensus_alert=test.consensus_watch.at[CASE],
                **signal,
            )
        )
        for name in ("focus", "range", "pressure", *NEW):
            if name in ("focus", "range", "pressure"):
                standard = observed.at[name, "threshold"]
                watch = observed.at[name + "_watch", "threshold"]
                values = group.loc[group.model == name, "probability"]
            elif name == "cross":
                standard = cfg["cross"]
                watch = d.cross.shift().rolling(1344).quantile(0.8).at[CASE]
                values = test.cross
            else:
                standard, watch = cfg[name]
                values = test.check
            best = (
                adjusted(
                    test.at[CASE, "ranges"], dict(usable=True, trades=20, flow=1, near=1, book=1)
                )
                if name == "pressure"
                else None
            )
            delayed = name in ("minute", "joint")
            counter.append(
                dict(
                    pair=p,
                    model=name,
                    score=values.at[CASE],
                    standard=standard,
                    watch=watch,
                    eligible=bool(test.at[CASE, name + "_ok"]) if delayed else True,
                    max_pressure=best,
                    quiet_at_or_above=int(((values >= values.at[CASE]) & test.event.eq(0)).sum())
                    if not delayed
                    else None,
                    quiet=int(test.event.eq(0).sum()),
                )
            )
    for name, table in [("cases", cases), ("case_scores", counter), ("effects", effects)]:
        pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    counts, _ = scores(daily_control(pd.concat(parts)), "trial", ["focus", "range", "pressure"])
    save(counts, OUT / "diagnostic.csv")


if __name__ == "__main__":
    audit()
