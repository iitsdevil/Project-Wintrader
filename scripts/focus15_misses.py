"""Read-only reconstruction of the first 11 settled slots on 19 Dec 2026."""

import sqlite3
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from focus15_checkpoint import FIELDS
from focus15_live_models import Models, aggregate
from focus15_review import NEW, WORK
from studio_history import bounds

from wintrader import breakout, focus15, surge
from wintrader.focus_review import checkpoint, cross_features, minute_features

OUT = Path("results/focus15-review")
START = 1797706800
LAST = START + 10 * 900


def audit():
    uri = Path("data/focus15-forward.sqlite").resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        rows = pd.read_sql_query(
            """SELECT i.origin,i.pair,i.price,o.price AS target,o.event,i.model,
               i.issued-i.origin AS delay,i.probability,i.alert,i.threshold
               FROM issued i JOIN outcomes o USING(origin,pair)
               WHERE i.origin BETWEEN ? AND ? ORDER BY i.origin,i.pair,i.model""",
            db,
            params=(START, LAST),
        )
    finally:
        db.close()
    focus = rows[rows.model == "focus"]
    assert len(focus) == 33 and focus.event.sum() == 2
    models = Models()
    cache = {p: pd.read_parquet(f"reports/focus15-forward/{p}.parquet") for p in surge.PAIRS}
    records = []
    effects = []
    counterfactual = []
    replay = pd.read_parquet(WORK / "2026.parquet")
    for row in focus.loc[focus.event == 1].itertuples():
        t = pd.Timestamp(row.origin, unit="s", tz="UTC")
        pair = row.pair
        minute = {p: d.loc[:t] for p, d in cache.items()}
        bars = {p: aggregate(m, row.origin) for p, m in minute.items()}
        market = pd.DataFrame({p: b.close for p, b in bars.items()})
        b = bars[pair]
        x = focus15.features(b, market, minute[pair], pair, list(surge.PAIRS).index(pair), bounds(b))
        scores = []
        for name, features in [("boost", breakout.RISK), ("focus", focus15.RISK)]:
            tree = models.trees[name]
            a = x[features].tail(1)
            scores.append(tree.predict(a, validate_features=True, num_threads=2)[0])
            contributions = tree.predict(a, pred_contrib=True, num_threads=2)[0]
            np.testing.assert_allclose(contributions.sum(), np.log(scores[-1] / (1 - scores[-1])))
            for key, v in zip(features + ["intercept"], contributions, strict=True):
                effects.append(
                    dict(
                        pair=pair,
                        tree=name,
                        feature=key,
                        value=a[key].iat[0] if key in a else 1,
                        log_odds=v,
                    )
                )
        np.testing.assert_allclose(np.mean(scores), row.probability, rtol=1e-6)
        local = {p: minute_features(m, bars[p].index) for p, m in minute.items()}
        enriched = x.join(cross_features(local, pair)).tail(1345)
        base = (
            sum(
                models.trees[k].predict(enriched[cols], validate_features=True, num_threads=2)
                for k, cols in [("boost", breakout.RISK), ("focus", focus15.RISK)]
            )
            * 0.5
        )
        for name in NEW:
            alt = lgb.Booster(model_file=str(WORK / f"{name}.txt"))
            score = 0.5 * (
                base
                + alt.predict(enriched[alt.feature_name()], validate_features=True, num_threads=2)
            )
            thresholds = replay.loc[replay.coin == list(surge.PAIRS).index(pair), name + "_threshold"]
            assert thresholds.nunique() == 1
            counterfactual.append(
                dict(
                    pair=pair,
                    model=name,
                    score=score[-1],
                    standard=thresholds.iat[0],
                    watch=np.quantile(score[:-1], 0.8),
                )
            )
        group = rows[(rows.pair == pair) & (rows.origin == row.origin)]
        watch = group[group.model == "focus_watch"].iloc[0]
        np.testing.assert_allclose(np.quantile(base[:-1], 0.8), watch.threshold, rtol=1e-6)
        assert not rows.loc[rows.model.isin(["focus", "focus_watch"]), "alert"].any()
        through_five = cache[pair].loc[: t + pd.Timedelta(minutes=5)]
        partial = checkpoint(through_five, x.index[-1:])
        tree = lgb.Booster(model_file=str(WORK / "checkpoint.txt"))
        check = tree.predict(x.tail(1).join(partial)[FIELDS], validate_features=True, num_threads=2)[
            0
        ]
        levels = replay.loc[replay.coin == list(surge.PAIRS).index(pair)].iloc[0]
        counterfactual.append(
            dict(
                pair=pair,
                model="checkpoint",
                score=check,
                standard=levels.check_limit_standard,
                watch=levels.check_limit_expanded,
                excursion=partial.excursion.iat[0],
            )
        )
        quiet = focus[(focus.pair == pair) & (focus.event == 0)]
        path = cache[pair].close.loc[t : t + pd.Timedelta(minutes=15)]
        assert len(path) == 16 and path.iloc[0] == row.price and path.iloc[-1] == row.target
        crossed = (path / row.price - 1).round(12).abs().ge(0.005)
        records.append(
            dict(
                origin=t,
                pair=pair,
                price=row.price,
                target=row.target,
                change=row.target / row.price - 1,
                delay=row.delay,
                score=row.probability,
                standard=row.threshold,
                watch=watch.threshold,
                alerts=int(group.alert.sum()),
                prior_return=b.close.pct_change().iat[-1],
                prior_span=x.span.iat[-1],
                prior_realized=x.realized.iat[-1],
                prior_tail_rate=x.tail_rate.iat[-1],
                first_cross=crossed.idxmax(),
                quiet=len(quiet),
                quiet_at_or_above=int((quiet.probability >= row.probability).sum()),
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("misses", records),
        ("contributions", effects),
        ("counterfactual", counterfactual),
    ]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    print(pd.DataFrame(records).T)
    for key, d in pd.DataFrame(effects).groupby(["pair", "tree"]):
        print(key, d.nsmallest(6, "log_odds")[["feature", "log_odds"]].values.tolist())


if __name__ == "__main__":
    audit()
