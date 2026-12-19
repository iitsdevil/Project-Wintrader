"""Score frozen 15m predictions. Hindsight ranks are never forecast thresholds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from breakout_scores import paired, weekly
from focus15_replay import CACHE, OUT, PAIRS, YEARS
from magnitude_scores import NAMES

from wintrader import breakout, focus15

MOVES = [*NAMES, "boost", "blend", "tree", "focus"]
SIDES = ["even", "reverse", "pulse", "move_side", "surge_side", "side", "symmetric", "multi"]


def diagnostic(d):
    for year in YEARS:
        mask = d.year == str(year)
        f = d.loc[mask]
        for name in MOVES:
            scores = f[name].to_numpy()
            for tier, flag in [("standard", "standard"), ("wide", "expanded")]:
                level = focus15.cutoff(scores, f.event.to_numpy(), int(f.loc[f[flag], "event"].sum()))
                d.loc[mask, name + "_match_" + tier] = (scores >= level).astype(float)
        for i in range(len(PAIRS)):
            part = mask & (d.coin == i)
            for name in MOVES:
                scores = d.loc[part, name].to_numpy()
                for n in [10, 20]:
                    d.loc[part, name + "_top" + str(n)] = breakout.budget(scores, n)
    return d


def moves(f, meta):
    y = f.event.to_numpy(float)
    for name in MOVES:
        policies = {p: name + "_" + p for p in ("match_standard", "match_wide", "top10", "top20")}
        if name in ("focus", "surge", "boost", "blend"):
            policies.update(standard=name + "_standard", wide=name + "_wide")
        if name == "focus":
            policies.update(per_coin="per_coin", per_coin_wide="per_coin_wide")
        if name == "surge":
            policies["original"] = "standard"
        if name == "blend":
            policies["watches"] = "expanded"
        brier = np.square(y - f[name].to_numpy()).mean()
        for label, key in policies.items():
            on = f[key].to_numpy(float)
            hits = (on * y).sum()
            yield dict(
                **meta,
                model=name,
                policy=label,
                n=len(y),
                events=y.sum(),
                alerts=on.sum(),
                hits=hits,
                missed=y.sum() - hits,
                false_alerts=on.sum() - hits,
                precision=hits / on.sum() if on.sum() else None,
                recall=hits / y.sum(),
                brier=brier,
            )


def edges(d):
    for name in SIDES:
        p = d[name].to_numpy() if name != "even" else np.full(len(d), 0.5)
        d[name + "_win"] = np.where(p == 0.5, 0.5, (p > 0.5) == d.upper.to_numpy())
        d[name + "_err"] = (p - d.upper.to_numpy()) ** 2
    return d


def directions(f, meta):
    for label, on in [
        ("standard", f.b_standard),
        ("confident", f.confident),
        ("watches", f.b_expanded),
        ("all", f.evaluation),
    ]:
        s = f.loc[on & (f.breach == 1)]
        for name in SIDES:
            wins = s[name + "_win"].sum()
            yield dict(
                **meta,
                model=name,
                policy=label,
                issued=on.sum(),
                breaks=len(s),
                correct=wins,
                accuracy=wins / len(s) if len(s) else None,
                joint=wins / on.sum() if on.sum() else None,
                brier=s[name + "_err"].mean() if name != "reverse" else None,
            )


def gains(d):
    def result(label, model, metric, delta, den):
        return dict(
            policy=label,
            model=model,
            metric=metric,
            **paired([weekly(d.index, np.asarray(delta, float), np.asarray(den, float))]),
        )

    for tier, ref in [("standard", "standard"), ("wide", "expanded")]:
        diff = d["focus_" + tier].astype(float) - d[ref].astype(float)
        yield result(tier, "focus", "false_reduction", -diff * (1 - d.event), d[ref] * (1 - d.event))
        yield result(tier, "focus", "recall_gain", diff * d.event, d.event)
    for key, ref in [("per_coin", "standard"), ("per_coin_wide", "expanded")]:
        diff = d[key].astype(float) - d[ref].astype(float)
        yield result(key, "focus", "false_reduction", -diff * (1 - d.event), d[ref] * (1 - d.event))
        yield result(key, "focus", "recall_gain", diff * d.event, d.event)
    for q in ("top10", "top20"):
        yield result(q, "focus", "vs_blend", (d["focus_" + q] - d["blend_" + q]) * d.event, d.event)
    for label, on in [("standard", d.b_standard), ("confident", d.confident)]:
        hit = on & (d.breach == 1)
        for model in ("symmetric", "multi"):
            yield result(label, model, "vs_side", hit * (d[model + "_win"] - d.side_win), hit)
            yield result(label, model, "vs_even_loss", hit * (0.25 - d[model + "_err"]), hit)


def publish(d):
    moves_rows = []
    side_rows = []
    for year in ["all", *map(str, YEARS)]:
        group = d if year == "all" else d.loc[d.year == year]
        for i, pair in enumerate(["all", *PAIRS]):
            f = group if not i else group.loc[group.coin == i - 1]
            meta = dict(year=year, pair=pair)
            moves_rows.extend(moves(f, meta))
            side_rows.extend(directions(f, meta))
    a = pd.DataFrame(moves_rows)
    b = pd.DataFrame(side_rows)
    g = pd.DataFrame(gains(d))
    for name, frame in [("alerts", a), ("direction", b), ("paired", g)]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    keys = ["pair", "model", "policy"]
    for name, table in [("alerts", a), ("direction", b)]:
        old = pd.read_csv(f"results/breakout/{name}.csv")
        base = old[(old.h == "15m") & (old.year == "all")]
        if name == "alerts":
            base = base[(base.target == "event") & base.policy.isin(["top10", "top20"])]
            cols = ["alerts", "hits", "brier"]
        else:
            base = base[base.policy.isin(["standard", "all"])]
            cols = ["issued", "correct", "breaks"]
            base = base.rename(columns={"outside": "breaks"})
        check = base.merge(table[table.year == "all"], on=keys, how="left", validate="1:1")
        for col in cols:
            np.testing.assert_allclose(check[col + "_x"], check[col + "_y"], atol=1e-6)
    a = a[a.year == "all"]
    b = b[b.year == "all"]
    sample = {}
    for i, pair in enumerate(PAIRS):
        recent = d.loc[d.coin == i].tail(120)
        sample[pair] = dict(
            times=[int(t.timestamp()) for t in recent.index],
            **recent[
                [
                    "focus",
                    "focus_standard",
                    "focus_wide",
                    "per_coin",
                    "per_coin_wide",
                    "multi",
                    "symmetric",
                    "confident",
                    "b_standard",
                ]
            ]
            .round(7)
            .to_dict(orient="list"),
        )
    ui = dict(
        alerts=json.loads(a.to_json(orient="records")),
        direction=json.loads(b.to_json(orient="records")),
        sample=sample,
    )
    Path("src/wintrader/web/static/studio.focus15.json").write_text(
        json.dumps(ui, separators=(",", ":"), allow_nan=False), encoding="utf8"
    )
    print(
        a[(a.pair == "all") & a.model.isin(["focus", "surge", "blend", "boost", "tree"])]
        .round(6)
        .to_string(index=False)
    )
    print(
        a[
            (a.pair != "all")
            & a.policy.isin(["original", "watches", "standard", "wide"])
            & ((a.model == "focus") | a.policy.isin(["original", "watches"]))
        ]
        .round(5)
        .to_string(index=False)
    )
    print(
        b[(b.pair == "all") & b.policy.isin(["standard", "confident"])]
        .round(6)
        .to_string(index=False)
    )
    print(g.round(6).to_string(index=False))


if __name__ == "__main__":
    data = pd.concat([pd.read_parquet(CACHE / f"{year}.parquet") for year in YEARS])
    if not data.evaluation.all() or len(data) != 117786:
        raise ValueError("Mismatched evaluation universe")
    publish(edges(diagnostic(data)))
