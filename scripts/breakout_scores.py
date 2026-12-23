"""Score every candidate on matching annual folds. No test thresholds in alert policies."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from magnitude_scores import BREAK, NAMES, PAIRS, YEARS

from wintrader import breakout as br
from wintrader import pulse, range_trial

OUT = Path("results/breakout")
CACHE = Path("reports/breakout")


def weekly(index, numerator, denominator):
    week = (index - pd.Timestamp("2024-12-30", tz="UTC")).days // 7
    return pd.DataFrame(dict(delta=numerator, count=denominator)).groupby(week).sum()


def paired(blocks):
    grouped = pd.concat(blocks).groupby(level=0).sum()
    n = len(grouped)
    weights = np.random.default_rng(7).multinomial(n, np.full(n, 1 / n), size=10000)
    delta, count = (weights @ grouped.to_numpy()).T
    return dict(
        weeks=n,
        gain=grouped.delta.sum() / grouped["count"].sum(),
        lower99=np.quantile(delta[count > 0] / count[count > 0], 0.01),
    )


def alerts(f, label, ref, prefix, names, key, rows, blocks):
    test = f.loc[f.evaluation]
    y = test[label].to_numpy(float)
    for model in [ref, *[n for n in names if n != ref], "boost", "blend"]:
        col = prefix + model if model in ("boost", "blend") else model
        p = test[col].to_numpy(float)
        policies = dict(
            p90=p > f.loc[~f.evaluation, col].quantile(0.9),
            top10=br.budget(p, 10),
            top20=br.budget(p, 20),
        )
        if model == ref:
            np.testing.assert_array_equal(policies["p90"], test[prefix + "standard"])
            base = policies["top10"]
            policies["control"] = test[prefix + "control"].to_numpy()
        if model == "blend":
            policies["expanded"] = test[prefix + "expanded"].to_numpy()
            blocks.append(weekly(test.index, y * (policies["top10"] - base), y))
        for policy, on in policies.items():
            rows.append(
                dict(
                    **key,
                    target=label,
                    model=model,
                    policy=policy,
                    n=len(y),
                    events=y.sum(),
                    alerts=on.sum(),
                    hits=(y * on).sum(),
                    sse=np.square(p - y).sum(),
                )
            )


def directions(test, key, rows, blocks):
    for policy, on in [
        ("all", np.ones(len(test), dtype=bool)),
        ("standard", test.b_standard),
        ("expanded", test.b_expanded),
    ]:
        f = test.loc[on & test.breach.eq(1)]
        y = f.upper.to_numpy()
        for name in ["even", "reverse", "pulse", "move_side", "surge_side", "side"]:
            p = f[name].to_numpy() if name != "even" else np.full(len(f), 0.5)
            correct = np.where(p == 0.5, 0.5, (p > 0.5) == y)
            err = (p - y) ** 2
            rows.append(
                dict(
                    **key,
                    policy=policy,
                    model=name,
                    issued=on.sum(),
                    outside=len(y),
                    correct=correct.sum(),
                    sse=err.sum() if name != "reverse" else np.nan,
                )
            )
            if name == "side" and policy == "standard":
                idx = on & test.breach.eq(1)
                loss = (test.side - test.upper) ** 2
                blocks.append(
                    weekly(test.index, ((0.25 - loss) * idx).to_numpy(), idx.to_numpy(float))
                )


def summarize(rows, fields):
    d = pd.DataFrame(rows)
    frames = []
    for keys in (["pair", "year"], ["pair"], ["year"], []):
        cols = ["h", *fields, *keys]
        stats = d.groupby(cols, as_index=False).sum(numeric_only=True, min_count=1)
        for name in {"pair", "year"} - set(keys):
            stats[name] = "all"
        frames.append(stats)
    return pd.concat(frames, ignore_index=True)


def sample(f):
    d = f.loc[f.evaluation].tail(120)
    keep = ["standard", "expanded", "blend", "event"]
    if "side" in d:
        d = d.copy()
        d[["lower", "inside", "higher"]] = br.forecast_parts(d.b_blend.to_numpy(), d.side.to_numpy())
        keep += ["b_standard", "b_expanded", "lower", "inside", "higher", "side", "upper", "breach"]
    return dict(
        times=[int(t.timestamp()) for t in d.index], **d[keep].round(7).to_dict(orient="list")
    )


def score():
    alerts_rows, side_rows, gains = [], [], []
    examples = {}
    for h in pulse.STEPS:
        blocks = {"event": []}
        if h in range_trial.FRAMES:
            blocks.update(breach=[], direction=[])
        examples[h] = {}
        for year in YEARS:
            data = pd.read_parquet(CACHE / f"{h}-{year}.parquet")
            for i, pair in enumerate(PAIRS):
                f = data.loc[data.coin == i]
                key = dict(h=h, pair=pair, year=str(year))
                alerts(f, "event", "surge", "", NAMES, key, alerts_rows, blocks["event"])
                if "breach" in blocks:
                    alerts(f, "breach", "breakout", "b_", BREAK, key, alerts_rows, blocks["breach"])
                    directions(f.loc[f.evaluation], key, side_rows, blocks["direction"])
                if year == YEARS[-1]:
                    examples[h][pair] = sample(f)
        gains.extend(dict(h=h, target=k, **paired(v)) for k, v in blocks.items())
        print(h, flush=True)
    a = summarize(alerts_rows, ["target", "model", "policy"])
    a["false_alerts"] = a.alerts - a.hits
    a["recall"] = a.hits / a.events
    a["precision"] = a.hits / a.alerts
    a["coverage"] = a.alerts / a.n
    a["brier"] = a.pop("sse") / a.n
    d = summarize(side_rows, ["model", "policy"])
    d["accuracy"] = d.correct / d.outside
    d["joint_hit_rate"] = d.correct / d.issued
    d["brier"] = d.pop("sse") / d.outside
    for label in ("event", "breach"):
        old = pd.read_csv(f"results/magnitude/{label}_alerts.csv")
        keys = ["pair", "h", "model", "policy"]
        check = old.loc[old.policy != "p975"].merge(
            a.loc[(a.year == "all") & (a.target == label)], on=keys, how="left", validate="1:1"
        )
        for name in ("alerts", "hits"):
            np.testing.assert_allclose(check[name + "_x"], check[name + "_y"], atol=1e-6)
    for name, frame in [("alerts", a), ("direction", d), ("paired", pd.DataFrame(gains))]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    ui = a.loc[(a.year == "all") & (a.model.isin(["surge", "breakout", "boost", "blend"]))]
    summary = dict(
        alerts=json.loads(ui.to_json(orient="records")),
        direction=json.loads(d.loc[d.year == "all"].to_json(orient="records")),
        examples=examples,
    )
    Path("src/wintrader/web/static/studio.breakout.json").write_text(
        json.dumps(summary, allow_nan=False, separators=(",", ":")), encoding="utf8"
    )


if __name__ == "__main__":
    score()
