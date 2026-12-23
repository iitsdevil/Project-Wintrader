"""Compare matched decisions, ranking diagnostics and paired weekly outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
from breakout_scores import paired, weekly
from focus15_checkpoint import selective
from focus15_review import NEW, PAIRS, TIERS, WORK, YEARS
from magnitude_scores import NAMES

from wintrader.focus_review import false_limit

OUT = Path("results/focus15-review")
OLD = [*NAMES, "boost", "blend", "tree", "focus"]


def matched(p, y, count):
    """Hindsight ROC point only. Fractional allocation if a tie straddles the limit."""
    threshold = false_limit(p, y, count)
    quiet = p[y == 0]
    remaining = count - (quiet > threshold).sum()
    weights = (p > threshold).astype(float)
    if remaining:
        weights[p == threshold] = remaining / (quiet == threshold).sum()
    np.testing.assert_allclose(weights[y == 0].sum(), count)
    return weights


def compare():
    rows = []
    blocks = {}
    for year in YEARS:
        table = pd.read_parquet(WORK / f"{year}.parquet")
        for i, pair in enumerate(PAIRS):
            d = table.loc[table.coin == i].copy()
            selective(d)
            y = d.event.to_numpy(int)
            for tier in TIERS:
                base = d["focus_" + tier].to_numpy(int)
                budget = int(base[y == 0].sum())

                low = (d.focus < 0.1).to_numpy()

                def record(
                    model, policy, on, year=year, pair=pair, tier=tier, y=y, base=base, low=low
                ):
                    rows.append(
                        dict(
                            year=str(year),
                            pair=pair,
                            tier=tier,
                            model=model,
                            policy=policy,
                            n=len(y),
                            events=y.sum(),
                            hits=on[y == 1].sum(),
                            false=on[y == 0].sum(),
                            recovered=(on * (1 - base) * y).sum(),
                            lost=((1 - on) * base * y).sum(),
                            low_n=low.sum(),
                            low_events=y[low].sum(),
                            low_hits=on[low & (y == 1)].sum(),
                            low_false=on[low & (y == 0)].sum(),
                        )
                    )

                for name in [*OLD, *NEW]:
                    record(name, "hindsight", matched(d[name].to_numpy(), y, budget))
                for name in OLD if tier == "standard" else ["blend", "focus"]:
                    record(name, "baseline", d[name + "_" + tier].to_numpy(int))
                record("quiet", "baseline", np.zeros_like(y))
                record("broad", "early_only", d["early_" + tier].to_numpy(int))
                record("selective", "early_only", d["selective_early_" + tier].to_numpy(int))
                for name in ("focus", *NEW, "combined", "selective"):
                    rules = [("feedback", "_feedback")]
                    if name in ("combined", "selective"):
                        rules = [("checkpoint", "_check")]
                    if name in NEW:
                        rules.extend([("raw", ""), ("capped", "_cap")])
                    for rule, suffix in rules:
                        on = d[name + suffix + "_" + tier].to_numpy(int)
                        model = "broad" if name == "combined" else name
                        record(model, rule, on)
                        for metric, numer, denom in [
                            ("recall", (on - base) * y, y),
                            ("fpr_reduction", (base - on) * (1 - y), 1 - y),
                        ]:
                            key = (tier, model, rule, metric)
                            blocks.setdefault(key, []).append(weekly(d.index, numer, denom))
    fields = ["year", "pair", "tier", "model", "policy"]
    df = pd.DataFrame(rows)
    total = df.assign(pair="all").groupby(fields, as_index=False).sum()
    merged = pd.concat([df, total])
    both = merged.assign(year="all").groupby(fields, as_index=False).sum()
    scores = pd.concat([both, merged]).sort_values(fields)
    scores["missed"] = scores.events - scores.hits
    scores["recall"] = scores.hits / scores.events
    scores["precision"] = scores.hits / (scores.hits + scores.false)
    scores["fpr"] = scores.false / (scores.n - scores.events)
    scores["accuracy"] = 1 - (scores.missed + scores.false) / scores.n
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in ("policies", "hindsight", "checkpoint"):
        output = np.select(
            [scores.policy == "hindsight", scores.policy.isin(["checkpoint", "early_only"])],
            ["hindsight", "checkpoint"],
            default="policies",
        )
        part = scores.loc[output == mode]
        part.to_csv(OUT / f"{mode}.csv", index=False, float_format="%.10g")
    bounds = pd.DataFrame(
        [
            dict(tier=t, model=m, policy=p, metric=k, **paired(data))
            for (t, m, p, k), data in blocks.items()
        ]
    )
    bounds.to_csv(OUT / "weekly.csv", index=False, float_format="%.10g")
    print(
        both.loc[
            (both.pair == "all") & (both.policy != "hindsight"),
            ["tier", "model", "policy", "hits", "false", "recovered", "lost"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    compare()
