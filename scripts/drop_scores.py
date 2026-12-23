"""Matched scores for the drop replay and retrospective shadow diagnostics."""

import numpy as np
import pandas as pd
from breakout_scores import paired, weekly
from drop_replay import NEW, OUT, PAIRS, TIERS, WATCH, WORK, YEARS

from wintrader.focus_review import constrained

EXTRAS = (*WATCH, "daily")


def daily_control(frame):
    """The same consensus signals with no borrowing from earlier UTC dates."""
    frame = frame.copy()
    frame["daily_raw_watch"] = frame.consensus_raw_watch
    accepted = np.zeros(len(frame), dtype=bool)
    for _, pos in frame.groupby(["pair", frame.index.normalize()]).indices.items():
        part = frame.iloc[pos]
        y = part.event.to_numpy()
        base = part[["range_standard", "range_watch"]].to_numpy()
        raw = part[["range_standard", "consensus_raw_watch"]].to_numpy()
        safe = constrained(part.index, y, base, raw)
        np.testing.assert_array_equal(base[:, 0], safe[:, 0])
        if (safe[y == 0, 1].cumsum() > base[y == 0, 1].cumsum()).any():
            raise ValueError("Daily budget exceeded")
        accepted[pos] = safe[:, 1]
    frame["daily_watch"] = accepted
    frame["daily_early_watch"] = accepted & frame.smooth_raw_watch
    return frame


def scores(frame, year, baseline):
    counts = []
    blocks = {}
    for pair in PAIRS:
        d = frame.loc[frame.pair == pair]
        y = d.event.to_numpy(int)
        down = (d.future_return.round(12) <= -0.005).to_numpy(int)
        for tier in TIERS:
            base = d["range_" + tier].to_numpy(int)
            candidates = NEW + EXTRAS if tier == "watch" else NEW
            for name in [*baseline, *candidates]:
                for mode in ["capped", "proposal"] if name in candidates else ["reference"]:
                    key = name + ("_raw" if mode == "proposal" else "")
                    on = d[key + "_" + tier].to_numpy(int)
                    early = on
                    if name in candidates and mode == "capped":
                        early = d[name + "_early_" + tier].to_numpy(int)
                    delayed = on - early
                    counts.append(
                        dict(
                            year=str(year),
                            pair=pair,
                            tier=tier,
                            model=name,
                            mode=mode,
                            n=len(d),
                            events=y.sum(),
                            drops=down.sum(),
                            drop_hits=on @ down,
                            hits=on @ y,
                            false_alarms=on @ (1 - y),
                            recovered=(on * (1 - base)) @ y,
                            lost=(base * (1 - on)) @ y,
                            late_hits=(delayed @ y if mode != "proposal" else np.nan),
                            late_false=(delayed @ (1 - y) if mode != "proposal" else np.nan),
                        )
                    )
                    if mode == "capped":
                        for metric, num, den in [
                            ("recall", (on - base) * y, y),
                            ("drop_recall", (on - base) * down, down),
                            ("false_rate_reduction", (base - on) * (1 - y), 1 - y),
                        ]:
                            blocks.setdefault((tier, name, metric), []).append(
                                weekly(d.index, num, den)
                            )
    return pd.DataFrame(counts), blocks


def save(counts, path):
    keys = ["year", "pair", "tier", "model", "mode"]

    def pool(f):
        return f.groupby(keys, as_index=False).sum(min_count=1)

    years = pd.concat([counts, pool(counts.assign(pair="all"))])
    d = pd.concat([years, pool(years.assign(year="all"))]).sort_values(keys)
    d["missed"] = d.events - d.hits
    d["drop_misses"] = d.drops - d.drop_hits
    d["accuracy"] = 1 - (d.missed + d.false_alarms) / d.n
    d["precision"] = d.hits / (d.hits + d.false_alarms)
    d["recall"] = d.hits / d.events
    d["downside_recall"] = d.drop_hits / d.drops
    d["false_rate"] = d.false_alarms / (d.n - d.events)
    d.to_csv(path, index=False, float_format="%.10g")
    print(
        d.loc[
            (d.year == "all") & (d.pair == "all"),
            [
                "tier",
                "model",
                "mode",
                "hits",
                "drop_hits",
                "false_alarms",
                "recovered",
                "lost",
                "late_hits",
            ],
        ].to_string(index=False)
    )


def paired_drops(frame, year):
    """One observation per shared BTC and SOL drop. Include all quiet-day regressions."""
    a, b = [frame.loc[frame.pair == p] for p in ("BTCUSDT", "SOLUSDT")]
    pd.testing.assert_index_equal(a.index, b.index)
    joint = (a.future_return.round(12) <= -0.005) & (b.future_return.round(12) <= -0.005)
    daily = frame.loc[frame.event == 0].groupby(frame.index[frame.event == 0].normalize())
    for model in ("previous", "focus", "range", *NEW, *EXTRAS):
        flag = model + "_watch"
        hits = a.loc[joint, flag].astype(int) + b.loc[joint, flag].astype(int)
        delta = daily[flag].sum() - daily["range_watch"].sum()
        yield dict(
            year=str(year),
            model=model,
            shared_drops=len(hits),
            both=int(hits.eq(2).sum()),
            one=int(hits.eq(1).sum()),
            neither=int(hits.eq(0).sum()),
            days=len(delta),
            more_false_days=int((delta > 0).sum()),
            fewer_false_days=int((delta < 0).sum()),
        )


def main():
    frames = []
    shared = []
    combined = {}
    for year in YEARS:
        frame = daily_control(pd.read_parquet(WORK / f"{year}.parquet"))
        shared.extend(paired_drops(frame, year))
        counts, blocks = scores(frame, year, ["previous", "focus", "range"])
        frames.append(counts)
        for k, v in blocks.items():
            combined.setdefault(k, []).extend(v)
    save(pd.concat(frames), OUT / "historical.csv")
    by_year = pd.DataFrame(shared)
    all_years = by_year.assign(year="all").groupby(["year", "model"], as_index=False).sum()
    pd.concat([by_year, all_years]).to_csv(OUT / "shared_drops.csv", index=False)
    pd.DataFrame(
        [dict(tier=t, model=m, metric=k, **paired(v)) for (t, m, k), v in combined.items()]
    ).to_csv(OUT / "weekly.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
