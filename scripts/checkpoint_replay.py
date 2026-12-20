"""Offline comparison of unique first warnings on matched quarters."""

from pathlib import Path

import numpy as np
import pandas as pd
from checkpoint_data import CACHE, PAIRS
from checkpoint_inputs import inputs
from checkpoint_models import load_minutes
from checkpoint_rules import BASE, FAST, NEVER, TIMES, guard, priority_scores, proposals

OUT = Path("results/checkpoints")


def replay(d, pair, sample, fold):
    refs = ["focus", "range", "sync"]
    candidates = list(BASE)
    if sample != "full":
        candidates.extend(FAST)
    if sample == "recorded":
        refs.append("pressure")
        candidates.append("depth")
    controls = d[refs].to_numpy(int)
    y = d.event.to_numpy(int)
    data = d[["event", "future_return", "range_standard", *refs]].copy()
    data["sync_initial"] = np.where(d.sync.eq(0), 0, NEVER)
    data["pair"] = pair
    data["fold"] = fold
    for name in candidates:
        raw = proposals(d, pair, name)
        score = priority_scores(d) if name.startswith("adaptive") else None
        if name.startswith("adaptive_shared"):
            unanimous = (controls == 0).all(axis=1)
            raw[unanimous, 0] = True
            score[unanimous, 0] = 2
        sent = guard(d.index, y, controls, raw, daily=name.endswith("daily"), priority=score)
        data[name] = sent
        data[name + "_raw"] = np.where(raw.any(axis=1), np.array(TIMES)[raw.argmax(axis=1)], NEVER)
        for sec in TIMES[1:]:
            if (sent == sec).any() and not d.loc[sent == sec, f"ok{sec}"].all():
                raise ValueError("Post-touch warning")
    return data


def counts(part, name, seconds):
    call = seconds != NEVER
    event = part.event.to_numpy(bool)
    caught = call & event
    false = call & ~event
    ref = part.sync.to_numpy() != NEVER
    alarm_delta = false.astype(int) - (ref & ~event)
    day = pd.Series(alarm_delta, index=part.index).groupby(part.index.normalize()).sum()
    stats = dict(
        method=name,
        n=len(event),
        moves=event.sum(),
        alerts=call.sum(),
        caught=caught.sum(),
        missed=(event & ~call).sum(),
        false=false.sum(),
        accuracy=(call == event).mean(),
        recall=caught.sum() / event.sum() if event.any() else None,
        precision=caught.sum() / call.sum() if call.any() else None,
        drop_hits=(caught & (part.future_return.to_numpy() < 0)).sum(),
        gained=(caught & ~ref).sum(),
        lost=(event & ref & ~call).sum(),
        more_false_days=(day > 0).sum(),
        less_false_days=(day < 0).sum(),
        omitted_standard=(part.range_standard.to_numpy(bool) & ~call).sum(),
    )
    for sec in TIMES:
        stats[f"caught_{sec}"] = (caught & (seconds == sec)).sum()
        stats[f"false_{sec}"] = (false & (seconds == sec)).sum()
    return stats


def weekly(frame, name):
    event = frame.event.astype(bool)
    diff = frame[name].ne(NEVER).astype(int) - frame.sync.ne(NEVER).astype(int)
    week = frame.index.normalize() - pd.to_timedelta(frame.index.day_of_week, unit="D")
    sums = (
        pd.DataFrame({"extra": diff * event, "moves": event.astype(int)}, index=frame.index)
        .groupby(week)
        .sum()
    )
    rng = np.random.default_rng(81)
    totals = sums.to_numpy()[rng.integers(len(sums), size=(10000, len(sums)))].sum(axis=1)
    dist = 100 * totals[:, 0] / np.maximum(1, totals[:, 1])
    return dict(
        method=name,
        weeks=len(sums),
        gain_pp=100 * sums.extra.sum() / sums.moves.sum(),
        lower99_pp=np.quantile(dist, 0.01),
    )


def save(path, rows):
    pd.DataFrame(rows).to_csv(OUT / path, index=False, float_format="%.7f", lineterminator="\n")


def report(parts, sample):
    frame = pd.concat(parts).sort_index(kind="stable")
    frame.to_parquet(CACHE / f"{sample}-decisions.parquet")
    methods = [
        k
        for k in frame
        if k not in ("fold", "pair", "event", "future_return", "range_standard")
        and not k.endswith("_raw")
    ]
    summaries = []
    for fold, s in [("all", frame), *frame.groupby("fold")]:
        if sample == "recorded" and fold != "all":
            continue
        for pair, t in [("all", s), *s.groupby("pair")]:
            for name in methods:
                r = counts(t, name, t[name].to_numpy())
                row = dict(fold=fold, pair=pair, **r)
                if name + "_raw" in frame:
                    raw = t[name + "_raw"].ne(NEVER)
                    row["raw_hits"] = (raw & t.event.eq(1)).sum()
                    row["raw_false"] = (raw & t.event.eq(0)).sum()
                    row["blocked"] = (raw & t[name].eq(NEVER)).sum()
                summaries.append(row)
    save(sample + ".csv", summaries)
    if sample == "full":
        save("weekly.csv", [weekly(frame, n) for n in BASE])
    if sample == "recorded":
        items = frame.reset_index(names="start_utc")
        items[methods] = items[methods].replace(NEVER, -1)
        save("recorded_calls.csv", items[["start_utc", "pair", "event", "future_return", *methods]])
    print(sample, len(frame), flush=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    m = load_minutes(False)
    parts = {"full": [], "sample": [], "recorded": []}
    for fold in ("recorded", 2025, 2026):
        frames, selected = inputs(load_minutes(True) if fold == "recorded" else m, fold)
        if fold == "recorded":
            fields = [
                "first_touch_within_30s",
                *[f"return_{s}" for s in TIMES[1:]],
                "future_return",
                "flow_available",
            ]
            series = pd.concat([d[fields].assign(pair=p) for p, d in frames.items()])
            save(
                "recorded_paths.csv", series.sort_index(kind="stable").reset_index(names="start_utc")
            )
        for pair in PAIRS:
            d = frames[pair]
            if fold != "recorded":
                parts["full"].append(replay(d, pair, "full", fold))
            label = "recorded" if fold == "recorded" else "sample"
            parts[label].append(replay(d.loc[selected], pair, label, fold))
        print("Scored", fold, flush=True)
    for name, rows in parts.items():
        report(rows, name)


if __name__ == "__main__":
    main()
