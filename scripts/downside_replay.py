"""Compare the same quarter-hour closes. References keep their actual issue stages."""

import argparse

import numpy as np
import pandas as pd
from checkpoint_models import load_minutes
from checkpoint_rules import NEVER
from downside_data import CACHE, OUT, WINDOWS
from downside_inputs import ALL, STAGES, inputs, references
from downside_models import predict_followup, recent
from downside_rules import EARLY_RULES, MINUTE_RULES, allocate, strengths


def replay(d, tag, subminute):
    refs = [k for k in ALL if k in d]
    out = d[["pair", "price", "event", "future_return", "drop", "quality", *refs]].copy()
    out["fold"] = tag
    if subminute:
        out["first_touch"] = d.first_touch
    comparisons = d[refs].to_numpy(int)
    candidates = MINUTE_RULES + EARLY_RULES if subminute else MINUTE_RULES
    for name in candidates:
        scores = strengths(d, name)
        dynamic = name in ("confidence", "confidence_daily", "combined", *EARLY_RULES)
        calls, raw = allocate(
            d.index,
            d.event.to_numpy(bool),
            d["drop"].to_numpy(bool),
            comparisons,
            scores,
            dynamic,
            daily=name in ("daily", "confidence_daily"),
        )
        out[name] = calls
        out[name + "_raw"] = raw
        for sec in STAGES[1:]:
            if (calls == sec).any() and not d.loc[calls == sec, f"ok{sec}"].all():
                raise ValueError("Warning after boundary")
    return out


def ratio(a, b):
    return a / b if b else None


def counts(d, name):
    bear = d["drop"].to_numpy(bool)
    event = d.event.to_numpy(bool)
    flags = d[name].to_numpy()
    call = flags != NEVER
    caught = call & bear
    ref = d.adaptive.to_numpy() != NEVER
    quiet = call & ~event
    opposite = call & ~bear & event
    days = (
        pd.Series(quiet.astype(int) - (ref & ~event), index=d.index)
        .groupby(d.index.normalize())
        .sum()
    )
    result = dict(
        method=name,
        n=len(d),
        drops=bear.sum(),
        drop_hits=caught.sum(),
        missed_drops=(bear & ~call).sum(),
        quiet_false=quiet.sum(),
        rallies_flagged=opposite.sum(),
        non_drop_alerts=(call & ~bear).sum(),
        movement_hits=(call & event).sum(),
        movement_misses=(~call & event).sum(),
        drop_recall=ratio(caught.sum(), bear.sum()),
        drop_precision=ratio(caught.sum(), call.sum()),
        movement_accuracy=(call == event).mean(),
        drop_accuracy=(call == bear).mean(),
        gained=(caught & ~ref).sum(),
        lost=(bear & ref & ~call).sum(),
        more_quiet_days=(days > 0).sum(),
        fewer_quiet_days=(days < 0).sum(),
    )
    if name + "_raw" in d:
        raw = d[name + "_raw"].to_numpy() != NEVER
        result.update(
            raw_hits=(raw & bear).sum(),
            raw_quiet=(raw & ~event).sum(),
            raw_non_drop=(raw & ~bear).sum(),
            blocked=(raw & ~call).sum(),
        )
    for sec in STAGES:
        result[f"hit_{sec}"] = (caught & (flags == sec)).sum()
        result[f"quiet_false_{sec}"] = (quiet & (flags == sec)).sum()
    if "first_touch" in d:
        result["later_hits_surviving_3s"] = (
            caught & (flags > 0) & (d.first_touch.to_numpy() > flags + 3)
        ).sum()
    return result


def weekly(frame, name):
    week = frame.index.normalize() - pd.to_timedelta(frame.index.day_of_week, unit="D")
    hit = frame[name].ne(NEVER).astype(int) - frame.adaptive.ne(NEVER).astype(int)
    sums = pd.DataFrame(dict(delta=hit * frame["drop"], events=frame["drop"])).groupby(week).sum()
    rng = np.random.default_rng(310)
    boot = sums.to_numpy()[rng.integers(len(sums), size=(10000, len(sums)))].sum(axis=1)
    return dict(
        method=name,
        weeks=len(sums),
        gain_pp=100 * sums.delta.sum() / sums.events.sum(),
        lower99_pp=np.quantile(100 * boot[:, 0] / np.maximum(1, boot[:, 1]), 0.01),
    )


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n", float_format="%.8f")


def report(frame, key):
    frame = frame.sort_index(kind="stable")
    frame.to_parquet(CACHE / f"{key}-decisions.parquet")
    methods = [k for k in (*ALL, *MINUTE_RULES, *EARLY_RULES) if k in frame]
    metrics = []
    for fold, d in [("all", frame), *frame.groupby("fold")]:
        if key in WINDOWS and fold != "all":
            continue
        for p, subset in [("all", d), *d.groupby("pair")]:
            for name in methods:
                metrics.append(dict(fold=fold, pair=p, **counts(subset, name)))
    save(key, pd.DataFrame(metrics))
    if key == "full":
        save("weekly", pd.DataFrame([weekly(frame, n) for n in MINUTE_RULES]))
    if key in WINDOWS:
        raw = [k for k in frame if k.endswith("_raw")]
        columns = ["pair", "price", "future_return", "drop", "first_touch", "quality", *methods, *raw]
        audit = frame[columns].copy()
        stages = ["first_touch", *methods, *raw]
        audit[stages] = audit[stages].replace(NEVER, -1)
        save(key + "_calls", audit.reset_index(names="start_utc"))
    print(key, len(frame), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    quality = []
    samples = ("followup",) if args.followup else ("seven", "four", "sample", "full")
    for key in samples:
        historical = key not in WINDOWS
        minutes = load_minutes(False) if historical else recent(args.followup)
        if args.followup:
            predict_followup(minutes)
        raw, signal = references(key)
        pieces = []
        for tag in [2025, 2026] if historical else [key]:
            selected = raw.loc[raw.fold == tag] if historical else raw
            frames = inputs(selected, minutes, signal, tag, key != "full")
            for p, d in frames.items():
                pieces.append(replay(d, tag, key != "full"))
                if p == "JUPUSDT":
                    for level, part in d.groupby("quality"):
                        quality.append(
                            dict(
                                sample=key,
                                fold=tag,
                                source=level,
                                n=len(part),
                                drops=part["drop"].sum(),
                            )
                        )
        report(pd.concat(pieces), key)
    save("followup_jup" if args.followup else "jup_coverage", pd.DataFrame(quality))


if __name__ == "__main__":
    main()
