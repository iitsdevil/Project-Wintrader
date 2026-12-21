"""One warning per interval with two independently checked false-alarm limits."""

import numpy as np
import pandas as pd
from checkpoint_rules import NEVER
from downside_inputs import STAGES

MINUTE_RULES = (
    "down_origin",
    "down_minutes",
    "two_coin",
    "confidence",
    "jup_flow",
    "combined",
    "confidence_daily",
)
EARLY_RULES = ("plus45", "plus90", "both", "all_stages", "daily")


def strengths(d, name):
    """At each checkpoint compute a priority only from observations available then."""
    if name not in (*MINUTE_RULES, *EARLY_RULES):
        raise ValueError("Unknown policy")
    combined = name == "combined" or name in EARLY_RULES
    scale = 1 - 0.25 * d.flow if combined or name == "jup_flow" else 1.0
    allowed = {
        "plus45": (45,),
        "plus90": (90,),
        "both": (45, 90),
        "all_stages": (15, 30, 45, 90),
        "daily": (15, 30, 45, 90),
    }.get(name, ())
    score = np.zeros((len(d), len(STAGES)))
    for k, s in enumerate(STAGES):
        if s and name == "down_origin":
            break
        if s % 60:
            if s not in allowed:
                continue
            # Require the local asset and at least one peer to be in their downside tails.
            fall = -d[f"move{s}"]
            floor = 0.001 * np.sqrt(s / 30)
            value = (fall / floor) * scale
            ok = d[f"ok{s}"] & d[f"confirm{s}"] & (fall >= floor)
            score[:, k] = np.where(ok, value, 0)
        else:
            value = 2 * d[f"risk{s}"] / d.anchor * scale
            if s:
                if combined or name == "two_coin":
                    value = value * (1 + 0.35 * d[f"confirm{s}"])
                value = value.where(d[f"ok{s}"], 0.0)
            score[:, k] = value
    return score


def allocate(index, event, drop, refs, scores, confidence=False, daily=False):
    """Track credits separately per comparator for quiet and non-drop closes.

    A prospective call reserves against references still silent at that stage.
    The next interval cannot spend an outcome that has just closed.
    """
    n = len(index)
    if not index.to_series().diff().iloc[1:].ge(pd.Timedelta(minutes=15)).all():
        raise ValueError("Overlapping origins")
    if (
        refs.ndim != 2
        or refs.shape[0] != n
        or not refs.shape[1]
        or not np.isin(refs, [*STAGES, NEVER]).all()
    ):
        raise ValueError("Invalid references")
    if scores.shape != (n, len(STAGES)) or not np.isfinite(scores).all():
        raise ValueError("Invalid checkpoint scores")
    if any(a.shape != (n,) or a.dtype != bool for a in (event, drop)) or (drop & ~event).any():
        raise ValueError("Invalid labels")
    sent = np.full(n, NEVER, dtype=np.int16)
    raw = sent.copy()
    balance = np.zeros((2, refs.shape[1]), dtype=np.int64)
    reserve = np.zeros_like(refs, dtype=bool)
    day = index.normalize().to_numpy()
    first = 0
    for i in range(n):
        if daily and i and day[i] != day[i - 1]:
            balance.fill(0)
            first = i
        j = i - 2
        if j >= first:
            balance += reserve[j]
            if not drop[j]:
                difference = (refs[j] != NEVER).astype(int) - int(sent[j] != NEVER)
                balance[1] += difference
                if not event[j]:
                    balance[0] += difference
        floor = 1.0
        if confidence:
            # Preserve scarce units for the strongest signals. Never bypass the hard cap.
            floor = 1.12 - 0.40 * min(1.0, balance.min() / 24)
        for k, sec in enumerate(STAGES):
            if scores[i, k] <= floor:
                continue
            due = refs[i] > sec
            if confidence and due.any() and balance[:, due].min() == 1 and scores[i, k] < 1.35:
                continue
            if raw[i] == NEVER:
                raw[i] = sec
            if (balance >= due).all():
                balance -= due
                reserve[i] = due
                sent[i] = sec
                break
    for false in (~event, ~drop):
        delta = ((sent != NEVER)[:, None].astype(int) - (refs != NEVER)) * false[:, None]
        if (delta.cumsum(axis=0) > 0).any():
            raise ValueError("Cumulative false alarms exceeded")
        if daily and (pd.DataFrame(delta).groupby(day).cumsum() > 0).any().any():
            raise ValueError("Daily false alarms exceeded")
    return sent, raw
