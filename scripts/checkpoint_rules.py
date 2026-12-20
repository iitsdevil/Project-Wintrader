"""Offline proposals and per-reference false-count limits for 15m forecasts."""

import numpy as np
import pandas as pd

TIMES = (0, 15, 30, 60, 120, 180)
NEVER = 999
BASE = ("minute2", "minute3", "delayed", "btc", "jup", "specialists")
BASE += ("reserve", "adaptive", "adaptive_daily", "adaptive_shared", "adaptive_shared_daily")
FAST = ("early15", "early30", "early_both", "layered", "daily", "adaptive_fast")
BTC = "BTCUSDT"
JUP = "JUPUSDT"


def guard(index, event, refs, proposals, daily=False, priority=None):
    """Issue at first affordable qualifying time. Reserve until two slots later.

    Each reference is the second at which a watch became observable, or NEVER.
    A later baseline call cannot subsidize an earlier proposal in the same slot.
    """
    n = len(index)
    if not index.to_series().diff().iloc[1:].ge(pd.Timedelta(minutes=15)).all():
        raise ValueError("Overlapping origins")
    if (
        refs.ndim != 2
        or refs.shape[0] != n
        or not refs.shape[1]
        or not np.isin(refs, [0, 60, NEVER]).all()
    ):
        raise ValueError("Invalid reference time")
    if event.shape != (n,) or not np.isin(event, [0, 1]).all():
        raise ValueError("Invalid outcomes")
    if proposals.shape != (n, len(TIMES)) or proposals.dtype != bool:
        raise ValueError("Invalid proposals")
    if priority is not None and (
        priority.shape != proposals.shape or not np.isfinite(priority).all()
    ):
        raise ValueError("Invalid priorities")
    # An earlier charge is returned on settlement, then replaced by actual false counts.
    sent = np.full(n, NEVER, dtype=np.int16)
    balance = np.zeros(refs.shape[1], dtype=int)
    reserve = np.zeros_like(refs, dtype=int)
    day = index.normalize().to_numpy()
    first = 0
    for i in range(n):
        if daily and i and day[i] != day[i - 1]:
            balance.fill(0)
            first = i
        j = i - 2
        if j >= first:
            balance += reserve[j]
            if not event[j]:
                balance += (refs[j] != NEVER).astype(int) - int(sent[j] != NEVER)
        if priority is not None:
            level = 1.10 - 0.35 * min(1, balance.min() / 24)
        for k, sec in enumerate(TIMES):
            if not proposals[i, k]:
                continue
            if priority is not None and priority[i, k] <= level:
                continue
            due = refs[i] > sec
            if (balance >= due).all():
                balance -= due
                reserve[i] = due
                sent[i] = sec
                break
    delta = ((sent != NEVER)[:, None].astype(int) - (refs != NEVER)) * (event == 0)[:, None]
    if (delta.cumsum(axis=0) > 0).any():
        raise ValueError("Cumulative false alarms exceeded a reference")
    if daily and (pd.DataFrame(delta).groupby(day).cumsum() > 0).any().any():
        raise ValueError("Daily limit exceeded")
    return sent


def depth_trigger(signal, peer):
    """Require usable snapshots, reduced total depth and aligned aggressive trades."""
    liquid = signal.bid20 + signal.ask20
    prior = liquid.where(signal.usable).shift().rolling(8, min_periods=4).median()
    book = (signal.book + signal.near) * 0.5
    return (
        signal.usable
        & (liquid < prior)
        & (book * signal.flow > 0.03)
        & (peer * signal.flow > 0)
        & (signal.flow.abs() > 0.25)
    )


def priority_scores(d):
    score = np.ones((len(d), len(TIMES))) * 2
    score[:, 0] = np.where(d.range_standard, 2, d.risk / d.anchor)
    for k, delay in ((4, 2), (5, 3)):
        score[:, k] = d[f"pool{delay}"] / d.anchor
    return score


def proposals(d, pair, name):
    """Only column k may depend on observations through TIMES[k]."""
    if name not in (*BASE, *FAST, "depth"):
        raise ValueError("Unknown candidate")
    out = np.zeros((len(d), len(TIMES)), dtype=bool)
    if name == "reserve" or name.startswith("adaptive"):
        out[:, 3] = d.shock60 & d.ok60 & (d.abs60 >= 0.0015)
        if name == "reserve":
            out[:, 0] = d.smooth
            out[:, 4] = d.ok120 & (d.abs120 >= 0.0035)
            out[:, 5] = d.ok180 & (d.abs180 >= 0.0035)
        else:
            out[:, 0] = True
            out[:, 4] = d.ok120
            out[:, 5] = d.ok180
            out &= priority_scores(d) > 0.75
            if name == "adaptive_fast":
                for i, s in enumerate((15, 30), start=1):
                    out[:, i] = d[f"shock{s}"] & d[f"ok{s}"] & (d[f"abs{s}"] >= 0.001)
        return out
    specialist = (name == "btc" and pair == BTC) or (name == "jup" and pair == JUP)
    multi = name in ("specialists", "layered", "daily", "depth")
    learned = name in ("minute2", "minute3", "delayed") or specialist or multi
    use_own = specialist or (multi and pair in (BTC, JUP))
    key = "own" if use_own else "pool"
    if learned:
        out[:, 0] = d.range_standard | d[key + "0_p90"]
    else:
        out[:, 0] = d.smooth
    if name == "depth" and pair == BTC:
        out[:, 0] |= d.depth
    for i, sec in enumerate((15, 30), start=1):
        if name in ("early" + str(sec), "early_both", "layered", "daily", "depth"):
            out[:, i] = d[f"shock{sec}"] & d[f"ok{sec}"]
    out[:, 3] = d.shock60 & d.ok60
    if learned:
        for k, delay in enumerate((2, 3), start=4):
            single = name in ("minute2", "minute3")
            if single and name != "minute" + str(delay):
                continue
            rank = "p83" if single else ("p90" if delay == 2 else "p86")
            out[:, k] = d[key + str(delay) + "_" + rank] & d[f"ok{60 * delay}"]
    return out
