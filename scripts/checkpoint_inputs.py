"""Align immutable comparison rows with price paths. No writes to either trial."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from checkpoint_data import CACHE, DAYS, PAIRS, START, STOP
from checkpoint_models import HORIZONS, MIN, STEP
from checkpoint_rules import BTC, NEVER, depth_trigger
from sync_report import decisions


def ro(key):
    return Path(f"data/focus15-{key}.sqlite").resolve().as_uri() + "?mode=ro"


def recorded():
    with closing(sqlite3.connect(ro("sync"), uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS shadow", (ro("shadow"),))
        db.execute("PRAGMA query_only=ON")
        count, late = db.execute(
            """SELECT count(*), max(received-origin) FROM shadow.outcomes
               WHERE origin>=? AND origin<?""",
            (START, STOP),
        ).fetchone()
        if count != 120 or late >= 1800:
            raise ValueError("Cannot assume settlement before the two-slot credit release")
        calls = pd.DataFrame([r for r in decisions(db) if START <= r["origin"] < STOP])
        payloads = db.execute(
            """SELECT origin,payload FROM shadow.signals
            WHERE pair=? AND origin>=? AND origin<? ORDER BY origin""",
            (BTC, START, STOP),
        ).fetchall()
    if len(calls) != 120 or calls[["event", "checked", "late", "pressure_watch"]].isna().any().any():
        raise ValueError("Expected 40 settled shared origins")
    calls.index = pd.to_datetime(calls.origin, unit="s", utc=True)
    frames = {}
    for p in PAIRS:
        a = calls.loc[calls.pair == p]
        d = pd.DataFrame(index=a.index)
        for k in ("focus", "range", "pressure"):
            d[k] = np.where(a[k + "_watch"], 0, NEVER)
        d["sync"] = np.select([a.sync_watch.eq(1), a.late.eq(1)], [0, 60], default=NEVER)
        d["range_standard"] = a.range.astype(bool)
        d["smooth"] = a.early_proposed.astype(bool)
        d["risk"] = a.score
        d["level"] = a.level
        d["event"] = a.event.astype(int)
        d["future_return"] = a.close / a.price - 1
        d["base"] = a.price
        d["shock60"] = a.joint.astype(bool)
        d["flow_available"] = a.usable.astype(bool)
        frames[p] = d
    signal = pd.DataFrame(
        [json.loads(v) for _, v in payloads],
        index=pd.to_datetime([t for t, _ in payloads], unit="s", utc=True),
    )
    if not signal.index.equals(frames[BTC].index):
        raise ValueError("Mismatched book observations")
    return frames, signal


def historical(year):
    archived = pd.read_parquet(f"reports/drop-review/{year}.parquet")
    original = pd.read_parquet(f"reports/focus15-review/{year}.parquet", columns=["coin", "ranges"])
    frames = {}
    for p in PAIRS:
        a = archived.loc[archived.pair == p]
        d = a[["event", "future_return", "range_standard"]].copy()
        d["smooth"] = a.smooth_raw_watch
        d["risk"] = original.loc[original.coin == PAIRS.index(p), "ranges"]
        d["level"] = a.smooth_level
        for k in ("focus", "range"):
            d[k] = np.where(a[k + "_watch"], 0, NEVER)
        d["sync"] = np.select([a.consensus_early_watch, a.consensus_watch], [0, 60], default=NEVER)
        d["historical_ok"] = a.consensus_ok
        frames[p] = d
    return frames


def seconds(p, fold, index):
    dates = (
        ["recorded"]
        if fold == "recorded"
        else [day.strftime("%Y-%m-%d") for day in DAYS if day.year == fold]
    )
    raw = pd.concat([pd.read_parquet(CACHE / f"{p}-{d}.parquet") for d in dates])
    ends = index.repeat(30) + pd.to_timedelta(np.tile(np.arange(1, 31), len(index)), unit="s")
    if not raw.index.equals(ends):
        raise ValueError("Unexpected subminute coverage")
    return {key: raw[key].to_numpy().reshape(-1, 30) for key in ("close", "high", "low")}


def paths(minutes, frames, fold):
    index = frames[BTC].index
    selected = index if fold == "recorded" else index[index.normalize().isin(DAYS)]
    peer = []
    moves = {s: [] for s in (15, 30, 60)}
    for p, d in frames.items():
        if not index.equals(d.index) or not index.is_unique:
            raise ValueError("Unmatched origins")
        m = minutes[p]
        price = m.close.reindex(index)
        if "base" in d:
            np.testing.assert_array_equal(price, d.base)
        ret = m.close.reindex(index + STEP).to_numpy() / price - 1
        np.testing.assert_allclose(ret, d.future_return, atol=1e-10)
        np.testing.assert_array_equal(ret.round(12).abs() >= 0.005, d.event)
        tail = m.close.pct_change(fill_method=None).abs().rolling(60).quantile(0.90).reindex(index)
        if tail.isna().any():
            raise ValueError("Missing reference volatility")
        if p != BTC:
            peer.append(m.close.pct_change(3, fill_method=None).reindex(index))
        sec = seconds(p, fold, selected)
        first = m.reindex(selected + MIN)
        # A second without trades can carry the prior close until the first trade.
        opening = price.loc[selected].to_numpy()
        if fold == "recorded":
            excursion = np.maximum(
                sec["high"] / opening[:, None] - 1, 1 - sec["low"] / opening[:, None]
            )
            touched = np.round(excursion, 12) >= 0.005
            d["first_touch_within_30s"] = np.where(touched.any(1), 1 + touched.argmax(1), -1)
        if (sec["high"].max(1) > np.maximum(opening, first.high.to_numpy()) + 1e-10).any() or (
            sec["low"].min(1) < np.minimum(opening, first.low.to_numpy()) - 1e-10
        ).any():
            raise ValueError("Disagreement between second and minute extrema")
        for at in (15, 30, 60, 120, 180):
            use = selected if at < 60 else index
            base = price.loc[use].to_numpy()
            if at < 60:
                high = sec["high"][:, :at].max(1)
                low = sec["low"][:, :at].min(1)
                close = sec["close"][:, at - 1]
            else:
                n = at // 60
                check = use + n * MIN
                high = m.high.rolling(n).max().reindex(check).to_numpy()
                low = m.low.rolling(n).min().reindex(check).to_numpy()
                close = m.close.reindex(check).to_numpy()
            excursion = np.maximum(high / base - 1, 1 - low / base)
            if not np.isfinite(excursion).all():
                raise ValueError("Missing candle path")
            d.loc[use, f"ok{at}"] = np.round(excursion, 12) < 0.005
            if fold == "recorded":
                d[f"return_{at}"] = close / base - 1
            d.loc[use, f"abs{at}"] = np.abs(close / base - 1)
            if at <= 60:
                size = close / base - 1
                level = tail.loc[use].to_numpy(dtype="float32").astype(float) * np.sqrt(at / 60)
                moves[at].append(np.where(size > level, 1, np.where(size < -level, -1, 0)))
    for at, values in moves.items():
        use = selected if at < 60 else index
        shock = abs(np.sum(values, axis=0)) == len(PAIRS)
        for d in frames.values():
            if at == 60:
                if "shock60" in d:
                    np.testing.assert_array_equal(d.shock60, shock)
                else:
                    np.testing.assert_array_equal(d.historical_ok, shock & d.ok60.to_numpy(bool))
            d.loc[use, f"shock{at}"] = shock
    return sum(peer), selected


def add_predictions(d, p, fold):
    year = 2026 if fold == "recorded" else fold
    standard = json.loads(Path(f"results/drop-review/limits-{year}.json").read_text())[p]["ranges"]
    if d[["risk", "level"]].isna().any().any():
        raise ValueError("Missing decision scores")
    np.testing.assert_array_equal(d.smooth, d.range_standard | (d.risk > d.level))
    d["anchor"] = np.sqrt(standard * d.level)
    for name, kind in (("pool", "pool"), ("own", p[:3].lower())):
        if name == "own" and p == PAIRS[1]:
            continue
        for delay in HORIZONS:
            x = pd.read_parquet(CACHE / f"{fold}-{p}-{delay}-{kind}.parquet").reindex(d.index)
            if x.isna().any().any():
                raise ValueError("Incomplete model predictions")
            d[f"{name}{delay}"] = x.score
            for col in ("p83", "p86", "p90"):
                d[f"{name}{delay}_{col}"] = x.score > x[col]


def inputs(minutes, fold):
    live = fold == "recorded"
    frames, signal = recorded() if live else (historical(fold), None)
    peer, selected = paths(minutes, frames, fold)
    if live:
        frames[BTC]["depth"] = depth_trigger(signal, peer)
    for p, d in frames.items():
        add_predictions(d, p, fold)
    return frames, selected
