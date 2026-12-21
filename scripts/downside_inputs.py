"""Matched frozen references, subminute paths and quality-checked JUP liquidity."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from checkpoint_data import CACHE as PRIOR
from checkpoint_inputs import ro
from checkpoint_models import MIN, STEP
from checkpoint_rules import NEVER
from downside_data import CACHE, DAYS, PAIRS, SPAN, WINDOWS, origins
from variant_report import rows
from variant_trial import MODELS, REFS

ALL = REFS + MODELS
STAGES = (0, 15, 30, 45, 60, 90, 120, 180)
JUP = PAIRS[2]


def references(sample):
    if sample not in WINDOWS:
        return pd.read_parquet(PRIOR / f"{sample}-decisions.parquet"), None
    start, stop = WINDOWS[sample]
    with closing(sqlite3.connect(ro("variants"), uri=True)) as db:
        for name, source in (("shadow", "shadow"), ("synced", "sync")):
            db.execute(f"ATTACH DATABASE ? AS {name}", (ro(source),))
        db.execute("PRAGMA query_only=ON")
        if sample in ("seven", "followup"):
            d = pd.DataFrame([x for x in rows(db) if start <= x["origin"] < stop])
            if not d["mask"].eq(63).all():
                raise ValueError("Missing live check")
            d.index = pd.to_datetime(d.origin, unit="s", utc=True)
            d["future_return"] = d.close / d.price - 1
            for name in ALL:
                d[name] = pd.to_numeric(d[name]).fillna(NEVER).astype(int)
        else:
            d = pd.read_parquet(PRIOR / "recorded-decisions.parquet")
        source = pd.read_sql_query(
            """SELECT i.origin,i.pair,i.level,i.price,o.received,
            o.event observed,s.payload
            FROM synced.initial i JOIN synced.recheck r USING(origin,pair)
            JOIN shadow.outcomes o USING(origin,pair)
            JOIN shadow.signals s USING(origin,pair)
            WHERE i.origin>=? AND i.origin<? ORDER BY i.origin""",
            db,
            params=(start, stop),
        )
    if len(source) != 3 * len(origins(sample)) or (source.received >= source.origin + 1800).any():
        raise ValueError("Missing or delayed settlement")
    source.index = pd.to_datetime(source.origin, unit="s", utc=True)
    frames = []
    for p in PAIRS:
        part = d.loc[d.pair == p].copy()
        ref = source.loc[source.pair == p]
        expected = pd.to_datetime(origins(sample), unit="s", utc=True)
        if not ref.index.equals(part.index) or not ref.index.equals(expected):
            raise ValueError("Recorded time mismatch")
        np.testing.assert_array_equal(part.event, ref.observed)
        part["smooth_level"] = ref.level
        part["base"] = ref.price
        frames.append(part)
    jup = source.loc[source.pair == JUP]
    return pd.concat(frames), pd.DataFrame(jup.payload.map(json.loads).tolist(), index=jup.index)


def liquidity(m, index, stream=None):
    # Keep execution proxies and full book coverage separate. Do not forward fill gaps.
    vol = m.volume.rolling(5).sum().reindex(index)
    buy = m.buy.rolling(5).sum().reindex(index)
    active = m.quote.gt(0).rolling(5).sum().reindex(index)
    available = (active >= 2) & (vol > 0) & (m.quote.reindex(index) > 0)
    flow = (2 * buy / vol.clip(lower=1e-12) - 1).where(available, 0)
    quality = pd.Series(np.where(available, "taker_5m", "none"), index=index)
    if stream is not None:
        if not stream.index.equals(index):
            raise ValueError("Mismatched liquidity window")
        usable = stream.usable.eq(True)
        if usable.any():
            depth = stream.loc[usable, ["book", "near", "flow"]]
            if not (depth.abs() <= 1.000001).all().all():
                raise ValueError("Invalid book")
            flow.loc[usable] = (depth["book"] + depth.near + 2 * depth.flow) / 4
            quality.loc[usable] = "depth_and_trades"
    if not flow.between(-1.000001, 1.000001).all():
        raise ValueError("Invalid flow")
    return quality, flow


def seconds(p, tag, index):
    names = [tag] if tag in WINDOWS else [d.strftime("%Y-%m-%d") for d in DAYS if d.year == tag]
    bars = pd.concat([pd.read_parquet(CACHE / f"{p}-{name}.parquet") for name in names])
    expected = index.repeat(SPAN) + pd.to_timedelta(
        np.tile(np.arange(1, SPAN + 1), len(index)), unit="s"
    )
    if not bars.index.equals(expected):
        raise ValueError("Unexpected second timestamps")
    return {key: bars[key].to_numpy().reshape(-1, SPAN) for key in ("high", "low", "close")}


def path(m, index, bars=None):
    base = m.close.reindex(index).to_numpy()
    tail = m.close.pct_change(fill_method=None).abs().rolling(60).quantile(0.9).reindex(index)
    d = pd.DataFrame({"tail": tail, "price": base}, index=index)
    if bars is not None:
        for stage in (60, 120, 180):
            np.testing.assert_allclose(
                bars["close"][:, stage - 1],
                m.close.reindex(index + stage * pd.Timedelta(seconds=1)),
                rtol=0,
                atol=1e-10,
            )
        extent = np.maximum(bars["high"] / base[:, None] - 1, 1 - bars["low"] / base[:, None])
        crossed = extent.round(12) >= 0.005
        d["first_touch"] = np.where(crossed.any(1), crossed.argmax(1) + 1, NEVER)
    for s in STAGES[1:]:
        if s % 60:
            if bars is None:
                continue
            price = bars["close"][:, s - 1]
            margin = extent[:, :s].max(1)
        else:
            n = s // 60
            t = index + n * MIN
            high = m.high.rolling(n).max().reindex(t).to_numpy()
            low = m.low.rolling(n).min().reindex(t).to_numpy()
            price = m.close.reindex(t).to_numpy()
            margin = np.maximum(high / base - 1, 1 - low / base)
        d[f"move{s}"] = price / base - 1
        if not np.isfinite(margin).all():
            raise ValueError("Missing candle extremes")
        d[f"ok{s}"] = margin.round(12) < 0.005
        if bars is not None:
            np.testing.assert_array_equal(d[f"ok{s}"], d.first_touch > s)
    if not np.isfinite(d.to_numpy(dtype=float)).all():
        raise ValueError("Invalid price path")
    return d


def inputs(raw, minutes, stream, tag, subminute):
    is_recent = tag in WINDOWS
    year = 2026 if is_recent else tag
    original = None if is_recent else pd.read_parquet(f"reports/drop-review/{year}.parquet")
    limits = json.loads(Path(f"results/drop-review/limits-{year}.json").read_text())
    suffix = "followup" if tag == "followup" else ("recent" if is_recent else year)
    risks = {n: pd.read_parquet(CACHE / f"{suffix}-risk-{n}.parquet") for n in range(4)}
    index = raw.loc[raw.pair == PAIRS[0]].index
    frames = {}
    for p in PAIRS:
        d = raw.loc[raw.pair == p].copy()
        if not d.index.equals(index) or not index.is_unique:
            raise ValueError("Unmatched asset")
        # Remove any pre-existing model columns other than actual reference calls.
        keep = ["pair", "event", "future_return", *[k for k in ALL if k in d]]
        if is_recent:
            np.testing.assert_allclose(d.base, minutes[p].close.reindex(index), rtol=0, atol=1e-10)
            level = d.smooth_level
        else:
            level = original.loc[original.pair == p, "smooth_level"].reindex(index)
        d = d[keep].copy()
        d["anchor"] = np.sqrt(limits[p]["ranges"] * level)
        for n, x in risks.items():
            d[f"risk{n * 60}"] = x[p].reindex(index)
        if d.isna().any().any() or (d.anchor <= 0).any():
            raise ValueError("Incomplete frozen references")
        bars = seconds(p, tag, index) if subminute else None
        d = d.join(path(minutes[p], index, bars))
        actual = minutes[p].close.reindex(index + STEP).to_numpy() / d.price - 1
        np.testing.assert_allclose(actual, d.future_return, atol=1e-10)
        np.testing.assert_array_equal(actual.round(12).abs() >= 0.005, d.event)
        d["drop"] = actual.round(12) <= -0.005
        d["quality"] = "n/a"
        d["flow"] = 0.0
        if p == JUP:
            d["quality"], d["flow"] = liquidity(minutes[p], index, stream)
        frames[p] = d
    for s in STAGES[1:]:
        if not subminute and s % 60:
            continue
        votes = {p: d[f"move{s}"] < -d["tail"] * np.sqrt(s / 60) for p, d in frames.items()}
        count = sum(v.astype(int) for v in votes.values())
        for p, d in frames.items():
            d[f"confirm{s}"] = votes[p] & (count >= 2)
    return frames
