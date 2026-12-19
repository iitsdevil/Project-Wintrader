"""Offline Studio replay. Run from the desktop checkout with PYTHONPATH=src."""

from pathlib import Path

import numpy as np
import pandas as pd

from wintrader import moves, pulse, range_trial

START = pd.Timestamp("2024-07-01", tz="UTC")
STOP = pd.Timestamp("2026-02-14", tz="UTC")
PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")
ROOT = Path("data/minutes")
OUTPUT = Path("results/studio_history")


def load_minutes(pair):
    months = pd.date_range("2024-01-01", "2026-01-01", freq="MS", tz="UTC")
    days = pd.date_range(STOP.replace(day=1), STOP, inclusive="left")
    parts = []
    for start in [*months, *days]:
        monthly = start < days[0]
        end = start + (pd.offsets.MonthBegin() if monthly else pd.Timedelta(days=1))
        key = start.strftime("%Y-%m" if monthly else "%Y-%m-%d")
        f = ROOT / f"{pair}-1m-{key}.zip"
        if end > STOP or f.is_symlink() or not f.is_file():
            raise ValueError(f"Missing or ineligible archive: {f}")
        data = pd.read_csv(f, header=None, usecols=[0, 2, 3, 4, 5])
        data.index = pd.to_datetime(data.pop(0), unit="us" if start.year >= 2025 else "ms", utc=True)
        data.columns = ["high", "low", "close", "volume"]
        if (
            data.empty
            or not data.index.is_monotonic_increasing
            or not data.index.is_unique
            or not data.index.floor("min").equals(data.index)
            or data.index.min() < start
            or data.index.max() >= end
            or not np.isfinite(data.values).all()
            or (data.low <= 0).any()
            or (data.volume < 0).any()
            or not data.close.between(data.low, data.high).all()
        ):
            raise ValueError(f"Invalid minute data: {f}")
        parts.append(data)
    return pd.concat(parts)


def aggregate(raw, seconds):
    step = pd.Timedelta(seconds=seconds)
    if seconds == 60:
        return raw.asfreq("min").shift(freq=step)
    grouped = raw.resample(step)
    bars = grouped.agg({"high": "max", "low": "min", "close": "last", "volume": "sum"})
    return bars.where(grouped.size().eq(seconds // 60), axis=0).shift(freq=step)


def bounds(bars):
    """The error at origin t-1 becomes known at t, before the new forecast."""
    c = bars.close
    r = c.pct_change(fill_method=None)
    scale = (sum(r.abs().rolling(n).mean() for n in (8, 48, 192)) / 3).clip(lower=1e-8)
    z = (r / scale.shift()).rolling(529)
    low = c * (1 + (scale * z.quantile(0.1)).clip(lower=-0.999999))
    high = c * (1 + scale * z.quantile(0.9))
    width = high - low
    out = pd.DataFrame(dict(low=low, high=high))
    for key, b, q in (("v2_low", low, 0.1), ("v2_high", high, 0.9)):
        errors = ((c.shift(-1) - b) / width.where(width > 0)).dropna()
        # Drop incomplete observations before counting the last 240 settled errors.
        correction = errors.rolling(240, min_periods=60).quantile(q).clip(-0.2, 0.2)
        out[key] = b + width * correction.reindex(c.index).ffill().shift()
    return out


def empirical(r, limits, le=False):
    """How many of the most recent 721 returns fall below today's cutoff?"""
    windows = np.lib.stride_tricks.sliding_window_view(r.to_numpy(), 721)
    out = np.full(len(r), np.nan)
    op = np.less_equal if le else np.less
    for i in range(0, len(windows), 4096):
        part = windows[i : i + 4096]
        sl = slice(i + 720, i + 720 + len(part))
        out[sl] = op(part, limits.to_numpy()[sl, None]).mean(axis=1)
    return pd.Series(out, index=r.index).where(r.rolling(721).count() == 721)


def studio_bins(c):
    r = c.pct_change(fill_method=None)
    limit = r.abs().rolling(48).mean().clip(lower=pulse.COST)
    cumulative = np.column_stack([empirical(r, limit * k) for k in (-2, -1, 1, 2)])
    # Reconstruct integer counts first so exact ties match np.histogram in Studio.
    probs = np.diff(np.rint(cumulative * 721), axis=1, prepend=0, append=721) / 721
    y = r.shift(-1) / limit
    k = pd.Series(np.searchsorted([-2, -1, 1, 2], y, side="right"), index=c.index).where(y.notna())
    return probs, k


def compare_classes(y, old, new):
    actual = np.eye(old.shape[1])[y.fillna(0).astype(int)]
    out = pd.DataFrame(index=y.index)
    for name, p in (("base", old), ("studio", new)):
        out[name + "_loss"] = np.square(p - actual).sum(axis=1)
        out[name + "_hit"] = (p.argmax(axis=1) == y).astype(float)
        out[name + "_middle"] = (p.argmax(axis=1) == old.shape[1] // 2).astype(float)
    out["always_middle"] = (y == old.shape[1] // 2).astype(float)
    return out.where(y.notna(), axis=0)


def movement(bars, leader):
    c = bars.close
    probs, k = studio_bins(c)
    prior = np.column_stack(
        [
            ((k == i).astype(float).where(k.notna()).shift().rolling(moves.WINDOW).sum() + 0.5)
            / (moves.WINDOW + 2.5)
            for i in range(5)
        ]
    )
    native = compare_classes(k, prior, probs)
    # This diagnostic uses exactly the old target, not the native five-class labels.
    labels = moves.labels(c.pct_change(fill_method=None))
    fixed = np.column_stack(
        [(labels == i).astype(float).where(labels.notna()).rolling(721).mean() for i in range(3)]
    )
    old = moves.predict(bars, leader).reindex(c.index)[list(moves.CLASSES)].to_numpy()
    control = compare_classes(labels.shift(-1), old, fixed)
    if leader is not None:
        control = control.where(leader.reindex(c.index).rolling(722).count().eq(722), axis=0)
    return native, control


def range_metrics(bars, ref):
    c = bars.close
    y = c.shift(-1)
    b = bounds(bars)
    out = pd.DataFrame(index=c.index)
    touch = pd.DataFrame(index=c.index)
    for key, lo, hi in (
        ("pulse", c * (1 + ref.low), c * (1 + ref.high)),
        ("base", b.low, b.high),
        ("studio", b.v2_low, b.v2_high),
    ):
        miss = (lo - y).clip(lower=0) + (y - hi).clip(lower=0)
        out[key + "_loss"] = (hi - lo + 10 * miss) / c
        out[key + "_width"] = (hi - lo) / c
        out[key + "_hit"] = y.between(lo, hi).astype(float)
        out[key + "_below"] = (y < lo).astype(float)
        out[key + "_above"] = (y > hi).astype(float)
    for side, series, endpoint in (("lower", bars.low, b.low), ("upper", bars.high, b.high)):
        lower = side == "lower"
        actual = series.shift(-1) <= endpoint if lower else series.shift(-1) >= endpoint
        target = actual.astype(float).where(endpoint.notna() & y.notna())
        observed = target.dropna().rolling(721, min_periods=60).mean()
        old = observed.reindex(c.index).ffill().shift()
        hist = series / c.shift()
        new = empirical(hist, endpoint / c, le=True) if lower else 1 - empirical(hist, endpoint / c)
        touch[side + "_rate"] = target
        touch[side + "_base_loss"] = (old - target) ** 2
        touch[side + "_studio_loss"] = (new - target) ** 2
    return out, touch


def analyze(bars, leader, h):
    c = bars.close
    ref = pulse.estimate(c).reindex(c.index)
    up = (c.shift(-1) > c).astype(float)
    result = {
        "direction": pd.DataFrame(
            dict(
                base_hit=1 - up,
                pulse_hit=((ref.p > 0.5) == up).astype(float),
                pulse_loss=(ref.p - up) ** 2,
                flat=(c.shift(-1) == c).astype(float),
            )
        )
    }
    result["five_bin"], result["fixed_control"] = movement(bars, leader)
    if h in range_trial.FRAMES:
        result["range"], result["touch"] = range_metrics(bars, ref)
    mask = (c.rolling(722).count() == 722) & c.shift(-1).notna() & (c.index >= START)
    mask &= c.index + pd.Timedelta(seconds=pulse.STEPS[h]) <= STOP
    return {name: d.loc[mask].dropna() for name, d in result.items()}


def summarize(parts, h, name):
    weekly = []
    rows = []
    for pair, df in parts.items():
        if df.empty:
            raise ValueError(f"No paired rows: {pair} {h} {name}")
        g = df.groupby((df.index - START).days // 7)
        totals = g.sum()
        totals["n"] = g.size()
        weekly.append(totals)
        rows.append(dict(pair=pair, horizon=h, n=len(df), **df.mean().to_dict()))
    combined = pd.concat(weekly).groupby(level=0).sum()
    total = combined.sum()
    row = dict(pair="pooled", horizon=h, n=int(total.n), **(total.drop("n") / total.n).to_dict())
    rng = np.random.default_rng(7)
    weights = rng.multinomial(len(combined), np.full(len(combined), 1 / len(combined)), size=10000)
    boot = pd.DataFrame(weights @ combined.to_numpy(), columns=combined.columns)
    for prefix in ("lower_", "upper_") if name == "touch" else ("",):
        a, b = prefix + "base_loss", prefix + "studio_loss"
        if a in combined:
            gains = 1 - boot[b] / boot[a]
            for r in [*rows, row]:
                r[prefix + "gain"] = 1 - r[b] / r[a] if r[a] else np.nan
            for q in (0.01, 0.025, 0.975):
                row[f"{prefix}gain_q{q}"] = gains.quantile(q)
    if "studio_hit" in combined:
        diff = (boot.studio_hit - boot.base_hit) / boot.n
        row["hit_delta_low"], row["hit_delta_high"] = diff.quantile([0.025, 0.975])
    if name == "range":
        expected = (STOP - START).total_seconds() / pulse.STEPS[h]
        row["historical_gate"] = (
            row["gain"] >= 0.02
            and row["gain_q0.01"] > 0
            and all(
                r["n"] >= 0.75 * expected
                and 0.75 <= r["studio_hit"] <= 0.85
                and r["studio_below"] <= r["base_below"] + 0.02
                and r["studio_above"] <= r["base_above"] + 0.02
                for r in rows
            )
        )
    return [*rows, row]


def check_reference(rows):
    """Reproduce the archived Pulse and adaptive-1 comparisons to published precision."""
    saved = pd.read_csv("results/range_history.csv")
    reference = saved.loc[saved.period == "2024-07 to 2026-02"].set_index("horizon")
    for row in rows:
        record = reference.loc[row["horizon"]]
        if row["pair"] == "pooled":
            if row["n"] != record.candles:
                raise ValueError("Archived observation count does not match")
            np.testing.assert_allclose(
                [
                    row["pulse_hit"],
                    row["base_hit"],
                    1 - row["base_loss"] / row["pulse_loss"],
                    100 * row["pulse_width"],
                    100 * row["base_width"],
                ],
                [
                    record.inside_now,
                    record.inside_new,
                    record.score_gain,
                    record.width_now_pct,
                    record.width_new_pct,
                ],
                atol=0.000051,
                rtol=0,
            )
        else:
            coin = row["pair"].removesuffix("USDT")
            # range_trial.judge rounds inside_by_coin to three decimals before CSV export.
            np.testing.assert_allclose(
                [row["pulse_hit"], round(row["base_hit"], 3)],
                [record[f"{coin}_now"], record[f"{coin}_new"]],
                atol=0.000051,
                rtol=0,
            )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = {p: load_minutes(p) for p in PAIRS}
    summary = {}
    for h in reversed(pulse.STEPS):
        print("Replaying", h, flush=True)
        grouped = {}
        leader = None
        for pair in PAIRS:
            bars = aggregate(raw[pair], pulse.STEPS[h])
            for name, df in analyze(bars, leader, h).items():
                grouped.setdefault(name, {})[pair] = df
            if pair == "BTCUSDT":
                leader = bars.close
        for name, parts in grouped.items():
            rows = summarize(parts, h, name)
            summary.setdefault(name, []).extend(rows)
            print(name, rows[-1]["n"], rows[-1].get("gain", ""), flush=True)
    check_reference(summary["range"])
    print("Archived range replay reproduced", flush=True)
    for name, rows in summary.items():
        pd.DataFrame(rows).to_csv(OUTPUT / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
