"""Train time-separated downside classifiers with no access to forecast outputs."""

import numpy as np
import pandas as pd
from checkpoint_models import CUT, MIN, STEP, load_minutes, panels, positions
from downside_data import CACHE, LAST, PAIRS, START, WINDOWS, origins
from focus15_review import fit


def recent(followup=False):
    lo, hi = WINDOWS["followup"] if followup else (START, LAST)
    start = pd.Timestamp(lo, unit="s", tz="UTC") - 2 * STEP - 60 * MIN
    end = pd.Timestamp(hi, unit="s", tz="UTC")
    prefix = "followup-" if followup else ""
    out = {}
    for p in PAIRS:
        path = CACHE / f"{prefix}minutes-{p}.parquet"
        if not path.exists():
            m = pd.read_parquet(f"reports/focus15-forward/{p}.parquet").loc[start:end]
            if not m.index.equals(pd.date_range(start, end, freq=MIN)):
                raise ValueError("Incomplete desktop minute history")
            m.to_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        out[p] = pd.read_parquet(path)
    return out


def predict_followup(minutes):
    import lightgbm as lgb

    index = pd.to_datetime(origins("followup"), unit="s", utc=True)
    for delay in range(4):
        model = lgb.Booster(model_file=str(CACHE / f"2026-down-{delay}.txt"))
        blocks = features(minutes, index, delay)
        scores = {}
        for pair, x in blocks.items():
            if not np.isfinite(x.to_numpy()).all():
                raise ValueError("Missing followup features")
            scores[pair] = model.predict(x, validate_features=True, num_threads=2)
        pd.DataFrame(scores, index=index).to_parquet(CACHE / f"followup-risk-{delay}.parquet")


def features(minutes, index, delay):
    blocks = panels(minutes, index, delay)
    for p, x in blocks.items():
        m = minutes[p]
        end = positions(m, index) + delay
        c = m.close.to_numpy()
        change = m.close.pct_change(fill_method=None).to_numpy()
        for n in (5, 15, 60):
            loc = end[:, None] - np.arange(n)
            neg = np.minimum(0, change[loc])
            bottom = m.low.to_numpy()[loc].min(1)
            top = m.high.to_numpy()[loc].max(1)
            x[f"negative_rms{n}"] = np.sqrt((neg**2).mean(1))
            x[f"lower_tail{n}"] = neg.min(1)
            x[f"from_high{n}"] = c[end] / top - 1
            x[f"from_low{n}"] = c[end] / bottom - 1
            volume = m.volume.to_numpy()[loc].sum(1)
            buys = m.buy.to_numpy()[loc].sum(1)
            x[f"sell_share{n}"] = np.divide(
                volume - buys, volume, out=np.full(len(volume), 0.5), where=volume > 0
            )
            x[f"down_quote{n}"] = (m.quote.to_numpy()[loc] * (neg < 0)).sum(1) / np.maximum(
                m.quote.to_numpy()[loc].sum(1), 1
            )
        if delay:
            loc = end[:, None] - np.arange(delay)
            x["down_touch"] = 1 - m.low.to_numpy()[loc].min(1) / c[end - delay]
            x["rebound"] = x["down_touch"] + x["move"]
    return blocks


def fit_window(year, delay, blocks, targets, desktop):
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    cut = start - pd.DateOffset(months=2)
    end = min(start + pd.DateOffset(years=1), CUT)
    parts = []
    fields = list(blocks[PAIRS[0]])
    for p, x in blocks.items():
        ok = x.index + STEP < cut
        if delay:
            ok &= x.touch.round(12).lt(0.005).to_numpy()
        parts.append(x.loc[ok].assign(label=targets[p]).dropna())
    train = pd.concat(parts)
    if train.index.max() + STEP >= cut:
        raise ValueError("Training label outside fold")
    model = fit(train, fields, train.label)
    model.save_model(str(CACHE / f"{year}-down-{delay}.txt"))

    def predict(data, tag):
        cols = {}
        for p, frame in data.items():
            if frame.isna().any().any():
                raise ValueError("Missing prediction inputs")
            cols[p] = model.predict(frame[fields], validate_features=True, num_threads=2)
        pd.DataFrame(cols, index=data[PAIRS[0]].index).to_parquet(
            CACHE / f"{tag}-risk-{delay}.parquet"
        )

    predict({p: x.loc[(x.index >= start) & (x.index + STEP < end)] for p, x in blocks.items()}, year)
    if year == 2026:
        predict(desktop, "recent")
    print(year, delay, len(train), int(train.label.sum()), flush=True)


def train():
    CACHE.mkdir(exist_ok=True, parents=True)
    older = load_minutes(False)
    now = recent()
    history = pd.date_range(pd.Timestamp("2024-02-02", tz="UTC"), CUT - 2 * STEP, freq=STEP)
    fresh = pd.date_range(
        pd.Timestamp(START, unit="s", tz="UTC"),
        pd.Timestamp(LAST - 900, unit="s", tz="UTC"),
        freq=STEP,
    )
    targets = {}
    for p, m in older.items():
        change = m.close.shift(-15) / m.close - 1
        targets[p] = change.round(12).le(-0.005).astype(float).where(change.notna()).reindex(history)
    for delay in range(4):
        x = features(older, history, delay)
        desktop = features(now, fresh, delay)
        for year in (2025, 2026):
            fit_window(year, delay, x, targets, desktop)


if __name__ == "__main__":
    train()
