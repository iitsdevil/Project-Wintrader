"""Causal price, liquidity and cross-coin features for the offline checkpoint study."""

import numpy as np
import pandas as pd
from breakout_replay import read
from checkpoint_data import CACHE, PAIRS, START, STOP
from focus15_review import fit

MIN = pd.Timedelta(minutes=1)
STEP = 15 * MIN
CUT = pd.Timestamp("2026-02-14", tz="UTC")
HORIZONS = (0, 2, 3)


def load_minutes(recorded):
    if not recorded:
        return {p: read(p, "1m") for p in PAIRS}
    end = pd.Timestamp(STOP, unit="s", tz="UTC")
    start = pd.Timestamp(START, unit="s", tz="UTC") - pd.Timedelta(days=16)
    data = {}
    for p in PAIRS:
        cache = CACHE / f"{p}-recorded-minutes.parquet"
        if not cache.exists():
            m = pd.read_parquet(f"reports/focus15-forward/{p}.parquet").loc[start:end]
            if not m.index.equals(pd.date_range(start, end, freq=MIN)):
                raise ValueError("Original desktop minute window unavailable")
            m.to_parquet(cache.with_suffix(".tmp"))
            cache.with_suffix(".tmp").replace(cache)
        data[p] = pd.read_parquet(cache)
    return data


def positions(m, index):
    if not m.index.is_unique or not m.index.to_series().diff().iloc[1:].eq(MIN).all():
        raise ValueError("Expected contiguous closed minutes")
    pos = m.index.get_indexer(index)
    if (pos < 60).any():
        raise ValueError("Insufficient history")
    return pos


def features(m, index, pos, delay):
    """Window ends at t + delay. Tail reference and activity denominator end at t."""
    if delay not in (0, 1, 2, 3) or pos.max() + delay >= len(m):
        raise ValueError("Unsupported or missing checkpoint")
    price = m.close.to_numpy()
    base = price[pos]
    end = pos + delay
    prior = m.quote.rolling(60).mean().to_numpy()[pos].clip(min=1)
    change = m.close.pct_change(fill_method=None).abs()
    d = {
        "tail": change.rolling(60).quantile(0.9).to_numpy()[pos],
        "hour": index.hour,
        "weekday": index.day_of_week,
    }
    for n in dict.fromkeys([1, 3, 15, 60] + ([delay] if delay else [])):
        loc = end[:, None] - np.arange(n)
        volume = m.volume.to_numpy()[loc].sum(1)
        dollars = m.quote.to_numpy()[loc].sum(1)
        move = price[end] / price[end - n] - 1
        span = (m.high.to_numpy()[loc].max(1) - m.low.to_numpy()[loc].min(1)) / price[end]
        flow = (2 * m.buy.to_numpy()[loc].sum(1) - volume) / np.maximum(volume, 1e-12)
        d.update(
            {
                f"move{n}": move,
                f"abs{n}": abs(move),
                f"span{n}": span,
                f"volume{n}": dollars / n / prior,
                f"flow{n}": flow,
                f"impact{n}": span / (1 + dollars / 1000),
                f"force{n}": flow * move,
                f"stale{n}": (change.to_numpy()[loc] == 0).mean(1),
            }
        )
    d["activity"] = np.log1p(prior)
    d["flow_change"] = d["flow1"] - d["flow15"]
    d["impact_change"] = d["impact3"] - d["impact60"]
    if delay:
        loc = pos[:, None] + np.arange(1, delay + 1)
        d["move"] = price[end] / base - 1
        d["abs_move"] = abs(d["move"])
        d["touch"] = np.maximum(
            m.high.to_numpy()[loc].max(1) / base - 1, 1 - m.low.to_numpy()[loc].min(1) / base
        )
        d["strength"] = d["abs_move"] / np.maximum(d["tail"], 0.0001)
        d["persistence"] = d["move"] * d["move1"]
    return pd.DataFrame(d, index=index)


def panels(minutes, index, delay):
    raw = {p: features(m, index, positions(m, index), delay) for p, m in minutes.items()}
    fields = ["flow3", "volume3", "move3", "move15", "span15", "span60", "impact3"]
    if delay:
        fields += ["move", "strength"]
    data = {}
    for i, p in enumerate(PAIRS):
        peers = [q for q in PAIRS if q != p]
        d = pd.concat(
            [raw[p]] + [raw[q][fields].add_prefix(f"peer{j}_") for j, q in enumerate(peers)], axis=1
        )
        d["coin"] = i
        key = "move" if delay else "move3"
        d["agreement"] = d[key] * (raw[peers[0]][key] + raw[peers[1]][key])
        data[p] = d.astype("float32")
        if delay:
            data[p]["touch"] = raw[p].touch
    return data


def levels(score):
    prior = score.shift(1).rolling(1344, min_periods=120)
    return pd.DataFrame(
        {
            "score": score,
            "p90": prior.quantile(0.90),
            "p86": prior.quantile(0.86),
            "p83": prior.quantile(0.83),
        }
    )


def predict(tree, x):
    prob = tree.predict(x[tree.feature_name()], validate_features=True, num_threads=2)
    return levels(pd.Series(prob, index=x.index))


def fit_fold(year, delay, x, labels, recorded):
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    cut = start - pd.DateOffset(months=2)
    end = min(CUT, start + pd.DateOffset(years=1))
    cols = list(x[PAIRS[0]])
    training = {}
    for p, d in x.items():
        mask = d.index + STEP < cut
        if delay:
            mask &= d.touch.round(12).lt(0.005).to_numpy()
        training[p] = d.loc[mask].assign(event=labels[p]).dropna()
    for name, pairs in [("pool", PAIRS), ("btc", PAIRS[:1]), ("jup", PAIRS[2:])]:
        train = pd.concat([training[p] for p in pairs])
        if train.index.max() + STEP >= cut:
            raise ValueError("Training crossed split")
        tree = fit(train, cols, train.event)
        tree.save_model(str(CACHE / f"{year}-{name}-{delay}.txt"))
        for p in pairs:
            selected = x[p].loc[(x[p].index >= cut) & (x[p].index + STEP < end)]
            predict(tree, selected).loc[start:].to_parquet(
                CACHE / f"{year}-{p}-{delay}-{name}.parquet"
            )
            if year == 2026:
                now = predict(tree, recorded[p])
                now.loc[pd.Timestamp(START, unit="s", tz="UTC") :].to_parquet(
                    CACHE / f"recorded-{p}-{delay}-{name}.parquet"
                )
        print(year, delay, name, len(train), flush=True)


def train():
    CACHE.mkdir(parents=True, exist_ok=True)
    hist = load_minutes(False)
    recent = load_minutes(True)
    index = pd.date_range(pd.Timestamp("2024-02-02", tz="UTC"), CUT - 2 * STEP, freq=STEP)
    now = pd.date_range(
        pd.Timestamp(START, unit="s", tz="UTC") - pd.Timedelta(days=15),
        pd.Timestamp(STOP - 900, unit="s", tz="UTC"),
        freq=STEP,
    )
    labels = {}
    for p, m in hist.items():
        r = m.close.shift(-15) / m.close - 1
        labels[p] = r.round(12).abs().ge(0.005).astype(float).where(r.notna()).reindex(index)
    for delay in HORIZONS:
        x = panels(hist, index, delay)
        current = panels(recent, now, delay)
        for year in (2025, 2026):
            fit_fold(year, delay, x, labels, current)


if __name__ == "__main__":
    train()
