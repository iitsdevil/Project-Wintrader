"""Annual desktop replay on the exact magnitude-1 rows, without touching live data."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from magnitude_replay import CACHE, CUT, FEATURES, PAIRS, YEARS, original
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from studio_history import bounds

from wintrader import breakout as br
from wintrader import moves, pulse, range_trial, significant, surge

OUT = Path("reports/breakout")
FITS = Path("results/breakout/models")


def read(pair, h):
    b = pd.read_parquet(CACHE / f"{pair}-{h}.parquet").loc["2024":]
    if b.index.max() >= CUT or CUT != pd.Timestamp("2026-02-14", tz="UTC"):
        raise ValueError("Unexpected cutoff")
    return b


def build(h):
    bars = {p: read(p, h) for p in PAIRS}
    market = pd.DataFrame({p: b.close for p, b in bars.items()})
    frames = []
    for i, (pair, b) in enumerate(bars.items()):
        band = bounds(b) if h in range_trial.FRAMES else None
        f = br.inputs(b, market, read(pair, "1m"), pair, i, h, band)
        f["event"] = significant.event(b.close)
        if band is not None:
            future = b.close.shift(-1)
            f["upper"] = (future > band.high).astype(float)
            f["breach"] = (
                (~future.between(band.low, band.high))
                .astype(float)
                .where(future.notna() & band.low.notna() & band.high.notna())
            )
            f["pulse"] = pulse.estimate(b.close).p
            f["reverse"] = np.sign(-b.close.diff()) * 0.5 + 0.5
            m = moves.predict(b, market.BTCUSDT if i else None)
            f["move_side"] = m.up / (m.up + m.down)
        frames.append(f)
    return bars, frames


def fit(train, label):
    valid = train.dropna(subset=[label])
    if len(valid) > 420000:
        valid = valid.sample(420000, random_state=7)
    params = dict(
        objective="binary",
        num_leaves=20,
        min_data_in_leaf=100,
        learning_rate=0.055,
        lambda_l2=10,
        num_threads=3,
        verbosity=-1,
        seed=7,
        deterministic=True,
        force_col_wise=True,
    )
    return lgb.train(params, lgb.Dataset(valid[br.RISK], label=valid[label]), num_boost_round=90)


def side_fit(train):
    x = train.loc[train.breach == 1].dropna(subset=br.SIDE)
    scale = StandardScaler()
    features = x[br.SIDE].astype(float)
    clf = LogisticRegression(C=0.01, max_iter=500).fit(scale.fit_transform(features), x.upper)
    weights = clf.coef_[0] / scale.scale_
    model = dict(
        features=br.SIDE,
        weights=weights.tolist(),
        intercept=float(clf.intercept_[0] - weights @ scale.mean_),
        n=len(x),
    )
    np.testing.assert_allclose(
        br.direction(x, model), clf.predict_proba(scale.transform(features))[:, 1]
    )
    return model


def replay(h):
    bars, frames = build(h)
    step = pd.Timedelta(seconds=pulse.STEPS[h])
    ranged = h in range_trial.FRAMES
    targets = [("event", "surge", "")]
    if ranged:
        targets.append(("breach", "breakout", "b_"))
    for year in YEARS:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        cutoff = start - pd.DateOffset(months=2)
        end = min(CUT, start + pd.DateOffset(years=1))
        train = pd.concat([f.loc[f.index + step < cutoff].dropna(subset=br.RISK) for f in frames])
        old = pd.read_parquet(CACHE / f"predictions-{h}-{year}.parquet")
        limit = np.where(old.evaluation, end.value, start.value)
        if (
            (old.index < cutoff).any()
            or (old.evaluation != (old.index >= start)).any()
            or ((old.index + step).as_unit("ns").asi8 >= limit).any()
            or train.index.max() + step >= cutoff
        ):
            raise ValueError("Fold crosses boundary")
        models = {label: fit(train, label) for label, _, _ in targets}
        if ranged:
            side = side_fit(train)
            base = (
                original(h)
                if year == 2025
                else lgb.Booster(model_file=f"results/surge-1/{h}-2026.txt")
            )
        del train
        parts = []
        manifest = {"year": year, "horizon": h, "train_until": cutoff.isoformat(), "thresholds": {}}
        if ranged:
            manifest["direction"] = side
        for i, pair in enumerate(PAIRS):
            d = old.loc[old.coin == i].copy()
            x = frames[i].loc[d.index]
            if ranged:
                p = base.predict(
                    surge.features(bars[pair], pair).loc[d.index, FEATURES],
                    validate_features=True,
                    num_threads=3,
                )
                np.testing.assert_allclose(p[:, 0] + p[:, 2], d.surge)
                d["surge_side"] = p[:, 2] / (p[:, 0] + p[:, 2])
                for name in ["pulse", "reverse", "move_side", "upper"]:
                    d[name] = x[name]
                d["side"] = br.direction(x, side)
            manifest["thresholds"][pair] = {}
            for label, ref, prefix in targets:
                np.testing.assert_array_equal(d[label], x[label])
                score = prefix + "boost"
                d[score] = models[label].predict(x[br.RISK], validate_features=True, num_threads=3)
                threshold = float(d.loc[~d.evaluation, ref].quantile(0.9))
                manifest["thresholds"][pair][label] = threshold
                policy = br.policy(d[ref], d[score], threshold, h)
                policy["control"] = br.policy(d[ref], d[ref], threshold, h).expanded
                d = d.join(policy.add_prefix(prefix))
            if not np.isfinite(d.loc[d.evaluation].to_numpy(dtype=float)).all():
                raise ValueError(f"Incomplete forecasts for {pair} {h}")
            parts.append(d)
        if year == YEARS[-1]:
            for label, model in models.items():
                model.save_model(str(FITS / f"{label}-{h}.txt"))
            (FITS / f"{h}.json").write_text(json.dumps(manifest, indent=2) + "\n")
        result = pd.concat(parts)
        if len(result) != len(old):
            raise ValueError("Universe mismatch")
        result.to_parquet(OUT / f"{h}-{year}.parquet")
        print(h, year, int(result.evaluation.sum()), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    for horizon in reversed(pulse.STEPS):
        replay(horizon)
