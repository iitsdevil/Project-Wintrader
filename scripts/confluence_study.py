"""Do many indicators on several timeframes, when they agree, call the next close?

Rules are registered in docs/RESEARCH_LOG.md (2026-12-17). Development archives only.
Run from the checkout root: python scripts/confluence_study.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from multiframe_direction_cost import PAIRS, STOP, UTC, read  # noqa: E402

from wintrader.confluence import PARENTS, agreement, indicators  # noqa: E402

COST = 24.0
COVERAGE = (1.0, 0.5, 0.2, 0.1, 0.05)
NAMES = {15: "15m", 60: "1h", 240: "4h"}
EDGES = [*pd.date_range(UTC("2023-01-01"), UTC("2026-01-01"), freq="6MS"), STOP]
GBM = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=1000,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0,
           random_state=7, n_jobs=8, verbose=-1)


def bars(data: pd.DataFrame, m: int) -> pd.DataFrame:
    """Complete m-minute bars, labelled by the time they close."""
    g = data.resample(f"{m}min")
    out = g.agg(o=("o", "first"), hi=("hi", "max"), lo=("lo", "min"), c=("c", "last"),
                q=("q", "sum"), buy=("buy", "sum"))
    out = out.where(g.c.count().eq(m), axis=0)
    out.index = out.index + pd.Timedelta(minutes=m)
    return out


def table(data: pd.DataFrame, m: int) -> pd.DataFrame:
    """Features from closed bars of every timeframe, plus the next-close outcome."""
    own = bars(data, m)
    parts = []
    for parent in PARENTS[m]:
        f = indicators(bars(data, parent)).add_prefix(f"{NAMES.get(parent, '1d')}_")
        # The last higher bar closed by now. An incomplete one stays missing.
        f = f.reindex(own.index.floor(f"{parent}min"))
        f.index = own.index
        parts.append(f)
    x = pd.concat(parts, axis=1)
    step = pd.Timedelta(minutes=m)
    entry = data.o.reindex(own.index + pd.Timedelta(minutes=1)).to_numpy()
    x["direction"] = np.sign(own.c.shift(-1) - own.c)
    x["gross"] = np.log(own.c.shift(-1).to_numpy() / entry) * 1e4
    x["reversal"] = np.where(own.c.diff() <= 0, 1, -1)
    x["target"] = own.index + step
    return x


def outcome_columns() -> list[str]:
    return ["direction", "gross", "reversal", "target", "pair"]


def pooled(raw: dict[str, pd.DataFrame], m: int) -> pd.DataFrame:
    tables = {p: table(d, m) for p, d in raw.items()}
    own = NAMES[m]
    leader = tables["BTCUSDT"][[f"{own}_last", f"{own}_roc12", f"{own}_flow"]].add_prefix("btc_")
    out = []
    for i, (pair, t) in enumerate(tables.items()):
        out.append(t.join(leader).assign(pair=pair, coin=float(i)))
    z = pd.concat(out)
    return z[z.target < STOP].dropna().sort_index(kind="stable")


def score(method: str, fit: pd.DataFrame, rows: list[pd.DataFrame], cols: list[str]
          ) -> list[np.ndarray]:
    """Signed confidence, positive for up, for each frame in ``rows``."""
    if method == "vote":
        return [agreement(r[cols]) for r in rows]
    moved = fit[fit.direction != 0]
    y = moved.direction.gt(0).astype(int).to_numpy()
    if method == "gbm":
        model = lgb.LGBMClassifier(**GBM).fit(moved[cols], y)
        return [model.predict_proba(r[cols])[:, 1] - 0.5 for r in rows]
    a = moved[cols].clip(-8, 8)
    mean, std = a.mean(), a.std().clip(lower=1e-7)
    linear = LogisticRegression(C=0.01, max_iter=500).fit((a - mean) / std, y)
    return [linear.predict_proba((r[cols].clip(-8, 8) - mean) / std)[:, 1] - 0.5 for r in rows]


def lower_bound(values: pd.Series, level: float = 0.005) -> float:
    """Lower end of the 99% interval of the mean, resampling whole weeks."""
    week = values.index.tz_localize(None).to_period("W")
    g = values.groupby(week).agg(["sum", "size"]).to_numpy()
    if len(g) < 8:
        return float("nan")
    pick = g[np.random.default_rng(11).integers(len(g), size=(4000, len(g)))].sum(axis=1)
    return float(np.quantile(pick[:, 0] / pick[:, 1], level))


def walk(z: pd.DataFrame, method: str) -> pd.DataFrame:
    cols = [c for c in z.columns if c not in outcome_columns()]
    out = []
    for fold, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True)):
        cut = a - pd.DateOffset(months=6)
        fit = z[z.target < cut]
        calib = z[(z.index >= cut) & (z.target < a)]
        test = z[(z.index >= a) & (z.target < b)]
        s_cal, s_test = score(method, fit, [calib, test], cols)
        rank = np.zeros(len(test))
        for pair in test.pair.unique():
            known = np.sort(np.abs(s_cal[(calib.pair == pair).to_numpy()]))
            mine = (test.pair == pair).to_numpy()
            if len(known):
                rank[mine] = np.searchsorted(known, np.abs(s_test[mine])) / len(known)
        out.append(test[outcome_columns()].assign(
            call=np.where(s_test > 0, 1, -1), rank=rank, fold=fold))
    return pd.concat(out)


def judge(p: pd.DataFrame, coverage: float) -> dict[str, object]:
    k = p[p["rank"] >= 1 - coverage] if coverage < 1 else p
    right = (k.call == k.direction).astype(float)
    rev, up = ((k.reversal == k.direction).astype(float), (k.direction == 1).astype(float))
    longs = k[k.call == 1].gross - COST
    by_fold = right.groupby(k.fold).mean()
    row: dict[str, object] = {
        "calls": len(k), "kept_pct": 100 * len(k) / len(p), "accuracy": 100 * right.mean(),
        "reversal": 100 * rev.mean(), "always_up": 100 * up.mean(),
        "gain_low": 100 * min(lower_bound(right - rev), lower_bound(right - up)),
        "folds_over_55": int((by_fold > 0.55).sum()), "worst_fold": 100 * by_fold.min(),
        "longs": len(longs), "net_bp": longs.mean(), "net_low": lower_bound(longs),
        "long_win_pct": 100 * (longs > 0).mean()}
    for pair in PAIRS:
        row[pair[:-4]] = 100 * right[k.pair == pair].mean()
    row["passed"] = bool(row["accuracy"] >= 60 and row["calls"] >= 300 and row["gain_low"] > 0
                         and row["folds_over_55"] >= 5 and row["net_bp"] > 0
                         and row["net_low"] > 0)
    return row


def self_test() -> None:
    """Changing every minute from T onwards must not move a feature known at T."""
    gen = np.random.default_rng(3)
    i = pd.date_range(UTC("2024-01-01"), periods=1440 * 90, freq="min")
    c = 100 * np.exp(np.cumsum(gen.normal(0, 4e-4, len(i))))
    d = pd.DataFrame({"o": c, "hi": c * 1.0002, "lo": c * 0.9998, "c": c,
                      "q": gen.uniform(50, 150, len(i)), "buy": 50.0}, index=i)
    t = UTC("2024-03-20 13:00")
    changed = d.copy()
    changed.loc[t:, ["o", "hi", "lo", "c"]] *= gen.uniform(0.8, 1.2, (len(changed.loc[t:]), 1))
    changed.loc[t:, "buy"] = 5.0
    for m in PARENTS:
        a, b = table(d, m), table(changed, m)
        cols = [x for x in a.columns if x not in outcome_columns()]
        assert a.loc[:t, cols].dropna().shape[0] > 50
        pd.testing.assert_frame_equal(a.loc[:t, cols], b.loc[:t, cols])
        last = a.loc[:t].index[-1]
        assert a.loc[last, "gross"] != b.loc[last, "gross"]
    print("leak check passed: future minutes never change a feature", flush=True)


def main() -> None:
    self_test()
    raw = {p: read(p) for p in PAIRS}
    rows = []
    out = Path("reports/confluence")
    out.mkdir(parents=True, exist_ok=True)
    for m, name in NAMES.items():
        z = pooled(raw, m)
        for method in ("vote", "logit", "gbm"):
            p = walk(z, method)
            p.to_parquet(out / f"{name}-{method}.parquet")
            for cov in COVERAGE:
                rows.append({"frame": name, "method": method, "coverage": cov, **judge(p, cov)})
            print(pd.DataFrame(rows[-len(COVERAGE):]).round(2).to_string(index=False), flush=True)
    result = pd.DataFrame(rows)
    result.to_csv("results/confluence.csv", index=False, float_format="%.4f")
    print(f"passed: {int(result.passed.sum())} of {len(result)}")


if __name__ == "__main__":
    main()
