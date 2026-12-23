"""Does the untrained range hold 80% on coins it was never tested on?

Rules: docs/RESEARCH_LOG.md, 2026-12-22 (part B). Reads Binance's public monthly files, none
after 2026-01. From the checkout root: python scripts/many_coins.py
"""

from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from learned_range import at  # noqa: E402

from wintrader import learned_range as lr  # noqa: E402
from wintrader import pulse  # noqa: E402

MONTHS = [f"{m:%Y-%m}" for m in pd.date_range("2025-03-01", "2026-01-01", freq="MS")]
START, END = at("2025-07-01"), at("2026-02-01")
CACHE = Path("data/many_coins")
URL = "https://data.binance.vision/data/spot/monthly/klines/{0}USDT/5m/{0}USDT-5m-{1}.zip"
SCORES = Path("results/many_coins.csv")


def chosen() -> list[str]:
    d = pd.read_csv("results/broad_trend_all.csv", keep_default_na=False)
    names = sorted(set(d[d.year == 2025].coin))
    picked = np.random.default_rng(17).choice(names, 60, replace=False)
    return sorted(str(c).partition("#")[0] for c in picked)


def month(job: tuple[str, str]) -> pd.DataFrame | None:
    coin, name = job
    r = requests.get(URL.format(coin, name), timeout=60)
    if r.status_code == 404:  # not traded that month
        return None
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 3, 4],
                        names=["t", "low", "close"])
    d["t"] = d.t // (10**6 if d.t.iloc[0] > 10**14 else 1000) + 300
    return d


def download(coin: str) -> None:
    path = CACHE / f"{coin}.parquet"
    if path.exists():
        return
    parts = [p for m in MONTHS if (p := month((coin, m))) is not None]
    if parts:
        d = pd.concat(parts).set_index("t").sort_index()
        assert d.index.is_unique and d.index.max() <= END and (d > 0).all().all()
        d.to_parquet(path)


def ranges(close: pd.Series) -> pd.DataFrame:
    """adaptive-1 at every close, as moves from that close."""
    scale = lr.base_scale(close)
    past = (close.pct_change(fill_method=None) / scale.shift()).rolling(lr.SAMPLE)
    return pd.DataFrame({"low": past.quantile(0.1) * scale, "high": past.quantile(0.9) * scale})


def score(coin: str) -> list[dict[str, object]]:
    path = CACHE / f"{coin}.parquet"
    if not path.exists():
        return []
    raw = pd.read_parquet(path)
    raw = raw.reindex(range(raw.index[0], raw.index[-1] + 1, 300))
    five = raw.close
    out = []
    for h in lr.FRAMES:
        step = pulse.STEPS[h]
        group = (five.index - 1) // step * step + step  # the candle each 5-minute close is in
        g = five.groupby(group)
        close = g.last().where(g.count() == step // 300)
        d = ranges(close)
        d["move"] = close.shift(-1) / close - 1
        d = d[(d.index >= START) & (d.index + step <= END)].dropna()
        # Someone who starts partway through a candle holds the range known at that time.
        n = step // 300
        s = pd.DataFrame({"move": five.shift(-n) / five - 1,
                          "dip": raw.low.rolling(n).min().shift(-n) / five - 1})
        edges = d.reindex(s.index // step * step)
        s["low"], s["high"] = edges.low.to_numpy(), edges.high.to_numpy()
        s = s[(s.index >= START) & (s.index + step <= END)].dropna()
        if len(d) < 100:
            continue
        out.append({"coin": coin, "horizon": h, "candles": len(d),
                    "inside": d.move.between(d.low, d.high).mean(), "below": (d.move < d.low).mean(),
                    "any_inside": s.move.between(s.low, s.high).mean(),
                    "any_below": (s.move < s.low).mean(),
                    "dips_below": (s.dip < s.low).mean(), "still": (d.move == 0).mean(),
                    "last": pd.to_datetime(d.index[-1], unit="s").strftime("%Y-%m-%d")})
    return out


def judge(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, x in d.groupby("horizon", sort=False):
        share = (x.inside >= 0.75).mean()
        rows.append({
            "horizon": h, "coins": len(x), "inside": x.inside.mean(), "below": x.below.mean(),
            "lowest": x.inside.min(), "highest": x.inside.max(), "share_75": share,
            "any_inside": x.any_inside.mean(), "any_below": x.any_below.mean(),
            "dips_below": x.dips_below.mean(),
            "passed": bool(0.77 <= x.inside.mean() <= 0.85 and 0.075 <= x.below.mean() <= 0.125
                           and share >= 0.95 and x.inside.min() >= 0.70),
            "calculator": bool(0.75 <= x.any_inside.mean() <= 0.85
                               and 0.075 <= x.any_below.mean() <= 0.125)})
    return pd.DataFrame(rows)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    coins = chosen()
    with ThreadPoolExecutor(4) as threads:
        list(threads.map(download, coins))
    with ProcessPoolExecutor(2) as pool:
        d = pd.DataFrame(sum(pool.map(score, coins), []))
    d.to_csv(SCORES, index=False, float_format="%.5f")
    s = judge(d)
    s.to_csv("results/many_coins_summary.csv", index=False, float_format="%.5f")
    print("no data:", sorted(set(coins) - set(d.coin)))
    print(s.round(4).to_string())
    print(d.sort_values("inside").head(8).round(3).to_string())


if __name__ == "__main__":
    main()
