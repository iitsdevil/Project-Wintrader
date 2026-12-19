"""Direction-free next-candle research. No changes to the served forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wintrader import moves

CORE = [
    "coin",
    "last_size",
    "vol4",
    "vol12",
    "vol48",
    "vol192",
    "span",
    "span12",
    "vol_ratio",
    "trend_size",
    "hour_sin",
    "hour_cos",
    "weekend",
]
FLOW = ["activity", "turnover", "imbalance", "pressure", "impact", "dry"]
PEERS = ["peer_size", "peer_vol", "peer_shock", "relative_vol", "dispersion"]
BREAK = ["compression", "near_edge", "outside", "squeeze", "extent"]
MODELS = {
    "volatility": CORE,
    "flow": CORE + FLOW,
    "peers": CORE + PEERS,
    "combined": CORE + FLOW + PEERS + BREAK,
}
STATES = ("quiet", "normal", "expanding", "trending")
VERSION = "magnitude-1"


def event(c: pd.Series) -> pd.Series:
    return moves.labels(c.shift(-1) / c - 1).sub(1).abs()


def features(bars: pd.DataFrame, market: pd.DataFrame, pair: str, coin: int) -> pd.DataFrame:
    """Use a regular grid indexed by close time. Require complete histories."""
    c = bars.close
    r = c.pct_change(fill_method=None)
    a = r.abs()
    span = (bars.high - bars.low) / c
    volume = bars.volume
    flow = (2 * bars.buy / volume.where(volume > 0) - 1).where(volume > 0, 0.0)
    f = pd.DataFrame(index=c.index)
    f["coin"] = coin
    f["last_size"] = a
    for n in (4, 12, 48, 192):
        f[f"vol{n}"] = a.rolling(n).mean()
    f["span"] = span
    f["span12"] = span.rolling(12).mean()
    f["vol_ratio"] = f.vol4 / f.vol48.clip(lower=1e-9)
    f["trend_size"] = r.rolling(12).sum().abs() / f.vol48.clip(lower=1e-9)
    clock = 2 * np.pi * (c.index.hour + c.index.minute / 60) / 24
    f["hour_sin"], f["hour_cos"] = np.sin(clock), np.cos(clock)
    f["weekend"] = (c.index.day_of_week >= 5).astype(int)
    f["activity"] = volume / volume.rolling(48).mean().clip(lower=1e-9)
    f["turnover"] = np.log1p(bars.quote)
    f["imbalance"] = flow.abs()
    f["pressure"] = flow.rolling(4).mean().abs()
    f["impact"] = span / (1 + bars.quote / 1e6)
    f["dry"] = bars.quote.rolling(4).mean() / bars.quote.rolling(48).mean().clip(lower=1e-9)
    others = market.drop(columns=pair).reindex(c.index).pct_change(fill_method=None)
    size = others.abs().mean(axis=1, skipna=False)
    f["peer_size"] = size
    f["peer_vol"] = size.rolling(12).mean()
    f["peer_shock"] = f.peer_vol / size.rolling(48).mean().clip(lower=1e-9)
    f["relative_vol"] = f.vol12 / f.peer_vol.clip(lower=1e-9)
    f["dispersion"] = others.sub(r, axis=0).abs().mean(axis=1, skipna=False)
    high = bars.high.rolling(20).max().shift()
    low = bars.low.rolling(20).min().shift()
    f["compression"] = span.rolling(4).mean() / span.rolling(48).mean().clip(lower=1e-9)
    f["near_edge"] = np.minimum(abs(high - c), abs(c - low)) / c
    f["outside"] = ((c > high) | (c < low)).astype(float)
    f["squeeze"] = f.vol12 / f.vol192.clip(lower=1e-9)
    f["extent"] = (high - low) / c
    f["state"] = np.select(
        [f.vol_ratio > 1.5, f.vol_ratio < 0.6, f.trend_size > 5], [2, 0, 3], default=1
    )
    good = bars[["high", "low", "close", "volume", "quote", "buy"]].notna().all(axis=1)
    return f.where(good.rolling(193).sum().eq(193), axis=0).astype("float32")


def conditional(y: pd.Series, state: pd.Series) -> pd.Series:
    """Shrink each state's trailing frequency toward the trailing overall rate."""
    prior = y.shift()
    base = (prior.rolling(360).sum() + 0.5) / 361
    result = pd.Series(np.nan, index=y.index)
    for i in range(len(STATES)):
        match = state.shift().eq(i)
        n = match.rolling(360).sum()
        wins = prior.where(match, 0).rolling(360).sum()
        result = result.mask(state.eq(i), (wins + 40 * base) / (n + 40))
    return result


def orderbook(calls: pd.DataFrame, depth: pd.DataFrame) -> pd.DataFrame:
    """As-of join by actual receipt time, with prior-only cutoffs, for a single coin."""
    book = depth.sort_values("seen").copy()
    burst = book.imbalance.abs()
    book["imb_limit"] = burst.shift().rolling(720, min_periods=120).quantile(0.9)
    book["spread_limit"] = book.spread_bp.shift().rolling(720, min_periods=120).quantile(0.9)
    out = pd.merge_asof(
        calls.sort_values("origin"),
        book,
        left_on="origin",
        right_on="seen",
        tolerance=60.0,
        allow_exact_matches=False,
    )
    out = out.dropna(subset=["imb_limit", "spread_limit", "spread_bp", "imbalance"])
    extreme = (out.imbalance.abs() > out.imb_limit) | (out.spread_bp > out.spread_limit)
    odds_factor = np.where(extreme, 1.5, 1.0)
    out["book"] = out.surge * odds_factor / (1 - out.surge + out.surge * odds_factor)
    return out


def predict_breakout(
    bars: dict[str, pd.DataFrame], horizon: str, origin: pd.Timestamp
) -> list[dict[str, object]]:
    """Frozen 2026 research forecast from synchronized UTC close-indexed spot bars."""
    import json
    from pathlib import Path

    import lightgbm as lgb

    from wintrader import pulse, range_trial, surge

    if horizon not in range_trial.FRAMES or origin.tz is None:
        raise ValueError("Expected an adaptive-1 horizon and timezone-aware origin")
    origin = origin.tz_convert("UTC")
    step = pd.Timedelta(seconds=pulse.STEPS[horizon])
    if origin.year != 2026 or origin.floor(step) != origin:
        raise ValueError("Only aligned 2026 origins are supported by this frozen model")
    idx = pd.date_range(end=origin, periods=722, freq=step)
    aligned = {}
    for pair in surge.PAIRS:
        b = bars[pair].reindex(idx)[["high", "low", "close", "volume", "buy", "quote"]]
        if (
            not np.isfinite(b.to_numpy()).all()
            or (b.low <= 0).any()
            or not b.close.between(b.low, b.high).all()
            or (b.quote < 0).any()
            or not b.buy.between(0, b.volume).all()
        ):
            raise ValueError(f"Missing or invalid closed candles for {pair}")
        aligned[pair] = b
    market = pd.DataFrame({p: v.close for p, v in aligned.items()})
    root = Path("results/magnitude/models")
    model = lgb.Booster(model_file=str(root / f"{horizon}.txt"))
    gates = json.loads((root / f"{horizon}.json").read_text(encoding="utf8"))
    rows = []
    for i, pair in enumerate(surge.PAIRS):
        b = aligned[pair]
        x = features(b, market, pair, i)[MODELS["combined"]].tail(1)
        prob = float(model.predict(x, validate_features=True, num_threads=1)[0])
        low, high = range_trial.adaptive_range(b.close)
        regular, selective = gates[pair]
        rows.append(
            dict(
                pair=pair,
                horizon=horizon,
                origin=origin.isoformat(),
                target=(origin + step).isoformat(),
                version=VERSION,
                low=low,
                high=high,
                probability_outside=prob,
                standard=prob > regular,
                selective=prob > selective,
            )
        )
    return rows
