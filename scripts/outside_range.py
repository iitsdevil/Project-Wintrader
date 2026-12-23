"""Do options prices or announcement dates improve the learned price range?

Rules: docs/RESEARCH_LOG.md, 2026-12-22. Each step is run once per timeframe:
  python scripts/outside_range.py choose 4h    July to December 2024
  python scripts/outside_range.py decide 4h    2025-01 to 2026-02-13, only if choose passed
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import learned_range as study  # noqa: E402
import minute_range_model as mr  # noqa: E402

from wintrader import keeper, pulse, range_trial  # noqa: E402
from wintrader import learned_range as lr  # noqa: E402

OUT, CACHE = Path("results/outside_range"), Path("reports/outside_range")
OPTIONS = ["dvol", "dvol1", "dvol24"]
DATES = [f"{what}_{kind}" for kind in ("fed", "cpi") for what in ("inside", "to", "since")]
CANDIDATES = {"options": OPTIONS, "dates": DATES, "both": OPTIONS + DATES}
CAP, YEAR = 168.0, 365 * 86400
NEED_GB = {"4h": 3.5, "1h": 3.5, "15m": 4.5, "5m": 6.0}


def announcements() -> dict[str, np.ndarray]:
    """Time of each scheduled announcement in seconds, from New York local time."""
    saved = json.loads((OUT / "dates.json").read_text(encoding="utf8"))
    out = {}
    for kind in ("fed", "cpi"):
        local = pd.to_datetime([f"{d} {saved[kind]['time']}" for d in saved[kind]["dates"]])
        utc = local.tz_localize("America/New_York").tz_convert("UTC")
        out[kind] = np.array([int(t.timestamp()) for t in utc], dtype=np.int64)
    return out


def options(close: pd.Series, dvol: pd.Series, step: int) -> pd.DataFrame:
    """``dvol`` is indexed by the time its hour closed. The newest one at or before each close."""
    past = pd.DataFrame({"now": dvol, "h1": dvol.shift(1), "h24": dvol.shift(24)})
    at = past.reindex(close.index, method="ffill", limit=None)
    age = close.index.to_numpy() - pd.Series(dvol.index, dvol.index).reindex(
        close.index, method="ffill").to_numpy(dtype=float)
    at = at.where(pd.Series(age < 3600, close.index), axis=0)
    # A yearly standard deviation in percent, as the mean size of one move of this length.
    move = at.now / 100 * np.sqrt(step / YEAR) * np.sqrt(2 / np.pi)
    return pd.DataFrame({"dvol": np.log((move / lr.base_scale(close)).clip(0.02, 50)),
                         "dvol1": np.log(at.now / at.h1), "dvol24": np.log(at.now / at.h24)})


def dates(index: pd.Index, step: int, events: dict[str, np.ndarray]) -> pd.DataFrame:
    """For the candle that opens at each close: is an announcement inside it, and how far off."""
    t = index.to_numpy(dtype=np.int64)
    f = pd.DataFrame(index=index)
    for kind, e in events.items():
        i = np.searchsorted(e, t, side="left")  # first announcement at or after the open
        edge = np.concatenate([[-(10**12)], e, [10**12]])
        to, since = (edge[i + 1] - t) / 3600, (t - edge[i]) / 3600
        f[f"inside_{kind}"] = (to < step / 3600).astype(float)
        f[f"to_{kind}"] = np.minimum(to, CAP)
        f[f"since_{kind}"] = np.minimum(since, CAP)
    return f


def features(b: pd.DataFrame, pair: str, h: str, dvol: pd.Series, events: dict[str, np.ndarray]
             ) -> pd.DataFrame:
    """Every input. A row missing any of them is dropped for all models, so rows are the same."""
    step = pulse.STEPS[h]
    f = pd.concat([lr.features(b, pair, h), options(b.close, dvol, step),
                   dates(b.index, step, events)], axis=1)
    return f.where(f.notna().all(axis=1))


def columns(name: str, f: pd.DataFrame) -> list[str]:
    own = [c for c in f.columns if c not in OPTIONS + DATES]
    return own + CANDIDATES.get(name, [])


def load(h: str) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    dvol = pd.read_parquet("data/outside/dvol_btc_1h.parquet").close
    events = announcements()
    data = {p: (b, features(b, p, h, dvol, events)) for p, b in study.stored(h).items()}
    for b, f in data.values():
        assert max(b.index.max(), f.index.max(), dvol.index.max()) <= study.DECIDE[1]
    return data


def train(data: dict[str, tuple[pd.DataFrame, pd.DataFrame]], names: list[str], h: str, end: int,
          folder: Path) -> None:
    """Rows whose next candle, the target, had closed before ``end``."""
    xs, ys = [], []
    for b, f in data.values():
        keep = b.index < end
        d = f[keep].assign(y=lr.ratio_target(b.close[keep])).dropna()
        xs.append(d.drop(columns="y").astype(np.float32))
        ys.append(d.y)
    x, y = pd.concat(xs), pd.concat(ys)
    for name in names:
        study.fit("trees", x[columns(name, x)], y, h, folder / name)


def compare(data: dict[str, tuple[pd.DataFrame, pd.DataFrame]], name: str, h: str, folder: Path,
            start: int, end: int) -> pd.DataFrame:
    """The candidate ("new") and learned-1 trained on the same rows ("old")."""
    out = []
    for pair, (b, f) in data.items():
        d = pd.DataFrame({"pair": pair, "origin": b.index, "price": b.close,
                          "outcome": b.close.shift(-1), "event": f.inside_fed + f.inside_cpi})
        for side, model in (("old", "learned-1"), ("new", name)):
            r = mr.bounds(b.close, f[columns(model, f)], mr.load(h, folder / model))
            d[f"{side}_low"], d[f"{side}_high"] = r.low, r.high
        out.append(d.dropna())
    d = pd.concat(out)
    return d[(d.origin >= start) & (d.origin + pulse.STEPS[h] <= end)]


def choose(h: str) -> pd.DataFrame:
    data, folder = load(h), CACHE / "choose"
    train(data, ["learned-1", *CANDIDATES], h, study.CHOOSE[0], folder)
    rows = []
    for name in CANDIDATES:
        d = compare(data, name, h, folder, *study.CHOOSE)
        rows.append({"model": name, "horizon": h, **study.describe(d)})
    return pd.DataFrame(rows)


def decide(name: str, h: str) -> pd.DataFrame:
    data, folder = load(h), CACHE / "decide"
    train(data, ["learned-1", name], h, study.DECIDE[0], folder)
    d = compare(data, name, h, folder, *study.DECIDE)
    low = study.lower_bound(d, *study.DECIDE, q=0.005)
    rows = [{"slice": "all", **study.describe(d), "gain_low": low}]
    ok = (rows[0]["gain"] >= 0.01 and low > 0
          and rows[0]["width_new_pct"] <= 1.01 * rows[0]["width_old_pct"])
    for part, (a, z) in study.PARTS.items():
        rows.append({"slice": part, **study.describe(d[(d.origin >= a) & (d.origin < z)])})
        ok &= rows[-1]["gain"] > 0
    for pair, x in d.groupby("pair"):
        rows.append({"slice": pair, **study.describe(x)})
        ok &= rows[-1]["gain"] > 0 and 0.77 <= rows[-1]["inside_new"] <= 0.83
    width = (d.old_high - d.old_low) / d.price
    third = width.groupby(d.pair).rank(pct=True).mul(3).clip(upper=2.999).astype(int)
    for i, part in enumerate(("calm", "normal", "stormy")):
        rows.append({"slice": part, **study.describe(d[third == i])})
        ok &= 0.75 <= rows[-1]["inside_new"] <= 0.85
    if d.event.gt(0).any():  # reported, decides nothing
        rows.append({"slice": "announcement", **study.describe(d[d.event > 0])})
    return pd.DataFrame(rows).assign(model=name, horizon=h, passed=bool(ok))


def main() -> None:
    step, h = sys.argv[1], sys.argv[2]
    assert h in lr.FRAMES and set(range_trial.FRAMES) <= set(lr.FRAMES)
    path = OUT / f"{step}_{h}.csv"
    if path.exists():
        raise SystemExit(f"{path} exists: each step is run once")
    free = keeper.free_memory_gb()
    if free is not None and free < NEED_GB[h]:
        raise SystemExit(f"Only {free:.1f} GB of memory left, {NEED_GB[h]} needed. Nothing was run.")
    if step == "choose":
        out = choose(h)
    else:
        best = pd.read_csv(OUT / f"choose_{h}.csv").sort_values("gain").iloc[-1]
        if best.gain < 0.01:
            raise SystemExit(f"{h} stopped at the choosing step: best gain {best.gain:.2%}")
        out = decide(str(best.model), h)
    out.to_csv(path, index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
