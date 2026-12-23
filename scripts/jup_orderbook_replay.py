"""One fixed OKX spot-book experiment, matching docs/JUP_ORDERBOOK_PREFLIGHT.md.

No network, raw archive downloads, ledger writes, trading, or model promotion.
Only local, normalized UTC-daily CSV inputs are read, with only 2025-07-01
through 2025-12-31 filenames constructed. Files must be from OKX spot (not
Binance or swaps). Example command:

    python -B scripts/jup_orderbook_replay.py --data-dir <local-research-dir>
    python -B scripts/jup_orderbook_replay.py --self-test

Required files per available instrument/day (BTC-USDT, SOL-USDT, JUP-USDT):
  books/<instrument>-YYYY-MM-DD.csv
      instrument,decision_time,event_time,available_time,
      best_bid,best_ask,bid_qty_top5,ask_qty_top5,imbalance_top5
  candles/<instrument>-YYYY-MM-DD.csv
      instrument,open_time,close

Matching book and candle provenance manifest JSONs are both required. Use the standalone
400-level OKX archive extractor for books and native
complete one-minute OKX SPOT candles; no interpolation or file substitution.
Timestamp fields must use UTC ISO-8601 or Unix seconds/milliseconds. Book decision_time
is UTC minute boundary, available_time is event_time plus five seconds, and
only events 5-30 seconds old at decision time are admitted. These historical
timestamps do not prove local receipt or exchange sequence completeness.

The 0.5 classification cutoff is the primary direction diagnostic; for the
separate user's >=60% aspiration, also show JUP's pre-fixed p>=0.60 or p<=0.40
calls and the percentage of ALL scheduled JUP test origins they cover, with
paired week-bootstrap intervals. Count flats as misses in this secondary
diagnostic, never as correct downward calls. No tuning or claims about live
direction from this historical research. Zero traded trials.
"""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

PAIRS = ("BTC-USDT", "SOL-USDT", "JUP-USDT")
FIT_START = pd.Timestamp("2025-07-01", tz="UTC")
TEST_START = pd.Timestamp("2025-10-01", tz="UTC")
STOP = pd.Timestamp("2026-01-01", tz="UTC")
MINUTE = pd.Timedelta(minutes=1)
FIVE = pd.Timedelta(minutes=5)
BASE_COLUMNS = ["ret5", "ret30", "rv30"]
BOOK = "imbalance_top5"
BOOK_FIELDS = {
    "instrument", "decision_time", "event_time", "available_time", "best_bid", "best_ask",
    "bid_qty_top5", "ask_qty_top5", BOOK,
}


def stamps(values: pd.Series) -> pd.Series:
    s = values.astype(str)
    if s.str.fullmatch(r"[0-9]{13}").all():
        return pd.to_datetime(s.astype("int64"), utc=True, unit="ms")
    if s.str.fullmatch(r"[0-9]{10}").all():
        return pd.to_datetime(s.astype("int64"), utc=True, unit="s")
    if not s.str.contains(r"(?:Z|[+]00:00|\sUTC)$").all():
        raise ValueError("Timestamps must explicitly be UTC")
    return pd.to_datetime(s, utc=True, format="mixed")


def checked_daily(data: pd.DataFrame, pair: str, day: pd.Timestamp, kind: str) -> pd.DataFrame:
    required = BOOK_FIELDS if kind == "books" else {"instrument", "open_time", "close"}
    if not required <= set(data.columns) or data.empty or not data.instrument.eq(pair).all():
        raise ValueError(f"Missing/mismatched normalized input for {pair} {day.date()} {kind}")
    data = data.copy()
    key = "decision_time" if kind == "books" else "open_time"
    t = stamps(data[key])
    if (
        t.isna().any() or not t.is_monotonic_increasing or t.duplicated().any()
        or t.min() < day or t.max() >= day + pd.Timedelta(days=1)
        or not t.dt.floor("min").eq(t).all()
    ):
        raise ValueError(f"Invalid minute keys for {pair} {day.date()} {kind}")
    data.index = pd.DatetimeIndex(t)
    if kind != "books":
        v = pd.to_numeric(data.close).astype(float)
        if not np.isfinite(v).all() or not (v > 0).all():
            raise ValueError("Invalid OHLC closes")
        return v.to_frame("close")
    event = stamps(data.event_time)
    available = stamps(data.available_time)
    # 't' originally had the CSV positional index. Align it explicitly.
    age = t.set_axis(data.index) - event
    if (
        event.isna().any() or available.isna().any() or not event.is_monotonic_increasing
        or not event.dt.normalize().eq(day).all()
        or not (available - event).eq(pd.Timedelta(seconds=5)).all()
        or (age < pd.Timedelta(seconds=5)).any() or (age > pd.Timedelta(seconds=30)).any()
    ):
        raise ValueError("Unusable book availability/ordering")
    bid, ask, bid_q, ask_q, ratio = (
        pd.to_numeric(data[col]).to_numpy(dtype=float)
        for col in ("best_bid", "best_ask", "bid_qty_top5", "ask_qty_top5", BOOK)
    )
    if (
        not all(np.isfinite(x).all() for x in (bid, ask, bid_q, ask_q, ratio))
        or not ((bid > 0) & (ask > bid) & (bid_q > 0) & (ask_q > 0)).all()
        or not np.allclose(ratio, (bid_q - ask_q) / (bid_q + ask_q), rtol=0, atol=1e-7)
    ):
        raise ValueError("Invalid/crossed book or mismatch in displayed quantity imbalance")
    return pd.DataFrame({BOOK: ratio}, index=data.index)


def days():
    return pd.date_range(FIT_START, STOP, inclusive="left", freq="D")


def path_for(data_dir: Path, kind: str, pair: str, day: pd.Timestamp) -> Path:
    if (
        pair not in PAIRS or kind not in ("books", "candles")
        or not FIT_START <= day < STOP or day != day.normalize()
    ):
        raise ValueError("Selected source is outside the predeclared research whitelist")
    return data_dir / kind / f"{pair}-{day:%Y-%m-%d}.csv"


def manifest_for(path: Path) -> Path | None:
    options = [path.with_suffix(".manifest.json"), path.with_name(path.name + ".manifest.json")]
    if any(p.is_symlink() for p in options):
        raise ValueError(f"Refusing symlink manifest: {path.name}")
    files = [p for p in options if p.is_file()]
    if len(files) > 1:
        raise ValueError(f"Ambiguous manifest: {path.name}")
    return files[0] if files else None


def candle_manifest(info: dict, pair: str, day: pd.Timestamp) -> int:
    """Bind normalized UTC candles to the exact two native OKX UTC+8 ZIP dates."""
    next_day = day + pd.Timedelta(days=1)
    expected = {f"{d:%Y-%m-%d}": d for d in (day, next_day)}
    if (info.get("instrument") != pair or info.get("day_utc") != f"{day:%Y-%m-%d}"
        or type(info.get("rows")) is not int or not 1 <= info["rows"] <= 1440
        or not isinstance(info.get("sources"), list) or len(info["sources"]) != 2):
        raise ValueError("Candle manifest missing UTC-day provenance")
    seen = set()
    for record in info["sources"]:
        if not isinstance(record, dict):
            raise ValueError("Malformed candle source")
        label = str(record.get("archive_day_utcplus8", ""))
        d = expected.get(label[:10])
        if d is None or label != f"{d:%Y-%m-%d}T00:00:00+08:00" or label[:10] in seen:
            raise ValueError("Unexpected UTC+8 source date")
        seen.add(label[:10])
        source = urlsplit(str(record.get("source", "")))
        official_path = (f"/cdn/okex/traderecords/candlesticks/daily/{d:%Y%m%d}"
                         f"/{pair}-candlesticks-{d:%Y-%m-%d}.zip")
        if (source.scheme != "https" or source.netloc != "static.okx.com"
            or source.path != official_path or source.fragment
            or not re.fullmatch(r"[0-9a-fA-F]{64}", str(record.get("sha256", "")))
            or type(record.get("bytes")) is not int or record["bytes"] <= 0
            or type(record.get("rows")) is not int or not 1 <= record["rows"] <= 1440):
            raise ValueError("Invalid OKX candle source identity/hash")
    return info["rows"]


def read_daily(path: Path, pair: str, day: pd.Timestamp, kind: str) -> pd.DataFrame:
    if path.is_symlink() or path.stat().st_size > 2_000_000:
        raise ValueError(f"Unbounded or symlinked daily normalized input: {path.name}")
    manifest = manifest_for(path)
    if manifest is None or manifest.stat().st_size > 32_000:
        raise ValueError(f"Missing or oversized {kind} manifest: {path.name}")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if not isinstance(info, dict) or str(info.get("csv_sha256", "")).lower() != digest:
        raise ValueError(f"Normalized input manifest hash mismatch: {path.name}")
    expected_rows = None
    if kind == "books":
        expected = {"schema_version": 1, "instrument": pair, "utc_day": f"{day:%Y-%m-%d}",
                    "estimated_lag_ms": 5000, "max_quote_age_ms": 30000,
                    "archive_filename": f"{pair}-L2orderbook-400lv-{day:%Y-%m-%d}.tar.gz"}
        checks = ("sequence_verified", "checksum_verified", "receipt_time_observed")
        if (any(info.get(k) != v for k, v in expected.items())
            or not all(isinstance(info.get(k), bool) for k in checks)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", str(info.get("archive_sha256", "")))
        ):
            raise ValueError(f"Book manifest provenance mismatch: {path.name}")
    else:
        expected_rows = candle_manifest(info, pair, day)
    data = pd.read_csv(io.BytesIO(raw))
    if expected_rows is not None and len(data) != expected_rows:
        raise ValueError(f"Candle manifest row count mismatch: {path.name}")
    return checked_daily(data, pair, day, kind)


def inventory(data_dir: Path) -> dict:
    paths = {}
    for pair in PAIRS:
        for kind in ("books", "candles"):
            found = {}
            for day in days():
                path = path_for(data_dir, kind, pair, day)
                if path.is_symlink():
                    raise ValueError(f"Refusing symlink: {path.name}")
                if path.is_file() and manifest_for(path) is not None:
                    found[day] = path
            paths[pair, kind] = found
    complete_days = {}
    feasible = True
    for pair in PAIRS:
        usable = set(paths[pair, "books"]) & set(paths[pair, "candles"])
        fit_count = sum(d < TEST_START for d in usable)
        test_count = sum(d >= TEST_START for d in usable)
        fit_possible = fit_count / ((TEST_START - FIT_START).days)
        test_possible = test_count / ((STOP - TEST_START).days)
        feasible &= fit_possible >= 0.85 and test_possible >= 0.85
        complete_days[pair] = {d for d in usable if d >= TEST_START}
        print(f"{pair}: paired source files {fit_count} fit days, {test_count} test days")
    common_days = len(set.intersection(*complete_days.values()))
    if not feasible or common_days < 75:
        raise ValueError(
            f"INCONCLUSIVE: inventory cannot meet 85% per split and 75 common test days "
            f"({common_days} common file dates). No data files were opened or models fitted."
        )
    return paths


def pair_rows(candles: pd.Series, books: pd.Series, start: pd.Timestamp, stop: pd.Timestamp):
    # Candle stamps are open times; close at t becomes eligible as a feature at t+1m.
    minute = pd.date_range(start, stop, freq="min", inclusive="left")
    close = candles.reindex(minute)
    close.index += MINUTE
    log = np.log(close)
    ret = log.diff()
    grid = pd.date_range((start + 31 * MINUTE).ceil("5min"), stop - FIVE - MINUTE, freq="5min")
    b = pd.DataFrame({
        "ret5": (log.shift(1) - log.shift(6)).reindex(grid),
        "ret30": (log.shift(1) - log.shift(31)).reindex(grid),
        "rv30": ret.pow(2).rolling(30).sum().shift(1).reindex(grid),
        BOOK: books.reindex(grid),
        "current": close.reindex(grid),
        "future": close.shift(-5).reindex(grid),
        "prior": (log.shift(1) - log.shift(6)).reindex(grid),
    })
    complete_target = close.rolling(6).count().shift(-5).eq(6).reindex(grid)
    ok = np.isfinite(b).all(axis=1) & complete_target & (b.current > 0) & (b.future > 0)
    b = b[ok].copy()
    b["y"] = (b.future > b.current).astype(int)
    b["flat"] = b.future.eq(b.current)
    return grid, b


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    # Convex logistic fit, summed balanced-asset log loss + C=1 L2 on slopes.
    x = train[columns].to_numpy(dtype=float)
    counts = train.instrument.value_counts()
    w = train.instrument.map(len(train) / (len(PAIRS) * counts)).to_numpy(dtype=float)
    mu = np.average(x, axis=0, weights=w)
    sigma = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w)).clip(1e-12)

    def design(frame: pd.DataFrame) -> np.ndarray:
        asset = np.column_stack([frame.instrument.eq(pair) for pair in PAIRS]).astype(float)
        return np.column_stack((asset, (frame[columns].to_numpy(dtype=float) - mu) / sigma))

    z = design(train)
    y = train.y.to_numpy()
    penalty = np.r_[np.zeros(len(PAIRS)), np.ones(len(columns))]
    beta = np.zeros(z.shape[1])

    def pscore(logit):
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -40, 40)))

    def objective(coeff):
        eta = z @ coeff
        return float(w @ (np.logaddexp(0, eta) - y * eta) + 0.5 * penalty @ coeff**2)

    for _ in range(80):
        prob = pscore(z @ beta)
        grad = z.T @ (w * (prob - y)) + penalty * beta
        if np.max(np.abs(grad)) <= 1e-6:
            break
        hess = (z.T * (w * prob * (1 - prob))) @ z + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        old = objective(beta)
        for i in range(20):
            proposal = beta - step / 2**i
            if objective(proposal) <= old + 1e-10:
                beta = proposal
                break
        else:
            raise ValueError("Logistic line search did not converge")
    else:
        raise ValueError("Logistic fit did not converge")
    return pscore(design(test) @ beta)


def week_ci(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    week = frame[columns].resample("W-MON", label="left", closed="left").sum()
    week["n"] = frame[columns[0]].resample("W-MON", label="left", closed="left").count()
    week = week[week.n > 0]
    if len(week) < 2:
        return np.full((2, len(columns)), np.nan)
    r = np.random.default_rng(249).integers(len(week), size=(10_000, len(week)))
    sums = week[columns].to_numpy()[r].sum(axis=1)
    counts = week.n.to_numpy()[r].sum(axis=1)
    return np.quantile(sums / counts[:, None], [0.025, 0.975], axis=0)


def equal_asset_week_ci(frame: pd.DataFrame, column: str) -> tuple[float, np.ndarray]:
    """Matched candidate-vs-baseline asset means, with the same rows in the CI."""
    data = frame.sort_index()
    week = data.groupby(
        [pd.Grouper(freq="W-MON", label="left", closed="left"), "instrument"]
    )[column].agg(["sum", "count"]).unstack(fill_value=0)
    sums = week["sum"].reindex(columns=PAIRS, fill_value=0).to_numpy()
    counts = week["count"].reindex(columns=PAIRS, fill_value=0).to_numpy()
    if not (counts.sum(axis=0) > 0).all():
        raise ValueError("Missing paired asset origin(s)")
    point = float((sums.sum(axis=0) / counts.sum(axis=0)).mean())
    if len(week) < 2:
        return point, np.array([np.nan, np.nan])
    draw = np.random.default_rng(249).integers(len(week), size=(10_000, len(week)))
    draw_sum = sums[draw].sum(axis=1)
    draw_n = counts[draw].sum(axis=1)
    if (draw_n == 0).any():
        return point, np.array([np.nan, np.nan])
    return point, np.quantile((draw_sum / draw_n).mean(axis=1), [0.025, 0.975])


def replay(data_dir: Path) -> None:
    paths = inventory(data_dir)
    training = []
    testing = []
    common = []
    scheduled = {}
    for pair in PAIRS:
        series = {}
        for kind in ("books", "candles"):
            series[kind] = pd.concat([
                read_daily(path, pair, day, kind)
                for day, path in paths[pair, kind].items()
            ]).iloc[:, 0]
        for start, stop, texts, dest in [
            (FIT_START, TEST_START, "fit", training), (TEST_START, STOP, "test", testing),
        ]:
            # Trim each fold's raw inputs; no later folder can warm an earlier fold.
            subset = {name: s[(s.index >= start) & (s.index < stop)] for name, s in series.items()}
            grid, rows = pair_rows(subset["candles"], subset["books"], start, stop)
            print(f"{pair} {texts}: {len(rows)}/{len(grid)} eligible")
            if len(rows) / len(grid) < 0.85:
                raise ValueError("INCONCLUSIVE: actual paired-origin coverage below 85%; no fit")
            rows["instrument"] = pair
            dest.append(rows)
            if texts == "test":
                common.append(set(rows.index.normalize()))
                scheduled[pair] = len(grid)
    common_days = len(set.intersection(*common))
    common_origins = testing[0].index.intersection(testing[1].index).intersection(testing[2].index)
    if common_days < 75 or len(common_origins.normalize().unique()) < 75:
        raise ValueError("INCONCLUSIVE: fewer than 75 days with all-coin paired test origins; no fit")
    print("Historical archive replay only: modeled delay, not actual historical local receipts.")
    train = pd.concat(training).sort_index()
    test = pd.concat(testing).sort_index()
    test["baseline"] = fit_predict(train, test, BASE_COLUMNS)
    test["candidate"] = fit_predict(train, test, [*BASE_COLUMNS, BOOK])
    y = test.y
    p0 = test.baseline.clip(1e-12, 1 - 1e-12)
    p1 = test.candidate.clip(1e-12, 1 - 1e-12)
    test["brier_gain"] = (p0 - y) ** 2 - (p1 - y) ** 2
    test["log_gain"] = y * (np.log(p1) - np.log(p0)) + (1 - y) * (np.log1p(-p1) - np.log1p(-p0))
    groups = test.groupby("instrument")
    gains = groups[["brier_gain", "log_gain"]].mean()
    point, ci = equal_asset_week_ci(test, "brier_gain")
    print(f"Equal-asset Brier gain {point:+.6f}, paired week CI {ci}; "
          f"log-loss gain {gains.log_gain.mean():+.6f}")
    passed = (point >= 0.002 and (gains.brier_gain >= 0).all()
              and ci[0] > 0 and gains.log_gain.mean() >= 0)
    for pair, rows in groups:
        b, c = rows.baseline >= 0.5, rows.candidate >= 0.5
        base_rate = train.loc[train.instrument == pair, "y"].mean()
        reverse = rows.prior <= 0
        print(
            f"{pair}: Brier gain {rows.brier_gain.mean():+.6f}, "
            f"direction baseline {b.eq(rows.y).mean():.4f} candidate {c.eq(rows.y).mean():.4f}, "
            f"training prior-only {rows.y.eq(base_rate >= 0.5).mean():.4f}, "
            f"reversal {reverse.eq(rows.y).mean():.4f}; "
            f"test always-up {rows.y.mean():.4f}, always-non-up {1 - rows.y.mean():.4f}, "
            f"flats scored non-up {int(rows.flat.sum())}/{len(rows)}"
        )
        if pair != "JUP-USDT":
            continue
        calls = rows.candidate.ge(0.60) | rows.candidate.le(0.40)
        active = rows[calls]
        if active.empty:
            print("JUP fixed 60/40 confidence threshold: 0 calls / 0% coverage")
            continue
        hit = active.candidate.ge(0.5).eq(active.y) & ~active.flat
        base_hit = active.baseline.ge(0.5).eq(active.y) & ~active.flat
        detail = pd.DataFrame({"hit": hit.astype(int), "advantage": hit.astype(int) - base_hit.astype(int)})
        intervals = week_ci(detail, ["hit", "advantage"])
        coverage = len(active) / scheduled[pair]
        hit_gate = coverage >= 0.10 and intervals[0, 0] >= 0.60 and intervals[0, 1] > 0
        print(f"JUP fixed 60/40 calls {len(active)}, scheduled coverage {coverage:.4f}, "
              f"flats {active.flat.sum()}, hit {hit.mean():.4f}, matched baseline {base_hit.mean():.4f}, "
              f"hit CI {intervals[:, 0]}, advantage CI {intervals[:, 1]}, "
              f"secondary goal {'MET' if hit_gate else 'NOT MET'}")
    print(f"Primary research criterion {'MET' if passed else 'NOT MET'}. No live promotion.")


def self_test() -> None:
    # Synthetic only: exact stock imbalance, stale rejection, gaps and feature alignment.
    t = pd.Timestamp("2025-07-03 00:35", tz="UTC")
    day = t.normalize()
    q = pd.DataFrame([{
        "instrument": PAIRS[-1], "decision_time": t.isoformat(),
        "event_time": (t - 6 * pd.Timedelta(seconds=1)).isoformat(),
        "available_time": (t - pd.Timedelta(seconds=1)).isoformat(),
        "best_bid": 100.0, "best_ask": 101.0, "bid_qty_top5": 3.0, "ask_qty_top5": 1.0, BOOK: 0.5,
    }])
    book = checked_daily(q, PAIRS[-1], day, "books")[BOOK]
    t0 = t - 35 * MINUTE
    raw = pd.Series(
        np.arange(240, dtype=float) + 100,
        index=pd.date_range(t0, periods=240, freq="min"),
    )
    _, original = pair_rows(raw, book, t0, t0 + 240 * MINUTE)
    changed = raw.copy()
    changed.loc[t - MINUTE:] *= 0.1  # values closing at or after t must not alter t features
    _, other = pair_rows(changed, book, t0, t0 + 240 * MINUTE)
    pd.testing.assert_series_equal(original.loc[t, BASE_COLUMNS], other.loc[t, BASE_COLUMNS])
    broken = raw.drop(t - 10 * MINUTE)
    _, no_gap = pair_rows(broken, book, t0, t0 + 240 * MINUTE)
    if t in no_gap.index or original.loc[t, BOOK] != 0.5:
        raise AssertionError("A missing candle or book was accepted")
    for change in ({"available_time": (t + MINUTE).isoformat()}, {"best_ask": 99.0}):
        try:
            checked_daily(q.assign(**change), PAIRS[-1], day, "books")
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid archive row admitted")
    try:
        path_for(Path("."), "books", PAIRS[0], pd.Timestamp("2026-05-01", tz="UTC"))
    except ValueError:
        pass
    else:
        raise AssertionError("Nondevelopment date accepted")
    rng = np.random.default_rng(44)
    f = pd.DataFrame(rng.normal(size=(600, 4)), columns=[*BASE_COLUMNS, BOOK])
    f["instrument"] = np.repeat(PAIRS, 200)
    f["y"] = (f[BOOK] + rng.normal(0, 0.4, len(f)) > 0).astype(int)
    first = f.groupby("instrument").cumcount() < 160
    base = fit_predict(f[first], f[~first], BASE_COLUMNS)
    linked = fit_predict(f[first], f[~first], [*BASE_COLUMNS, BOOK])
    target = f[~first].y.to_numpy()
    if ((linked - target) ** 2).mean() >= ((base - target) ** 2).mean():
        raise AssertionError("Injected book signal failed")
    for age, valid in [(4, False), (5, True), (30, True), (31, False)]:
        event = t - pd.Timedelta(seconds=age)
        candidate = q.assign(event_time=event.isoformat(),
                             available_time=(event + pd.Timedelta(seconds=5)).isoformat())
        try:
            checked_daily(candidate, PAIRS[-1], day, "books")
        except ValueError:
            if valid:
                raise
        else:
            if not valid:
                raise AssertionError(f"Incorrectly accepted a {age}s-old book")
    # Prior CI used only the three common weeks, and was uniformly positive,
    # while the gate's point estimate used all 20. Keep the harder weeks in both.
    adversarial = []
    for w in range(20):
        for p, coin in enumerate(PAIRS):
            origin = day + pd.Timedelta(weeks=w, minutes=0 if w < 3 else p * 5)
            adversarial.append((origin, coin, 0.03 if w < 3 else -0.001))
    adversarial = pd.DataFrame(adversarial, columns=["origin", "instrument", "gain"]).set_index("origin")
    shared = adversarial.pivot(columns="instrument", values="gain").dropna().mean(axis=1).to_frame("gain")
    older = week_ci(shared, ["gain"])[:, 0]
    point, corrected = equal_asset_week_ci(adversarial, "gain")
    if not (point > 0.002 and older[0] > 0 and corrected[0] <= 0 < corrected[1]):
        raise AssertionError("Same-estimand cluster confidence regression")
    print("Synthetic smoke: candle lag, 4/5/30/31s book ages, guards, injected signal, CI false-pass regression pass.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.data_dir is None:
        parser.error("--data-dir required unless testing")
    try:
        replay(args.data_dir)
    except ValueError as exc:
        print(f"Stopped: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
