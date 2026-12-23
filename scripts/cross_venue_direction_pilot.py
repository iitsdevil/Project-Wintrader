"""Frozen cross-venue pilot; read pre-authorized local archives and print aggregates."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import warnings
import zipfile

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

PAIRS = ("BTC", "SOL")
MINUTE = pd.Timedelta(minutes=1)
LOW, SPLIT, HIGH = map(lambda s: pd.Timestamp(s, tz="UTC"),
                       ("2025-07-01", "2025-10-01", "2026-01-01"))
ROOT = Path(os.environ.get("WINTRADER_CROSS_VENUE_DIR") or
            Path(os.environ["LOCALAPPDATA"]) / "Temp" / "wintrader-crossvenue-2025")
BASE_FEATS = ["sol", "bn_ret5", "bn_ret30", "bn_vol30"]


def check_open(t, lo, hi):
    if t.hasnans or not ((lo <= t) & (t < hi)).all() or not (t == t.floor("min")).all():
        raise ValueError("Unapproved or off-grid source bar opens")


def scrub(x):
    ok = x.apply(np.isfinite).all(axis=1) & x.gt(0.0).all(axis=1)
    return x.where(ok)


def dedup(x):
    repeat = x.index.duplicated(keep=False)
    if repeat.any() and x.loc[repeat].groupby(level=0).nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting duplicate bars")
    return x[~x.index.duplicated(keep="first")].sort_index()


def raw_bn(pair):
    frames, meta = [], []
    for m in range(7, 13):
        lo = pd.Timestamp(2025, m, 1, tz="UTC")
        hi = lo + pd.offsets.MonthBegin()
        ident = pair + "USDT"
        name = f"{ident}-1m-2025-{m:02}.zip"
        raw = (Path("data/minutes") / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        local_checksum = Path("data/minutes") / (name + ".CHECKSUM")
        if local_checksum.exists() and local_checksum.read_text().split()[0].lower() != digest:
            raise ValueError("Binance published checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            only = f"{ident}-1m-2025-{m:02}.csv"
            if z.namelist() != [only]:
                raise ValueError(f"Unexpected Binance member in {name}")
            with z.open(only) as f:
                x = pd.read_csv(f, header=None, usecols=[0, 1, 2, 3, 4, 5])
        t = pd.DatetimeIndex(pd.to_datetime(x.pop(0), unit="us", utc=True))
        check_open(t, lo, hi)
        x.columns = ["open", "high", "low", "close", "vol"]
        x.index = t + MINUTE
        frames.append(x)
        meta.append(dict(symbol=ident,
                         source=f"https://data.binance.vision/data/spot/monthly/klines/{ident}/1m/{name}",
                         first_utc_open=t.min().isoformat(), last_utc_open=t.max().isoformat(),
                         rows=len(x), sha256=digest, source_timestamp_unit="us",
                         published_checksum=local_checksum.exists()))
    return scrub(dedup(pd.concat(frames))).close, meta


def raw_okx(pair, manifest):
    ident = f"{pair}-USDT"
    rows = [r for r in manifest if r["symbol"] == ident]
    if len(rows) != 35:
        raise ValueError("Missing official OKX manifest partitions")
    frames = []
    for r in rows:
        lo = pd.Timestamp(r["open_min_utc"])
        hi = pd.Timestamp(r["open_max_exclusive_utc"])
        if not LOW <= lo < hi <= HIGH:
            raise ValueError("Manifest outside approved dates")
        raw = (ROOT / r["filename"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["sha256"]:
            raise ValueError("OKX archive checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if len(z.namelist()) != 1:
                raise ValueError("Unexpected OKX ZIP entries")
            with z.open(z.namelist()[0]) as f:
                x = pd.read_csv(f)
        if not x["instrument_name"].eq(ident).all() or not x["confirm"].eq(1).all():
            raise ValueError("Wrong instrument or unconfirmed candles")
        t = pd.DatetimeIndex(pd.to_datetime(x["open_time"], unit="ms", utc=True))
        check_open(t, lo, hi)
        r.update(first_utc_open=t.min().isoformat(), last_utc_open=t.max().isoformat(),
                 rows=len(x), source_timestamp_unit="ms")
        x.index = t + MINUTE
        frames.append(x[["open", "high", "low", "close", "vol"]])
    return scrub(dedup(pd.concat(frames))).close


def align(bn, ok, pair, start, end):
    grid = pd.date_range(start+MINUTE, end, freq="1min")
    p = bn.reindex(grid)
    q = ok.reindex(grid)
    b = np.log(p)
    o = np.log(q)
    r5 = b.diff(5).shift(1)
    out = pd.DataFrame({
        "sol": 1 if pair == "SOL" else 0,
        "bn_ret5": r5,
        "bn_ret30": b.diff(30).shift(1),
        "bn_vol30": b.diff().pow(2).rolling(30).sum().pow(0.5).shift(1),
        "divergence": o.diff(5).shift(1) - r5,
        "y": p.shift(-15).gt(p).astype("int8"),
    }, index=grid)
    eligible = ((grid.minute % 15 == 0) & (grid >= start+32*MINUTE) & (grid+15*MINUTE < end))
    input_bn = p.rolling(31).count().shift(1).eq(31)
    input_okx = q.rolling(6).count().shift(1).eq(6)
    label_bn = p.rolling(17).count().shift(-15).eq(17)
    paired = eligible & input_bn & input_okx & label_bn
    expected = int(eligible.sum())
    report = dict(pair=pair, opportunities=expected, paired=int(paired.sum()),
                  coverage=float(paired.sum())/expected,
                  missing_bn_input=int((eligible & ~input_bn).sum()),
                  missing_okx_input=int((eligible & ~input_okx).sum()),
                  missing_bn_label=int((eligible & ~label_bn).sum()))
    return out.loc[paired].assign(pair=pair), report


def synthetic_alignment():
    t = pd.date_range(LOW+MINUTE, LOW+pd.Timedelta(days=1), freq="1min")
    p = pd.Series(100.0 + np.arange(len(t), dtype=float)/100, index=t)
    q = p.copy()
    expect = LOW+pd.Timedelta(minutes=45)
    one, _ = align(p, q, "BTC", LOW, LOW+pd.Timedelta(days=1))
    # At issue T, the OKX bar closing at T was not yet available.
    q.loc[expect] = np.nan
    late, _ = align(p, q, "BTC", LOW, LOW+pd.Timedelta(days=1))
    pd.testing.assert_series_equal(one.loc[expect], late.loc[expect])
    q.loc[expect-MINUTE] = np.nan
    missing, _ = align(p, q, "BTC", LOW, LOW+pd.Timedelta(days=1))
    assert expect not in missing.index


def fit_and_predict(train, test, names):
    x_fit = train[names].copy()
    x_eval = test[names].copy()
    scale = names[1:]
    mean = x_fit[scale].mean()
    sd = x_fit[scale].std(ddof=0)
    std = sd.mask(sd.eq(0), 1.0)
    x_fit[scale] = ((x_fit[scale]-mean)/std).mask(sd.eq(0), 0.0, axis=1)
    x_eval[scale] = ((x_eval[scale]-mean)/std).mask(sd.eq(0), 0.0, axis=1)
    weights = len(train)/(2*train.groupby("pair")["y"].transform("size"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, tol=1e-8)
        clf.fit(x_fit, train.y, sample_weight=weights)
    return clf.predict_proba(x_eval)[:, 1]


def metrics(y, p):
    used = np.clip(p, 1e-6, 1-1e-6)
    correct = int(((p >= .5) == y).sum())
    return dict(accuracy=correct/len(y), correct=correct, brier=float(((p-y)**2).mean()),
                logloss=float(-(y*np.log(used)+(1-y)*np.log1p(-used)).mean()),
                p_up_base=float(y.mean()), n=len(y))


def score(train, test):
    test = test.assign(p_a=fit_and_predict(train, test, BASE_FEATS),
                       p_b=fit_and_predict(train, test, BASE_FEATS+["divergence"]))
    test["delta"] = (test.p_a-test.y)**2 - (test.p_b-test.y)**2
    views = {}
    for pair in PAIRS:
        rows = test[test.pair.eq(pair)]
        views[pair] = {k: metrics(rows.y, rows[p]) for k, p in [("base","p_a"),("okx","p_b")]}
    gains = test.groupby("pair").delta.mean()
    daily = (test.assign(day=test.index.normalize()).groupby(["day","pair"]).delta.agg(["sum","size"])
             .unstack("pair").reindex(pd.date_range(SPLIT, HIGH, inclusive="left", freq="D")).fillna(0))
    sums = daily["sum"][list(PAIRS)].to_numpy()
    counts = daily["size"][list(PAIRS)].to_numpy()
    n_days = len(daily)
    rng = np.random.default_rng(20261216)
    n_blocks = (n_days+6)//7
    ids = (rng.integers(n_days, size=(2000,n_blocks,1))+np.arange(7)) % n_days
    flat = ids.reshape(2000,-1)[:,:n_days]
    summed, counted = sums[flat].sum(axis=1), counts[flat].sum(axis=1)
    if (counted<=0).any():
        raise ValueError("A day bootstrap replicate lacked a pair")
    distribution = (summed/counted).mean(axis=1)
    ci = np.quantile(distribution,[.025,.975])
    log_delta = float(np.mean([v["base"]["logloss"]-v["okx"]["logloss"] for v in views.values()]))
    pool = {mode:{key:float(np.mean([v[mode][key] for v in views.values()]))
                  for key in ("accuracy", "brier", "logloss", "p_up_base")}
            for mode in ("base", "okx")}
    verdict = bool(gains.mean()>=.002 and gains.ge(0).all() and ci[0]>0 and log_delta>=0)
    return dict(by_pair=views, pooled=pool, gain_by_pair=gains.to_dict(),
                pooled_gain=gains.mean(), CI_95=list(ci), log_loss_improvement=log_delta,
                prereg_pass=verdict)


def main():
    synthetic_alignment()
    print("synthetic time-gating and missing-input test passed", flush=True)
    manifest = json.loads((ROOT/"MANIFEST.json").read_text(encoding="utf-8"))
    bn_meta, training, test, coverage = [], [], [], []
    for pair in PAIRS:
        p, meta = raw_bn(pair)
        bn_meta.extend(meta)
        q = raw_okx(pair, manifest)
        for cases, start, end, label in ((training, LOW, SPLIT, "train"),
                                         (test, SPLIT, HIGH, "test")):
            data, row = align(p, q, pair, start, end)
            cases.append(data)
            coverage.append({"split":label, **row})
        print("checked source times",pair,"Binance",len(p),"OKX",len(q),flush=True)
    out = ROOT/"AUDITED_MANIFEST.json"
    audit = dict(binance=bn_meta, okx=manifest)
    if out.exists():
        if json.loads(out.read_text(encoding="utf-8")) != audit:
            raise ValueError("Existing audited manifest does not match the input bytes")
    else:
        with out.open("x", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
    common = set(test[0].index.normalize()) & set(test[1].index.normalize())
    print("COVERAGE",json.dumps(coverage),"joint days",len(common),flush=True)
    if any(x["coverage"]<.85 for x in coverage) or len(common)<75:
        print("INCONCLUSIVE: preregistration coverage gate failed")
        return
    train, test = pd.concat(training), pd.concat(test)
    print("METRICS",json.dumps(score(train,test)),flush=True)


if __name__=="__main__":
    main()
