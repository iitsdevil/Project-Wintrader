"""Weekly live report: how the served forecasts have done since they went live.

Everything is computed from the forecast ledger (``wintrader.ledger``): forecasts
written at issue time and outcomes recorded once. Nothing is re-scored.

Per served model: number of forecasts, live Brier score next to the backtest, a
calibration curve, q10-q90 coverage, and the volatility forecast's error next to the
naive (trailing) forecast.

**Backtest band.** A live sample of n forecasts is compared with what the walk-forward
backtest did over windows of the same length: the metric is computed on every
contiguous run of n out-of-sample backtest forecasts, and the band is the central 95%
of those values. Contiguous windows keep the overlap and autocorrelation of real
forecasts, which a formula for independent samples would ignore. No band is given
once the live sample is longer than a fifth of the backtest: the windows would then
mostly overlap and the band would be too narrow. A model is FLAGGED
when a live metric falls outside its band. Below ``min_effective_samples`` independent
forecasts nothing is flagged: the sample is too small to say anything.

The backtest predictions are development data (before the holdout). The holdout itself
is never read here.
"""

from __future__ import annotations

import html
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader import ledger, registry
from wintrader import metrics as M
from wintrader.config import AppConfig
from wintrader.data.ohlcv import load_ohlcv, timeframe_to_timedelta
from wintrader.evaluation.engine import (
    _run_path,
    current_cache_metadata,
    guard_cached_rows,
    naive_vol,
    reliability,
)
from wintrader.evaluation.report import _CSS, _JS, _Charts, badge, calibration_chart, num, pct, table
from wintrader.holdout import HoldoutAccessError, holdout_access, holdout_start
from wintrader.models.gbm import quantile_columns
from wintrader.monitor import alerts
from wintrader.store.base import Store

log = logging.getLogger(__name__)
PURPOSE = "weekly live report: prices for the naive volatility of backtest rows (no evaluation)"
Metric = Callable[[pd.DataFrame], float]


def metric_functions(cfg: AppConfig) -> dict[str, Metric]:
    qcols = quantile_columns(cfg.targets.quantiles)
    lo, hi = qcols[0], qcols[-1]

    def brier(f: pd.DataFrame) -> float:
        return M.brier(f["y_up"].to_numpy(), f["p_up"].to_numpy())

    def coverage(f: pd.DataFrame) -> float:
        return M.coverage(f["y_ret"].to_numpy(), f[lo].to_numpy(), f[hi].to_numpy())

    def vol_ratio(f: pd.DataFrame) -> float:
        """RMSE of the volatility forecast over RMSE of the naive one (< 1 is better)."""
        g = f.dropna(subset=["naive_vol", "y_vol"])
        if g.empty:
            return float("nan")
        naive = M.rmse(g["y_vol"].to_numpy(), g["naive_vol"].to_numpy())
        return M.rmse(g["y_vol"].to_numpy(), g["vol"].to_numpy()) / naive if naive > 0 else float(
            "nan")

    return {"brier": brier, "coverage": coverage, "vol_ratio": vol_ratio}


def window_band(frame: pd.DataFrame, n: int, fn: Metric, quantiles: tuple[float, float],
                min_windows: int, min_multiple: int = 5) -> tuple[float, float] | None:
    """Central band of ``fn`` over contiguous windows of ``n`` rows of ``frame``.

    None if the frame cannot supply ``min_windows`` windows, or is shorter than
    ``min_multiple`` x n: windows that long would nearly all overlap, and the band
    would be far too narrow."""
    if n < 1 or len(frame) - n + 1 < min_windows or len(frame) < min_multiple * n:
        return None
    step = max(1, min(n // 4, (len(frame) - n) // (4 * min_windows) or 1))
    values = np.array([fn(frame.iloc[s:s + n]) for s in range(0, len(frame) - n + 1, step)])
    values = values[np.isfinite(values)]
    if len(values) < min_windows:
        return None
    return float(np.quantile(values, quantiles[0])), float(np.quantile(values, quantiles[1]))


def backtest_frame(cfg: AppConfig, symbol: str, horizon: str,
                   close: pd.Series) -> pd.DataFrame | None:
    """The walk-forward predictions the model was validated on (development rows only),
    with the naive volatility forecast added. None if they are not cached here."""
    path = _run_path(cfg, symbol, horizon, cfg.backtest.primary.window, "preds")
    if current_cache_metadata(cfg, symbol) is None or not Path(path).exists():
        return None
    frame = pd.read_parquet(path)
    try:
        guard_cached_rows(cfg, frame, horizon)
    except HoldoutAccessError:
        log.warning("Skipping %s %s backtest band: cache crosses the cutoff", symbol, horizon)
        return None
    frame = frame.dropna(subset=["y_ret"])
    h = cfg.targets.horizons[horizon]
    base = timeframe_to_timedelta(cfg.data.base_timeframe)
    dev = close[close.index + base < holdout_start(cfg)]
    return frame.assign(naive_vol=naive_vol(dev, h, cfg).reindex(frame.index))


def model_entry(cfg: AppConfig, store: Store, symbol: str, horizon: str,
                bundle: registry.ModelBundle, close: pd.Series,
                now: pd.Timestamp) -> dict[str, Any]:
    r = cfg.monitoring.live_report
    h = bundle.h
    book = ledger.read_ledger(store, symbol, horizon)
    book = book if book is not None else pd.DataFrame()
    done = ledger.resolved(book) if len(book) else book
    week = book[book["available_time"] >= now - pd.Timedelta(days=7)] if len(book) else book
    entry: dict[str, Any] = {
        "symbol": symbol, "horizon": horizon, "version": bundle.version,
        "forecasts": len(book), "forecasts_7d": len(week), "resolved": len(done),
        "n_effective": len(done) / h, "flags": [], "band": {}, "live": {},
        "backtest": {"brier": bundle.validation["brier"],
                     "coverage": bundle.validation["coverage"],
                     "vol_ratio": bundle.validation["vol_rmse"] / bundle.validation[
                         "vol_rmse_naive"]},
        "enough": len(done) / h >= r.min_effective_samples,
        "reliability": [],
    }
    if done.empty:
        return entry
    fns = metric_functions(cfg)
    entry["live"] = {name: fn(done) for name, fn in fns.items()}
    entry["live"]["brier_base"] = M.brier(done["y_up"].to_numpy(), done["base_p_up"].to_numpy())
    entry["live"]["accuracy"] = M.accuracy(done["y_up"].to_numpy(), done["p_up"].to_numpy())
    if len(done) >= 5 * r.bins:
        entry["reliability"] = reliability(done, r.bins).to_dict("records")
    bt = backtest_frame(cfg, symbol, horizon, close)
    entry["band_available"] = bt is not None
    if bt is None or not entry["enough"]:
        return entry
    for name, fn in fns.items():
        band = window_band(bt, len(done), fn, (r.band[0], r.band[1]), r.min_windows)
        if band is not None:
            entry["band"][name] = band
    live, band = entry["live"], entry["band"]
    if "brier" in band and live["brier"] > band["brier"][1]:
        entry["flags"].append(f"Brier {live['brier']:.4f} is worse than the backtest band "
                              f"(up to {band['brier'][1]:.4f})")
    if "coverage" in band and not band["coverage"][0] <= live["coverage"] <= band["coverage"][1]:
        entry["flags"].append(
            f"q10-q90 coverage {live['coverage']:.1%} is outside the backtest band "
            f"({band['coverage'][0]:.1%} to {band['coverage'][1]:.1%})")
    if "vol_ratio" in band and live["vol_ratio"] > band["vol_ratio"][1]:
        entry["flags"].append(
            f"volatility error is {live['vol_ratio']:.2f}x the naive forecast's, worse than "
            f"the backtest band (up to {band['vol_ratio'][1]:.2f}x)")
    return entry


def build(cfg: AppConfig, store: Store, now: pd.Timestamp | None = None) -> dict[str, Any]:
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    models = []
    for symbol in cfg.data.symbols:
        try:
            with holdout_access(cfg, PURPOSE, daily=True):
                close = load_ohlcv(store, cfg.data.exchange, symbol,
                                   cfg.data.base_timeframe)["close"]
        except FileNotFoundError:
            continue
        for horizon in cfg.production.horizons:
            bundle = registry.load(cfg, symbol, horizon, registry.CHAMPION)
            if bundle is not None:
                models.append(model_entry(cfg, store, symbol, horizon, bundle, close, now))
    return {"generated": now.isoformat(timespec="seconds"),
            "live_since": cfg.evaluation.holdout_end, "models": models,
            "flagged": [f"{m['symbol']} {m['horizon']}" for m in models if m["flags"]]}


# ------------------------------------------------------------------------------ output


def _band(m: dict[str, Any], key: str, fmt: Callable[[Any], str]) -> str:
    band = m["band"].get(key)
    return "–" if band is None else f"{fmt(band[0])} to {fmt(band[1])}"


def _status(m: dict[str, Any]) -> str:
    if not m["resolved"]:
        return "no outcome yet"
    if not m["enough"]:
        return "too few to judge"
    if not m["band"]:
        return "no backtest band"
    return "FLAGGED" if m["flags"] else "within band"


def summary_lines(report: dict[str, Any]) -> list[str]:
    """The Telegram message: one line per served model."""
    lines = []
    for m in report["models"]:
        live = m["live"]
        detail = (f"Brier {live['brier']:.4f} (backtest {m['backtest']['brier']:.4f}), "
                  f"coverage {live['coverage']:.0%}" if live else "no outcomes yet")
        lines.append(f"{m['symbol']} {m['horizon']}: {m['resolved']} resolved of "
                     f"{m['forecasts']} forecasts, {detail}. {_status(m)}")
        lines += [f"  FLAG: {flag}" for flag in m["flags"]]
    return lines or ["no served model"]


def render(report: dict[str, Any], cfg: AppConfig) -> str:
    r = cfg.monitoring.live_report
    charts = _Charts()
    rows, sections = [], []

    def ratio(v: Any) -> str:
        return "–" if v is None or not np.isfinite(v) else f"{v:.2f}x"

    for m in report["models"]:
        live, bt = m["live"], m["backtest"]
        status = _status(m)
        rows.append([
            html.escape(f"{m['symbol']} {m['horizon']}"), f"v{m['version']}",
            str(m["forecasts"]), str(m["forecasts_7d"]), str(m["resolved"]),
            num(m["n_effective"], 0),
            num(live.get("brier"), 4), num(bt["brier"], 4), _band(m, "brier", lambda v: num(v, 4)),
            pct(live.get("coverage")), _band(m, "coverage", pct),
            ratio(live.get("vol_ratio")), ratio(bt["vol_ratio"]),
            badge(not m["flags"], status, "flagged") if status in ("within band", "FLAGGED")
            else html.escape(status),
        ])
        parts = [f"<h3>{html.escape(m['symbol'])} {html.escape(m['horizon'])} "
                 f"(model v{m['version']})</h3>"]
        if m["flags"]:
            parts.append("<ul>" + "".join(f"<li><strong>Flag:</strong> {html.escape(f)}</li>"
                                          for f in m["flags"]) + "</ul>")
        if m["reliability"]:
            spec = calibration_chart(pd.DataFrame(m["reliability"]),
                                     f"{m['symbol']} {m['horizon']} live calibration")
            parts.append(charts.add(spec, "Predicted P(up) against the observed share of up "
                                          f"moves, {m['resolved']} live forecasts."))
        else:
            parts.append(f"<p>Calibration curve: needs at least {5 * r.bins} resolved "
                         f"forecasts ({m['resolved']} so far).</p>")
        if live:
            parts.append(
                f"<p>Live accuracy {pct(live['accuracy'])}; Brier {num(live['brier'], 4)} "
                f"against {num(live['brier_base'], 4)} for the base rate.</p>")
        sections.append("".join(parts))
    headers = ["Model", "Version", "Forecasts", "Last 7 days", "Resolved", "Independent",
               "Brier live", "Brier backtest", "Backtest band", "Coverage live", "Backtest band",
               "Vol error vs naive, live", "backtest", "Status"]
    flagged = report["flagged"]
    verdict = (f'<p class="verdict bad"><strong>{len(flagged)} model(s) flagged:</strong> '
               f'{html.escape(", ".join(flagged))}.</p>' if flagged else
               '<p class="verdict">No model is flagged.</p>')
    chart_json = json.dumps(charts.specs, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wintrader live report</title><style>{_CSS}</style></head><body><main>
<h1>Wintrader live report</h1>
<p class="sub">Forecasts made in production since {html.escape(report['live_since'])}, scored
from the forecast ledger. Generated {html.escape(report['generated'])}. Probabilistic forecasts,
not advice; no model has a demonstrated trading edge.</p>
{verdict}
{table(headers, rows, left=2)}
<p>"Independent" is resolved forecasts divided by the horizon in bars: overlapping forecasts
are not independent. Nothing is judged below {r.min_effective_samples:g} independent forecasts.
"Vol error vs naive" is the RMSE of the volatility forecast over that of trailing volatility;
below 1.00x the model is better.</p>
{''.join(sections)}
<h2>Method</h2>
<ul>
<li>Every number comes from the ledger: a forecast is written when it is issued and never
changed; its outcome is recorded once, when the horizon has passed.</li>
<li>Backtest band: the same metric on every contiguous window of the same number of
out-of-sample walk-forward forecasts; the band is the central
{100 * (r.band[1] - r.band[0]):.0f}% of those values. A live value outside it is flagged.</li>
<li>The backtest is development data only. The final-test holdout
({html.escape(cfg.evaluation.holdout_start)} to {html.escape(cfg.evaluation.holdout_end)}) is
not used.</li>
</ul>
</main><script type="application/json" id="chart-data">{chart_json}</script>
<script>{_JS}</script></body></html>"""


def run(cfg: AppConfig, store: Store, now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Build the report, save it as HTML (dated and ``latest.html``) and JSON, and send
    the summary and the file to the configured alert channels."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    report = build(cfg, store, now)
    out_dir = Path(cfg.monitoring.live_report.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    page = render(report, cfg)
    path = out_dir / f"live_report_{now:%Y-%m-%d}.html"
    for target in (path, out_dir / "latest.html"):
        target.write_text(page, encoding="utf-8", newline="\n")
    (out_dir / "latest.json").write_text(json.dumps(report, indent=1, default=str),
                                         encoding="utf-8")
    title = ("weekly live report: " + (f"{len(report['flagged'])} model(s) FLAGGED"
                                       if report["flagged"] else "no model flagged"))
    alerts.send(cfg.monitoring.alerts, f"live-report/{now:%Y-%m-%d}", title,
                summary_lines(report), now)
    alerts.send_document(cfg.monitoring.alerts, path, f"Wintrader live report {now:%Y-%m-%d}")
    report["path"] = str(path)
    log.info("live report written to %s", path)
    return report
