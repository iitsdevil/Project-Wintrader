"""The monitoring job: feed staleness, drift, live vs backtest, rollback, alerts.

Only predictions made in production (after the holdout window) are ever scored. A
rollback decision therefore rests on live data alone.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from wintrader import registry
from wintrader.backtest import funding_per_bar
from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.ingest import build_jobs
from wintrader.monitor import alerts
from wintrader.monitor.drift import feature_drift, prediction_drift
from wintrader.monitor.live import live_metrics, paper_trading, read_predictions, resolve
from wintrader.quality import quality_report
from wintrader.serve.service import latest_features
from wintrader.store.base import Store

log = logging.getLogger(__name__)


def feed_status(cfg: AppConfig, store: Store, now: pd.Timestamp) -> dict[str, Any]:
    report = quality_report(build_jobs(cfg), store, cfg.ingest.quality, now)
    bad = {name: (r.get("error") or f"stale: last value {r.get('age_hours')}h old")
           for name, r in report.items() if r.get("error") or r.get("stale")}
    return {"feeds": len(report), "stale_or_failed": bad}


def _performance_flags(live: dict[str, float], backtest: dict[str, Any],
                       cfg: AppConfig) -> list[str]:
    """Where live forecasts are worse than the walk-forward validation by more than
    the tolerance. Silent until enough live predictions have resolved."""
    m = cfg.monitoring
    if live.get("n_effective", 0) < m.min_effective_samples:
        return []
    flags = []
    if live["brier"] > backtest["brier"] + m.brier_tolerance:
        flags.append(f"Brier live {live['brier']:.4f} vs backtest {backtest['brier']:.4f}")
    if live["ece"] > backtest["ece"] + m.ece_tolerance:
        flags.append(f"calibration error live {live['ece']:.3f} vs backtest "
                     f"{backtest['ece']:.3f}")
    if live["acc"] < backtest["acc"] - m.accuracy_tolerance:
        flags.append(f"accuracy live {live['acc']:.1%} vs backtest {backtest['acc']:.1%}")
    nominal = backtest["coverage_nominal"]
    if abs(live["coverage"] - nominal) > 2 * cfg.production.gates.forecast.coverage_tolerance:
        flags.append(f"q10-q90 coverage live {live['coverage']:.1%} (target {nominal:.0%})")
    return flags


def _rollback_reason(cfg: AppConfig, store: Store, symbol: str, horizon: str, h: int,
                     close: pd.Series, promoted_at: str | None) -> str | None:
    """Reason to take the champion out of service, or None.

    The champion is compared on the predictions it made since its promotion with the
    previous model's shadow predictions on exactly the same bars; with no previous
    model, with the base-rate forecast."""
    rb = cfg.production.rollback
    champ = read_predictions(store, symbol, horizon, registry.CHAMPION)
    if champ is None:
        return None
    if promoted_at:
        champ = champ[champ["available_time"] >= pd.Timestamp(promoted_at)]
    champ = resolve(champ, close, h, cfg)
    if len(champ) / h < rb.min_effective_samples:
        return None
    brier = live_metrics(champ, h, cfg)["brier"]
    shadow = read_predictions(store, symbol, horizon, registry.PREVIOUS)
    if shadow is not None:
        both = resolve(shadow, close, h, cfg)
        both = both.loc[both.index.intersection(champ.index)]
        if len(both) / h >= rb.min_effective_samples:
            ref = live_metrics(both, h, cfg)["brier"]
            mine = live_metrics(champ.loc[both.index], h, cfg)["brier"]
            if mine > ref + rb.brier_margin:
                return (f"live Brier {mine:.4f} worse than the previous model's {ref:.4f} "
                        f"on the same {len(both)} predictions")
            return None
    base = live_metrics(champ, h, cfg)["brier_base"]
    if brier > base + rb.brier_margin:
        return (f"live Brier {brier:.4f} worse than the base rate {base:.4f} "
                f"on {len(champ)} predictions")
    return None


def _model_report(cfg: AppConfig, store: Store, symbol: str, horizon: str, x: pd.DataFrame,
                  close: pd.Series, funding: pd.Series | None) -> dict[str, Any] | None:
    m = cfg.monitoring
    bundle = (registry.load(cfg, symbol, horizon, registry.CHAMPION)
              or registry.load(cfg, symbol, horizon, registry.CANDIDATE))
    if bundle is None:
        return None
    role, h = bundle.alias or registry.CANDIDATE, bundle.h
    drift = feature_drift(bundle.reference, x[bundle.features].tail(m.window_bars),
                          m.psi_alert, m.ks_alert, m.psi_baseline_factor,
                          m.max_out_of_range)
    preds = read_predictions(store, symbol, horizon, role)
    out: dict[str, Any] = {
        "symbol": symbol, "horizon": horizon, "role": role, "version": bundle.version,
        "approved": bundle.approved,
        "feature_drift": {
            "drifted_share": float(drift["drifted"].mean()),
            "median_psi": float(drift["psi"].median()),
            "worst": drift.head(5)[["feature", "psi", "ks", "excess"]].round(3).to_dict("records"),
        },
        "alerts": [],
    }
    if out["feature_drift"]["drifted_share"] > m.max_drifted_share:
        out["alerts"].append(
            f"{out['feature_drift']['drifted_share']:.0%} of features drifted "
            f"(worst: {drift['feature'].iloc[0]}, PSI {drift['psi'].iloc[0]:.2f})")
    if preds is not None and len(preds):
        recent = preds["p_up"].tail(max(1, m.window_bars // h)).to_numpy()
        out["prediction_psi"] = prediction_drift(bundle.reference, recent)
        if len(recent) >= m.psi_bins * 5 and out["prediction_psi"] > m.prediction_psi_alert:
            out["alerts"].append(f"P(up) distribution shifted (PSI {out['prediction_psi']:.2f})")
        live = live_metrics(resolve(preds, close, h, cfg), h, cfg)
        out["live"] = {**live, **paper_trading(preds, close, h, cfg, funding)}
        out["backtest"] = {k: bundle.validation[k] for k in ("acc", "brier", "ece", "coverage")}
        out["alerts"] += _performance_flags(live, bundle.validation, cfg)
    if role == registry.CHAMPION:
        tags = registry.version_tags(cfg, symbol, horizon, int(bundle.version or 0))
        reason = _rollback_reason(cfg, store, symbol, horizon, h, close, tags.get("promoted_at"))
        if reason:
            now_serving = registry.rollback(cfg, symbol, horizon, reason)
            out["rolled_back"] = {"reason": reason, "now_serving": now_serving}
            out["alerts"].append(f"ROLLED BACK version {bundle.version}: {reason}; "
                                 f"now serving {now_serving or 'nothing'}")
    return out


def run(cfg: AppConfig, store: Store, now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Run every check, write the report, send alerts. Returns the report."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    report: dict[str, Any] = {"generated": now.isoformat(), "alert_channels": alerts.channels(),
                              "feeds": feed_status(cfg, store, now), "models": []}
    bad = report["feeds"]["stale_or_failed"]
    if bad:
        alerts.send(cfg.monitoring.alerts, "feeds", f"{len(bad)} data feed(s) stale or failing",
                    [f"{k}: {v}" for k, v in bad.items()], now)
    for symbol in cfg.data.symbols:
        try:
            x, inputs = latest_features(cfg, store, symbol)
        except FileNotFoundError as exc:
            report["models"].append({"symbol": symbol, "error": str(exc)})
            continue
        close = inputs.ohlcv["close"]
        rates = inputs.series.get("funding_rate")
        funding = None if rates is None or rates.empty else funding_per_bar(
            rates["funding_rate"], close.index, timeframe_to_timedelta(inputs.base_tf))
        for horizon in cfg.production.horizons:
            entry = _model_report(cfg, store, symbol, horizon, x, close, funding)
            if entry is None:
                continue
            report["models"].append(entry)
            if entry["alerts"]:
                alerts.send(cfg.monitoring.alerts, f"model/{symbol}/{horizon}",
                            f"{symbol} {horizon} (v{entry['version']})", entry["alerts"], now)
    path = cfg.monitoring.report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report
