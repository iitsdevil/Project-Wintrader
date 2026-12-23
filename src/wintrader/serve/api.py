"""HTTP API: /predict/{symbol}, /risk/{symbol}, /health, /models.

Forecasts are probabilities with uncertainty, never certainties, and every response
says which model version produced it, whether that model passed the forecast-quality
gates (``approved``) and whether it also showed a trading edge after costs
(``trading_edge``). By default only approved models are served.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from wintrader import ops, registry, risk, web
from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.serve import service
from wintrader.serve.availability import UNAVAILABLE
from wintrader.store import ParquetStore
from wintrader.store.base import Store, dataset_id


class Contribution(BaseModel):
    feature: str
    contribution: float  # to the log-odds of "up"; positive pushes P(up) higher
    value: float | None


class ModelInfo(BaseModel):
    name: str
    version: int
    role: str
    approved: bool  # passed the forecast-quality gates
    gate_failures: list[str]
    trading_edge: bool  # also beat the baselines after costs in validation
    trading_failures: list[str]
    feature_set_hash: str | None
    trained_at: str | None


class Prediction(BaseModel):
    symbol: str
    horizon: str
    as_of: str  # close of the bar the forecast was made from (UTC)
    timestamp: str  # when this response was produced (UTC)
    p_up: float
    quantiles: dict[str, float]  # forecast log return over the horizon
    vol: float  # forecast realised volatility over the horizon
    regime: str
    confidence: str
    top_features: list[Contribution]
    model: ModelInfo
    stale: bool
    warnings: list[str]


def _resolve_symbol(cfg: AppConfig, raw: str) -> str:
    """Accept BTC-USDT, BTCUSDT, btc_usdt ... for the configured BTC/USDT."""
    key = re.sub(r"[^A-Za-z0-9]", "", raw).upper()
    for symbol in cfg.data.symbols:
        if re.sub(r"[^A-Za-z0-9]", "", symbol).upper() == key:
            return symbol
    raise HTTPException(404, f"unknown symbol {raw!r}; configured: {cfg.data.symbols}")


def create_app(cfg: AppConfig, store: Store | None = None) -> FastAPI:
    store = store if store is not None else ParquetStore(cfg.data.data_dir)
    app = FastAPI(title="Wintrader", version="0.1.0",
                  description="Probabilistic crypto forecasts. Not financial advice.")

    web.mount(app, cfg, store, _resolve_symbol)

    @app.get("/predict/{symbol}", response_model=Prediction)
    def predict(symbol: str, horizon: str = Query("4h")) -> dict[str, Any]:
        sym = _resolve_symbol(cfg, symbol)
        if horizon not in cfg.production.horizons:
            raise HTTPException(404, f"unknown horizon {horizon!r}; "
                                     f"available: {cfg.production.horizons}")
        pred, why = service.latest_prediction(cfg, store, sym, horizon)
        if pred is None and why == service.NO_PREDICTION and cfg.serving.compute_on_request:
            refusals: dict[tuple[str, str], str] = {}
            service.predict_symbol(cfg, store, sym, [horizon], only_due=False, refusals=refusals)
            pred, why = service.latest_prediction(cfg, store, sym, horizon)
            if pred is None and why == service.NO_PREDICTION and refusals:
                versions = registry.alias_versions(cfg, sym, horizon)
                role = (
                    registry.CHAMPION if versions[registry.CHAMPION] is not None
                    else registry.CANDIDATE
                )
                why = refusals.get((horizon, role), why)
        if pred is None:
            if why.startswith(UNAVAILABLE):
                raise HTTPException(503, {"error": why})
            versions = registry.alias_versions(cfg, sym, horizon)
            detail: dict[str, Any] = {"error": why}
            candidate = versions[registry.CANDIDATE]
            if candidate is not None:
                tags = registry.version_tags(cfg, sym, horizon, candidate)
                detail["gate_failures"] = json.loads(tags.get("gate_failures", "[]"))
            raise HTTPException(409 if "gates" in why else 503, detail)
        now = pd.Timestamp.now(tz="UTC")
        age = now - pd.Timestamp(pred["as_of"])
        limit = timeframe_to_timedelta(horizon) * cfg.serving.stale_after_bars
        warnings = []
        if age > limit:
            warnings.append(f"forecast is {age.total_seconds() / 3600:.1f}h old")
        if not pred["model"]["approved"]:
            warnings.append("model FAILED the forecast-quality gates: do not rely on it")
        elif not pred["model"]["trading_edge"]:
            warnings.append("forecast quality validated, but NO demonstrated trading edge: "
                            "trading this forecast did not beat the baselines after costs")
        return {**pred, "timestamp": now.isoformat(timespec="seconds"),
                "stale": bool(age > limit), "warnings": warnings}

    @app.get("/risk/{symbol}")
    def risk_sizing(
        symbol: str, horizon: str = Query("4h"),
        account: float = Query(..., gt=0, description="account size, in quote currency"),
        risk_pct: float | None = Query(None, gt=0, description="% of account at risk"),
        stop_mult: float | None = Query(None, gt=0, description="stop, in forecast vols"),
        target_vol: float | None = Query(None, gt=0, description="annualised, e.g. 0.3"),
    ) -> dict[str, Any]:
        """Risk-sizing aid: forecast volatility and range, a stop distance and two
        position sizes. Not a trade signal: it says nothing about direction."""
        sym = _resolve_symbol(cfg, symbol)
        if horizon not in cfg.production.horizons:
            raise HTTPException(404, f"unknown horizon {horizon!r}; "
                                     f"available: {cfg.production.horizons}")
        try:
            return risk.risk_plan(cfg, store, sym, horizon, account, risk_pct, stop_mult,
                                  target_vol)
        except risk.RiskUnavailable as exc:
            raise HTTPException(409, {"error": str(exc)}) from exc
        except ValueError as exc:
            raise HTTPException(422, {"error": str(exc)}) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        now = pd.Timestamp.now(tz="UTC")
        bar = timeframe_to_timedelta(cfg.data.base_timeframe)
        bars: dict[str, Any] = {}
        for symbol in cfg.data.symbols:
            last = store.last_event_time(
                dataset_id("ohlcv", cfg.data.exchange, cfg.data.base_timeframe, symbol))
            age = None if last is None else (now - (last + bar)).total_seconds() / 3600
            bars[symbol] = {"last_closed_bar": None if last is None else (last + bar).isoformat(),
                            "age_hours": None if age is None else round(age, 2),
                            "fresh": age is not None and age <= 2 * bar.total_seconds() / 3600}
        try:
            models = registry.list_models(cfg)
            registry_ok = True
        except Exception as exc:  # the registry being down must not take /health down
            models, registry_ok = [], False
            bars["registry_error"] = type(exc).__name__
        champions = sum(1 for m in models if m["role"] == registry.CHAMPION)
        ok = registry_ok and all(v.get("fresh") for v in bars.values() if isinstance(v, dict))
        monitoring = None
        if cfg.monitoring.report.exists():
            rep = json.loads(cfg.monitoring.report.read_text(encoding="utf-8"))
            monitoring = {"generated": rep["generated"],
                          "stale_feeds": len(rep["feeds"]["stale_or_failed"]),
                          "models_with_alerts": sum(1 for m in rep["models"] if m.get("alerts"))}
        s = ops.summary(cfg, store, now)
        served = {f"{m['symbol']} {m['horizon']}": m for m in models
                  if m["role"] == registry.CHAMPION}
        per_model = {
            name: {"version": m["version"], "last_retrain": m["trained_at"],
                   "last_forecast": s["last_forecast"].get(
                       f"{m['symbol'].replace('/', '-')}/{m['horizon']}")}
            for name, m in served.items()}
        ok = ok and s["scheduler_ok"]
        return {"status": "ok" if ok else "degraded", "time": now.isoformat(timespec="seconds"),
                "scheduler_ok": s["scheduler_ok"], "last_cycle_age_min": s["last_cycle_age_min"],
                "last_ingest": s["jobs"].get(ops.INGEST, {}).get("last_success"),
                "last_forecast_run": s["jobs"].get(ops.FORECAST, {}).get("last_success"),
                "jobs": s["jobs"], "models": per_model,
                "missed_forecasts_24h": s["missed_forecasts_24h"],
                "missed_forecasts_total": s["missed_forecasts_total"],
                "disk_used_pct": s["disk_used_pct"],
                "data": bars, "registry": registry_ok, "approved_models": champions,
                "models_with_trading_edge": sum(
                    1 for m in models if m["role"] == registry.CHAMPION and m["trading_edge"]),
                "registered_versions": len(models), "last_monitoring": monitoring}

    @app.get("/models")
    def models() -> list[dict[str, Any]]:
        return registry.list_models(cfg)

    return app
