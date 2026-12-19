"""Everything the dashboard shows, as plain data frames (no Streamlit in here, so it is
testable). The dashboard is read-only: it reads the store, the registry and the result
files; it never trains, evaluates or writes a prediction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader import registry
from wintrader.config import AppConfig
from wintrader.data.ohlcv import load_ohlcv, timeframe_to_timedelta
from wintrader.evaluation.robustness import market_regime
from wintrader.features.build import resample_ohlcv
from wintrader.features.indicators import atr, ema, rsi
from wintrader.holdout import holdout_access
from wintrader.models.gbm import quantile_columns
from wintrader.monitor.live import live_metrics, paper_trading, read_predictions, resolve
from wintrader.regime import regime_state
from wintrader.serve.availability import current_refusal
from wintrader.store.base import Store

DISCLAIMER = (
    "Probabilistic forecasts from statistical models, shown with their uncertainty. "
    "They are not financial advice and not a recommendation to buy or sell anything. "
    "Past and backtested performance does not predict future results."
)
DISPLAY_PURPOSE = "dashboard: display of recent prices and indicators (no evaluation)"


def load_bars(cfg: AppConfig, store: Store, symbol: str, timeframe: str) -> pd.DataFrame:
    """Closed bars of ``timeframe``, built from the stored base bars (complete bars
    only, so the forming higher-timeframe bar is never drawn)."""
    with holdout_access(cfg, DISPLAY_PURPOSE, daily=True):
        base = load_ohlcv(store, cfg.data.exchange, symbol, cfg.data.base_timeframe)
    if timeframe == cfg.data.base_timeframe:
        return base
    return resample_ohlcv(base, cfg.data.base_timeframe, timeframe)


def _serving_role(cfg: AppConfig, symbol: str, horizon: str) -> str | None:
    versions = registry.alias_versions(cfg, symbol, horizon)
    for role in (registry.CHAMPION, registry.CANDIDATE):
        if versions[role] is not None:
            return role
    return None


def current_forecasts(cfg: AppConfig, store: Store, close: dict[str, pd.Series],
                      now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Newest logged forecast per asset and horizon, with the return quantiles turned
    into a price band. Forecasts of models that failed the forecast gates are included
    and marked ``approved=False`` so the operator sees them for what they are;
    ``trading_edge`` says whether the model also passed the trading gates."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    qcols = quantile_columns(cfg.targets.quantiles)
    bar = timeframe_to_timedelta(cfg.data.base_timeframe)
    rows: list[dict[str, Any]] = []
    for symbol in cfg.data.symbols:
        for horizon in cfg.production.horizons:
            role = _serving_role(cfg, symbol, horizon)
            preds = None if role is None else read_predictions(store, symbol, horizon, role)
            last = None if preds is None or preds.empty else preds.iloc[-1]
            why = None if role is None else current_refusal(store, symbol, horizon, role, last, now)
            if why is not None or last is None or preds is None:
                rows.append({"symbol": symbol, "horizon": horizon, "status": why or (
                    "no model registered" if role is None else "no prediction logged yet")})
                continue
            as_of = last["available_time"]
            price = float(close[symbol].get(preds.index[-1], np.nan))
            step = timeframe_to_timedelta(horizon)
            age = now - as_of
            tags = registry.version_tags(cfg, symbol, horizon, int(last["model_version"]))
            rows.append({
                "symbol": symbol, "horizon": horizon, "status": "ok",
                "approved": bool(last["approved"]), "role": role,
                "trading_edge": tags.get("trading_gates_passed") == "True",
                "version": int(last["model_version"]), "as_of": as_of, "target_time": as_of + step,
                "age_hours": age / pd.Timedelta(hours=1),
                "stale": bool(age > step * cfg.serving.stale_after_bars),
                "p_up": float(last["p_up"]), "confidence": str(last["confidence"]),
                "regime": str(last["regime"]), "vol": float(last["vol"]), "price": price,
                **{c: float(last[c]) for c in qcols},
                **{f"price_{c}": price * float(np.exp(last[c])) for c in qcols},
                "top_features": json.loads(last["top_features"]),
                "bar_open": as_of - bar,
            })
    return pd.DataFrame(rows)


def forecast_cone(forecasts: pd.DataFrame, cfg: AppConfig,
                  now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Price cone for one asset: the q10 / q50 / q90 price at each horizon's target
    time, anchored at the newest forecast's own price. Forecasts whose target time has
    already passed are left out: a cone only ever points forward."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    qcols = quantile_columns(cfg.targets.quantiles)
    lo, mid, hi = (f"price_{c}" for c in (qcols[0], qcols[len(qcols) // 2], qcols[-1]))
    ok = forecasts[forecasts["status"] == "ok"] if "status" in forecasts else forecasts.iloc[:0]
    ok = ok[ok["target_time"] > now] if len(ok) else ok
    if ok.empty:
        return pd.DataFrame(columns=["time", "lo", "mid", "hi", "horizon"])
    anchor = ok.loc[ok["as_of"].idxmax()]
    points = [{"time": anchor["as_of"], "lo": anchor["price"], "mid": anchor["price"],
               "hi": anchor["price"], "horizon": "now"}]
    points += [{"time": r.target_time, "lo": getattr(r, lo), "mid": getattr(r, mid),
                "hi": getattr(r, hi), "horizon": r.horizon}
               for r in ok.sort_values("target_time").itertuples()]
    return pd.DataFrame(points)


def indicator_panel(bars: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    """RSI, MACD histogram, ATR% and the fast/slow EMA gap on closed bars. All are
    trailing, so each row uses that bar and earlier ones only."""
    t = cfg.features.trend
    close = bars["close"]
    macd = ema(close, t.macd_fast) - ema(close, t.macd_slow)
    return pd.DataFrame({
        "rsi": rsi(close, cfg.dashboard.rsi_window),
        "macd_hist": (macd - ema(macd, t.macd_signal)) / close,
        "atr_pct": atr(bars, cfg.features.atr_window) / close,
        "ema_gap": ema(close, cfg.regime.trend_fast) / ema(close, cfg.regime.trend_slow) - 1,
    })


def regime_status(cfg: AppConfig, close: pd.Series) -> dict[str, Any]:
    """Current volatility / trend regime and the bull-bear-sideways market regime."""
    state = regime_state(close, cfg.regime).iloc[-1]
    rc = cfg.backtest.market_regime
    # the regime that applies to the NEXT bar: trailing return up to the newest close
    trailing = float(close.iloc[-1] / close.iloc[-1 - rc.window] - 1) if len(
        close) > rc.window else float("nan")
    market = ("unknown" if np.isnan(trailing) else "bull" if trailing > rc.threshold
              else "bear" if trailing < -rc.threshold else "sideways")
    return {
        "volatility": {0.0: "low", 1.0: "mid", 2.0: "high"}.get(state["vol_regime"], "unknown"),
        "vol_rank": float(state["vol_rank"]),
        "trend": {-1.0: "down", 0.0: "range", 1.0: "up"}.get(state["trend_regime"], "unknown"),
        "trend_gap": float(state["trend_gap"]),
        "market": market, "trailing_return": trailing,
        "history": market_regime(close, rc).tail(cfg.dashboard.chart_bars * 4),
    }


def live_vs_backtest(cfg: AppConfig, store: Store, close: dict[str, pd.Series]) -> pd.DataFrame:
    """Resolved live forecasts next to the walk-forward validation of the same model.
    Only forecasts made after the holdout window are scored."""
    rows = []
    for symbol in cfg.data.symbols:
        for horizon in cfg.production.horizons:
            role = _serving_role(cfg, symbol, horizon)
            if role is None:
                continue
            bundle = registry.load(cfg, symbol, horizon, role)
            preds = read_predictions(store, symbol, horizon, role)
            if bundle is None:
                continue
            row: dict[str, Any] = {
                "symbol": symbol, "horizon": horizon, "role": role, "version": bundle.version,
                "approved": bundle.approved, "trading_edge": bundle.trading_edge,
                "logged": 0 if preds is None else len(preds)}
            for k in ("acc", "brier", "ece", "coverage"):
                row[f"backtest_{k}"] = bundle.validation.get(k)
            row["backtest_sharpe"] = bundle.validation.get("strategy_sharpe")
            if preds is not None and len(preds):
                live = live_metrics(resolve(preds, close[symbol], bundle.h, cfg), bundle.h, cfg)
                row.update({f"live_{k}": v for k, v in live.items()})
                row.update(paper_trading(preds, close[symbol], bundle.h, cfg))
            enough = row.get("live_n_effective", 0) >= cfg.monitoring.min_effective_samples
            row["enough_live_data"] = bool(enough)
            rows.append(row)
    return pd.DataFrame(rows)


def read_table(cfg: AppConfig, name: str) -> pd.DataFrame | None:
    path = Path(cfg.research.results_dir) / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def monitoring_report(cfg: AppConfig) -> dict[str, Any] | None:
    path = cfg.monitoring.report
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def backtest_report_html(cfg: AppConfig) -> str | None:
    path = Path(cfg.backtest.report)
    return path.read_text(encoding="utf-8") if path.exists() else None
