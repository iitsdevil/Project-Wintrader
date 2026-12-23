"""Risk-sizing aid: how far a stop should sit and how large a position can be, given
the volatility and range FORECAST for an asset and horizon.

It is not a trade signal. It never says whether to buy or sell, and it deliberately
ignores P(up): after costs the direction forecast has no demonstrated edge. It turns
the two forecasts that validation supports (volatility and the q10-q90 range) into
numbers for a decision the user has already made.

Two sizes are shown, because they answer different questions:

* ``risk_based``   "I will lose at most X% of the account if the stop is hit":
                   notional = account x risk% / stop distance
* ``vol_target``   "I want this position to run at about V% annualised volatility":
                   exposure = target / forecast annualised volatility

Both are capped at ``risk.max_leverage``. A stop is assumed to fill at its level; in a
gap or a thin market the loss is larger.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wintrader import registry
from wintrader.config import AppConfig
from wintrader.data.ohlcv import load_ohlcv, timeframe_to_timedelta
from wintrader.holdout import holdout_access
from wintrader.models.gbm import quantile_columns
from wintrader.monitor.live import read_predictions
from wintrader.serve.availability import current_refusal
from wintrader.store.base import Store

LABEL = ("Risk-sizing aid, not a trade signal. It says nothing about direction and is not "
         "financial advice.")
STUDY_NOTE = ("In the walk-forward study on BTC, sizing by forecast volatility cut drawdowns "
              "but did not raise the Sharpe ratio above buy-and-hold after costs.")
PRICE_PURPOSE = "risk tool: newest price for display (no evaluation)"


class RiskUnavailable(RuntimeError):
    """No approved forecast to size from."""


def annualised(vol_h: float, h: int, bars_per_year: int) -> float:
    return float(vol_h / np.sqrt(h) * np.sqrt(bars_per_year))


def plan(*, price: float, vol_h: float, q_low: float, q_high: float, h: int, cfg: AppConfig,
         account: float, risk_pct: float, stop_mult: float, target_vol: float) -> dict[str, Any]:
    """The arithmetic, with no I/O. ``vol_h`` and the quantiles are log returns over
    the horizon; everything returned is in price, percent or account currency."""
    r = cfg.risk
    if not (price > 0 and vol_h > 0 and account > 0):
        raise ValueError("price, forecast volatility and account must be positive")
    if not 0 < risk_pct <= r.max_risk_pct:
        raise ValueError(f"risk_pct must be between 0 and {r.max_risk_pct:g}")
    if not (stop_mult > 0 and target_vol > 0):
        raise ValueError("stop_mult and target_vol must be positive")
    stop = stop_mult * vol_h  # as a log return
    stop_frac = float(1 - np.exp(-stop))  # loss per unit of notional if a long stop is hit
    risk_amount = account * risk_pct / 100
    wanted = risk_amount / stop_frac
    cap = r.max_leverage * account
    notional = min(wanted, cap)
    annual = annualised(vol_h, h, cfg.evaluation.bars_per_year)
    exposure = min(r.max_leverage, target_vol / annual)
    return {
        "price": price,
        "forecast_vol_horizon_pct": 100 * vol_h,
        "forecast_vol_annualised_pct": 100 * annual,
        "range_low": float(price * np.exp(q_low)), "range_high": float(price * np.exp(q_high)),
        "range_low_pct": float(100 * np.expm1(q_low)),
        "range_high_pct": float(100 * np.expm1(q_high)),
        "stop": {
            "multiple_of_forecast_vol": stop_mult,
            "distance_pct": 100 * stop_frac,
            "stop_price": float(price * np.exp(-stop)),  # spot: positions are long
            "inside_forecast_range": bool(-stop > q_low),
        },
        "risk_based": {
            "account": account, "risk_pct": risk_pct, "risk_amount": risk_amount,
            "notional": notional, "units": notional / price, "leverage": notional / account,
            "loss_if_stopped": notional * stop_frac,
            "capped": bool(wanted > cap),
        },
        "vol_target": {
            "target_vol_annualised_pct": 100 * target_vol, "exposure": float(exposure),
            "notional": float(exposure * account), "units": float(exposure * account / price),
            "capped": bool(target_vol / annual > r.max_leverage),
        },
    }


def risk_plan(cfg: AppConfig, store: Store, symbol: str, horizon: str, account: float,
              risk_pct: float | None = None, stop_mult: float | None = None,
              target_vol: float | None = None, now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Size from the newest forecast of the served (approved) model."""
    r = cfg.risk
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    if registry.alias_versions(cfg, symbol, horizon)[registry.CHAMPION] is None:
        raise RiskUnavailable(f"no approved model is served for {symbol} {horizon}")
    preds = read_predictions(store, symbol, horizon, registry.CHAMPION)
    last = None if preds is None or preds.empty else preds.iloc[-1]
    why = current_refusal(store, symbol, horizon, registry.CHAMPION, last, now)
    if why is not None:
        raise RiskUnavailable(why)
    if last is None or preds is None:
        raise RiskUnavailable(f"no forecast logged yet for {symbol} {horizon}")
    with holdout_access(cfg, PRICE_PURPOSE, daily=True):
        close = load_ohlcv(store, cfg.data.exchange, symbol, cfg.data.base_timeframe)["close"]
    if preds.index[-1] not in close.index:
        raise RiskUnavailable("the price bar of the newest forecast is not stored")
    qcols = quantile_columns(cfg.targets.quantiles)
    h = cfg.targets.horizons[horizon]
    out = plan(price=float(close.loc[preds.index[-1]]), vol_h=float(last["vol"]),
               q_low=float(last[qcols[0]]), q_high=float(last[qcols[-1]]), h=h, cfg=cfg,
               account=account, risk_pct=r.default_risk_pct if risk_pct is None else risk_pct,
               stop_mult=r.default_stop_mult if stop_mult is None else stop_mult,
               target_vol=r.default_target_vol if target_vol is None else target_vol)
    bundle = registry.load(cfg, symbol, horizon, registry.CHAMPION)
    as_of = pd.Timestamp(last["available_time"])
    age = now - as_of
    stale = bool(age > timeframe_to_timedelta(horizon) * cfg.serving.stale_after_bars)
    warnings = [LABEL, STUDY_NOTE]
    if stale:
        warnings.append(f"the forecast is {age.total_seconds() / 3600:.1f}h old: sizes are "
                        "based on an out-of-date volatility forecast")
    if bundle is not None and not bundle.validation.get("vol_beats_naive", False):
        warnings.append("in validation this model's volatility forecast was NOT better than "
                        "trailing volatility; the range forecast was calibrated")
    if out["risk_based"]["capped"] or out["vol_target"]["capped"]:
        warnings.append(f"size capped at {r.max_leverage:g}x the account")
    nominal = cfg.targets.quantiles[-1] - cfg.targets.quantiles[0]
    return {
        "symbol": symbol, "horizon": horizon, "as_of": as_of.isoformat(), "stale": stale,
        "model_version": int(last["model_version"]),
        "range_probability_pct": 100 * nominal,
        **out, "label": LABEL, "warnings": warnings,
    }
