"""Streamlit dashboard. Start with ``python -m wintrader dashboard``.

Read-only view of the store, the model registry and the result files. Everything shown
is a probabilistic forecast or a measurement of one - never advice.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

from wintrader import risk
from wintrader.config import AppConfig, load_config
from wintrader.dashboard import charts, data
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.store import ParquetStore

CONFIG_PATH = os.environ.get("WINTRADER_CONFIG", "configs/default.yaml")
cfg: AppConfig = load_config(CONFIG_PATH)
store = ParquetStore(cfg.data.data_dir)
TTL = cfg.dashboard.cache_seconds

st.set_page_config(page_title="Wintrader", layout="wide")


@st.cache_data(ttl=TTL, show_spinner=False)
def bars(symbol: str, timeframe: str) -> pd.DataFrame | None:
    try:
        return data.load_bars(cfg, store, symbol, timeframe)
    except FileNotFoundError:
        return None


@st.cache_data(ttl=TTL, show_spinner=False)
def forecasts() -> tuple[pd.DataFrame, str | None]:
    close = {s: b["close"] for s in cfg.data.symbols if (b := bars(s, base_tf)) is not None}
    try:
        return data.current_forecasts(cfg, store, close), None
    except Exception as exc:  # registry unreachable: show the rest of the dashboard
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=TTL, show_spinner=False)
def live_table() -> pd.DataFrame:
    close = {s: b["close"] for s in cfg.data.symbols if (b := bars(s, base_tf)) is not None}
    try:
        return data.live_vs_backtest(cfg, store, close)
    except Exception:
        return pd.DataFrame()


def price(v: float) -> str:
    """Prices from 66,890 down to 0.0004 with about four significant digits."""
    if pd.isna(v):
        return "–"
    digits = max(0, 3 - int(np.floor(np.log10(abs(v))))) if v else 2
    return f"{v:,.{digits}f}"


def pct(v: float | None, digits: int = 1) -> str:
    return "–" if v is None or pd.isna(v) else f"{v * 100:.{digits}f}%"


base_tf = cfg.data.base_timeframe
st.title("Wintrader")
st.warning(f"**Probabilistic forecasts, not advice.** {data.DISCLAIMER}", icon="⚠️")

with st.sidebar:
    symbol = st.selectbox("Asset", cfg.data.symbols)
    timeframe = st.selectbox("Chart timeframe", cfg.dashboard.timeframes)
    st.caption("All times are UTC. A forecast is made at the close of a bar and never "
               "changed afterwards.")
    st.caption(f"Config: `{CONFIG_PATH}`")
    if st.button("Reload data"):
        st.cache_data.clear()

fc, registry_error = forecasts()
if registry_error:
    st.error(f"Model registry not reachable — forecasts unavailable. ({registry_error})")
tabs = st.tabs(["Forecasts", "Chart", "Indicators & regime", "Live vs backtest", "Features",
                "Backtest report", "Risk sizing"])

# ------------------------------------------------------------------------- forecasts
with tabs[0]:
    st.subheader("Current forecasts")
    st.caption("P(up) is the calibrated probability that the price is higher after the "
               "horizon. The band is the model's 10%–90% range for the price at the end of "
               "the horizon: by construction about 1 outcome in 5 should fall outside it.")
    if fc.empty:
        st.info("No forecasts yet. Run `wintrader retrain` and `wintrader cycle` first.")
    for sym in cfg.data.symbols if not fc.empty else []:
        st.markdown(f"#### {sym}")
        cols = st.columns(len(cfg.production.horizons))
        for col, horizon in zip(cols, cfg.production.horizons, strict=True):
            row = fc[(fc["symbol"] == sym) & (fc["horizon"] == horizon)].iloc[0]
            with col, st.container(border=True):
                st.markdown(f"**{horizon}**")
                if row["status"] != "ok":
                    st.caption(row["status"])
                    continue
                st.metric("P(up)", pct(row["p_up"]), help="50% = no information")
                st.plotly_chart(charts.probability_bar(row["p_up"]), width="stretch",
                                config={"displayModeBar": False},
                                key=f"p-{sym}-{horizon}")
                st.markdown(
                    f"10%–90% band: **{price(row['price_q10'])} – {price(row['price_q90'])}**  \n"
                    f"median {price(row['price_q50'])} "
                    f"({pct(row['q10'])} / {pct(row['q50'], 2)} / {pct(row['q90'])})")
                st.caption(f"Confidence: {row['confidence']} · regime: {row['regime']} · "
                           f"forecast volatility {pct(row['vol'])}")
                if row["approved"] and row["trading_edge"]:
                    st.caption(f"✅ model v{int(row['version'])} passed the forecast-quality "
                               "and trading gates")
                elif row["approved"]:
                    st.caption(f"✅ model v{int(row['version'])} passed the forecast-quality "
                               "gates · ⚠️ no demonstrated trading edge after costs")
                else:
                    st.caption(f"⛔ model v{int(row['version'])} FAILED the forecast-quality "
                               "gates — shown for monitoring only")
                stale = " · ⚠️ stale" if row["stale"] else ""
                st.caption(f"As of {row['as_of']:%Y-%m-%d %H:%M} UTC{stale}")

# ----------------------------------------------------------------------------- chart
with tabs[1]:
    b = bars(symbol, timeframe)
    if b is None:
        st.info(f"No price data for {symbol}. Run `wintrader ingest` first.")
    else:
        mine = fc[fc["symbol"] == symbol] if not fc.empty else fc
        cone = data.forecast_cone(mine, cfg) if not mine.empty else pd.DataFrame()
        st.plotly_chart(
            charts.candles_with_cone(b.tail(cfg.dashboard.chart_bars), cone,
                                     timeframe_to_timedelta(timeframe),
                                     f"{symbol} · {timeframe} candles with forecast cone"),
            width="stretch")
        if len(cone):
            st.caption("Shaded cone: 10%–90% forecast range for the price at each horizon's "
                       "end; dashed line: median forecast. The cone is a range of plausible "
                       "outcomes, not a price target.")
            unapproved = mine[(mine["status"] == "ok") & (mine["approved"] == False)]  # noqa: E712
            if len(unapproved):
                st.caption("⛔ Horizons from models that failed the forecast-quality gates: "
                           + ", ".join(unapproved["horizon"]))
        else:
            st.caption("No forward-looking forecast to draw (none logged, or all are stale).")

# ----------------------------------------------------------------- indicators & regime
with tabs[2]:
    b1 = bars(symbol, base_tf)
    if b1 is None:
        st.info(f"No price data for {symbol}.")
    else:
        regime = data.regime_status(cfg, b1["close"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Market regime", regime["market"],
                  f"{pct(regime['trailing_return'])} over "
                  f"{cfg.backtest.market_regime.window} bars", delta_color="off")
        c2.metric("Volatility regime", regime["volatility"],
                  f"percentile {pct(regime['vol_rank'], 0)}", delta_color="off")
        c3.metric("Trend regime", regime["trend"], f"EMA gap {pct(regime['trend_gap'], 2)}",
                  delta_color="off")
        st.caption("Regimes describe the recent past (trailing windows). They are context for "
                   "the forecasts, not signals.")
        panels, steps = {}, {}
        for tf in cfg.dashboard.timeframes:
            frame = bars(symbol, tf)
            if frame is not None and len(frame) > 30:
                panels[tf] = data.indicator_panel(frame, cfg).tail(cfg.dashboard.chart_bars)
                steps[tf] = timeframe_to_timedelta(tf)
        if panels:
            st.subheader("Indicators by timeframe")
            st.plotly_chart(charts.indicator_figure(panels, steps), width="stretch")
            st.caption("Closed bars only: the bar still forming is never shown.")

# ------------------------------------------------------------------ live vs backtest
with tabs[3]:
    st.subheader("Live performance vs backtest")
    st.caption("Live = forecasts logged in production whose outcome is now known. Backtest = "
               "the walk-forward validation the model was judged on. Small live samples are "
               "noise: rows are marked until enough forecasts have resolved.")
    live = live_table()
    if live.empty:
        st.info("No registered models yet.")
    else:
        view = pd.DataFrame({
            "Asset": live["symbol"], "Horizon": live["horizon"],
            "Model": "v" + live["version"].astype(str) + " " + live["role"],
            "Forecast gates": live["approved"].map({True: "✅ passed", False: "⛔ failed"}),
            "Trading edge": live["trading_edge"].map({True: "✅ shown", False: "⚠️ not shown"}),
            "Resolved": live.get("live_n", pd.Series(0, index=live.index)).fillna(0).astype(int),
            "Enough data": live["enough_live_data"].map({True: "yes", False: "not yet"}),
        })
        for label, key, digits in (("Accuracy", "acc", 1), ("Brier", "brier", None),
                                   ("Calibration error", "ece", None),
                                   ("q10–q90 coverage", "coverage", 1)):
            for side in ("live", "backtest"):
                col = live.get(f"{side}_{key}", pd.Series(float("nan"), index=live.index))
                view[f"{label} ({side})"] = (
                    col.map(lambda v, d=digits: pct(v, d)) if digits else col.round(4))
        view["Paper return (live)"] = live.get(
            "paper_return", pd.Series(float("nan"), index=live.index)).map(pct)
        view["Buy & hold (same span)"] = live.get(
            "paper_buy_hold_return", pd.Series(float("nan"), index=live.index)).map(pct)
        view["Backtest Sharpe"] = live["backtest_sharpe"].round(2)
        st.dataframe(view, hide_index=True, width="stretch")
    report = data.monitoring_report(cfg)
    st.subheader("Last monitoring run")
    if report is None:
        st.info("No monitoring report yet. Run `wintrader monitor`.")
    else:
        st.caption(f"Generated {report['generated']}")
        stale = report["feeds"]["stale_or_failed"]
        if stale:
            st.error(f"{len(stale)} data feed(s) stale or failing: " + ", ".join(stale))
        else:
            st.success(f"All {report['feeds']['feeds']} data feeds fresh.")
        for m in report["models"]:
            for alert in m.get("alerts", []):
                st.warning(f"{m['symbol']} {m['horizon']}: {alert}")
        drift = pd.DataFrame([
            {"Asset": m["symbol"], "Horizon": m["horizon"],
             "Features drifted": pct(m["feature_drift"]["drifted_share"], 0),
             "Median PSI": round(m["feature_drift"]["median_psi"], 3),
             "Most drifted": m["feature_drift"]["worst"][0]["feature"],
             "P(up) PSI": m.get("prediction_psi")}
            for m in report["models"] if "feature_drift" in m])
        if len(drift):
            st.dataframe(drift, hide_index=True, width="stretch")

# -------------------------------------------------------------------------- features
with tabs[4]:
    horizon = st.selectbox("Horizon", cfg.production.horizons, key="feat-horizon")
    left, right = st.columns(2)
    with left:
        st.subheader("What drove the newest forecast")
        row = fc[(fc["symbol"] == symbol) & (fc["horizon"] == horizon)] if not fc.empty else fc
        if len(row) and row.iloc[0]["status"] == "ok" and row.iloc[0]["top_features"]:
            st.plotly_chart(charts.contribution_bars(row.iloc[0]["top_features"]),
                            width="stretch")
            st.caption("SHAP contributions to the log-odds of 'up' for this one forecast. "
                       "They explain the model's output, not the market.")
        else:
            st.info("No forecast logged for this asset and horizon.")
    with right:
        st.subheader("Feature importance in the backtest")
        imp = data.read_table(cfg, "backtest_importance")
        if imp is None:
            st.info("Run `wintrader backtest` to produce the importance table.")
        else:
            sel = imp[(imp["symbol"] == symbol) & (imp["horizon"] == horizon)]
            if len(sel):
                st.plotly_chart(charts.importance_bars(sel), width="stretch")
                st.caption("Split gain on each fold's training rows: what the model used, "
                           "not proof that a feature predicts out of sample.")
            else:
                st.info("No importance rows for this asset and horizon.")

# ------------------------------------------------------------------- backtest report
with tabs[5]:
    strat = data.read_table(cfg, "backtest_strategies")
    if strat is not None:
        primary = strat[strat["primary"]]
        wins = int(primary["beats_all_baselines"].sum())
        message = (f"{wins} of {len(primary)} primary configurations beat every baseline "
                   f"after costs (highest Deflated Sharpe Ratio {primary['dsr'].max():.2f}).")
        (st.success if wins == len(primary) else st.error)(message)
        cols = ["symbol", "horizon", "cagr", "sharpe", "sortino", "max_drawdown", "win_rate",
                "sharpe_buy_hold", "best_baseline_sharpe", "dsr", "beats_buy_hold",
                "beats_all_baselines"]
        st.dataframe(primary[cols].round(3), hide_index=True, width="stretch")
    page = data.backtest_report_html(cfg)
    if page is None:
        st.info("No backtest report yet. Run `wintrader backtest`.")
    else:
        st.caption(f"Full report: `{cfg.backtest.report}` (development data only).")
        st.iframe(page, height=1400)  # our own generated report, not external content

# ------------------------------------------------------------------------ risk sizing
with tabs[6]:
    st.subheader("Risk sizing")
    st.info(f"**{risk.LABEL}** It turns the volatility and range forecast into a stop "
            "distance and a position size for a decision you have already made.")
    c1, c2, c3 = st.columns(3)
    r_horizon = c1.selectbox("Horizon", cfg.production.horizons, key="risk-horizon")
    account = c2.number_input("Account size", min_value=1.0, value=10_000.0, step=500.0)
    risk_pct = c3.number_input("Account risk %", min_value=0.1, max_value=cfg.risk.max_risk_pct,
                               value=cfg.risk.default_risk_pct, step=0.1)
    c4, c5 = st.columns(2)
    stop_mult = c4.number_input("Stop distance (x forecast volatility)", min_value=0.5,
                                max_value=10.0, value=cfg.risk.default_stop_mult, step=0.5)
    target_vol = c5.number_input("Target volatility (annualised %)", min_value=5.0,
                                 max_value=200.0, value=100 * cfg.risk.default_target_vol,
                                 step=5.0) / 100
    try:
        rp = risk.risk_plan(cfg, store, symbol, r_horizon, account, risk_pct, stop_mult,
                            target_vol)
    except risk.RiskUnavailable as exc:
        st.warning(f"Not available for {symbol} {r_horizon}: {exc}. Only models that passed "
                   "the forecast-quality gates are used.")
    except Exception as exc:  # noqa: BLE001 - e.g. the registry is unreachable
        st.error(f"Risk sizing unavailable: {type(exc).__name__}: {exc}")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Forecast volatility ({r_horizon})", f"{rp['forecast_vol_horizon_pct']:.2f}%",
                  f"{rp['forecast_vol_annualised_pct']:.0f}% annualised", delta_color="off")
        m2.metric(f"{rp['range_probability_pct']:.0f}% range, low", price(rp["range_low"]),
                  f"{rp['range_low_pct']:+.2f}%", delta_color="off")
        m3.metric(f"{rp['range_probability_pct']:.0f}% range, high", price(rp["range_high"]),
                  f"{rp['range_high_pct']:+.2f}%", delta_color="off")
        stop, rb, vt = rp["stop"], rp["risk_based"], rp["vol_target"]
        st.markdown(
            f"**Suggested stop distance:** {stop['distance_pct']:.2f}% "
            f"({stop['multiple_of_forecast_vol']:g} x forecast volatility). From "
            f"{price(rp['price'])} that is {price(stop['long_stop_price'])} for a long and "
            f"{price(stop['short_stop_price'])} for a short.")
        if stop["inside_forecast_range"]:
            st.caption("This stop sits inside the forecast range: ordinary noise over the "
                       "horizon can reach it.")
        s1, s2 = st.columns(2)
        with s1, st.container(border=True):
            st.markdown(f"**Size for {rb['risk_pct']:g}% account risk**")
            st.metric("Position", f"{rb['notional']:,.0f}", f"{rb['units']:.6g} units · "
                      f"{rb['leverage']:.2f}x account", delta_color="off")
            st.caption(f"Loss if the stop is hit: {rb['loss_if_stopped']:,.0f} "
                       f"({100 * rb['loss_if_stopped'] / rb['account']:.2f}% of the account).")
        with s2, st.container(border=True):
            st.markdown(f"**Size for {vt['target_vol_annualised_pct']:.0f}% target volatility**")
            st.metric("Position", f"{vt['notional']:,.0f}", f"{vt['units']:.6g} units · "
                      f"{vt['exposure']:.2f}x account", delta_color="off")
            st.caption("Sized so the position runs at about the target volatility, given "
                       "the forecast.")
        stale = " · ⚠️ stale" if rp["stale"] else ""
        st.caption(f"Forecast as of {pd.Timestamp(rp['as_of']):%Y-%m-%d %H:%M} UTC, model "
                   f"v{rp['model_version']}{stale}. A stop is assumed to fill at its level.")
        for note in rp["warnings"][1:]:
            st.caption(f"ℹ️ {note}")

st.divider()
st.caption(data.DISCLAIMER)
