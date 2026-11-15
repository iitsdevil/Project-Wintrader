"""Plotly figures for the dashboard. One y-axis per panel; colours by role:
blue = up / the model, red = down, grey = reference."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

UP, DOWN, MUTED, MODEL = "#2a78d6", "#e34948", "#898781", "#2a78d6"
CONE_FILL = "rgba(42,120,214,0.18)"
_LAYOUT = {
    "margin": {"l": 10, "r": 10, "t": 30, "b": 10}, "hovermode": "x unified",
    "legend": {"orientation": "h", "y": -0.12, "yanchor": "top", "x": 0},  # clear of the title
    "font": {"family": "system-ui, -apple-system, 'Segoe UI', sans-serif"},
}


def candles_with_cone(bars: pd.DataFrame, cone: pd.DataFrame, bar: pd.Timedelta,
                      title: str) -> go.Figure:
    """Candlesticks (drawn at the bar's close time) and the forecast cone: the q10-q90
    price band widening over the forecast horizons, with the median as a dashed line."""
    t = bars.index + bar
    fig = go.Figure(go.Candlestick(
        x=t, open=bars["open"], high=bars["high"], low=bars["low"], close=bars["close"],
        name="Price", increasing_line_color=UP, decreasing_line_color=DOWN,
        increasing_fillcolor=UP, decreasing_fillcolor=DOWN))
    if len(cone):
        fig.add_trace(go.Scatter(x=cone["time"], y=cone["hi"], mode="lines", name="q90",
                                 line={"width": 1, "color": MODEL}))
        fig.add_trace(go.Scatter(x=cone["time"], y=cone["lo"], mode="lines", name="q10",
                                 line={"width": 1, "color": MODEL}, fill="tonexty",
                                 fillcolor=CONE_FILL))
        fig.add_trace(go.Scatter(
            x=cone["time"], y=cone["mid"], mode="lines+markers", name="Median forecast (q50)",
            line={"width": 2, "color": MODEL, "dash": "dash"}, marker={"size": 8},
            text=cone["horizon"], hovertemplate="%{text}: %{y:,.4g}<extra>median</extra>"))
    fig.update_layout(title=title, xaxis_rangeslider_visible=False, height=480,
                      yaxis_title="Price (USDT)", **_LAYOUT)
    return fig


def indicator_figure(panels: dict[str, pd.DataFrame], bar: dict[str, pd.Timedelta]) -> go.Figure:
    """One column per timeframe, one row per indicator; each panel has its own axis."""
    rows = [("rsi", "RSI"), ("macd_hist", "MACD histogram / price"),
            ("atr_pct", "ATR / price"), ("ema_gap", "Fast / slow EMA gap")]
    tfs = list(panels)
    fig = make_subplots(rows=len(rows), cols=len(tfs), shared_xaxes=True, vertical_spacing=0.05,
                        horizontal_spacing=0.06, column_titles=tfs,
                        row_titles=[label for _, label in rows])
    for c, tf in enumerate(tfs, start=1):
        frame = panels[tf]
        t = frame.index + bar[tf]
        for r, (col, _) in enumerate(rows, start=1):
            values = frame[col]
            if col == "macd_hist":
                fig.add_trace(go.Bar(x=t, y=values, marker_color=[
                    UP if v >= 0 else DOWN for v in values], showlegend=False), row=r, col=c)
            else:
                fig.add_trace(go.Scatter(x=t, y=values, mode="lines", showlegend=False,
                                         line={"width": 2, "color": MODEL}), row=r, col=c)
            if col == "rsi":
                for level in (30, 70):
                    fig.add_hline(y=level, line_width=1, line_dash="dot", line_color=MUTED,
                                  row=r, col=c)
                fig.update_yaxes(range=[0, 100], row=r, col=c)
            elif col in ("macd_hist", "ema_gap"):
                fig.add_hline(y=0, line_width=1, line_color=MUTED, row=r, col=c)
            if col != "rsi":
                fig.update_yaxes(tickformat=".1%", row=r, col=c)
    fig.update_layout(height=640, **{**_LAYOUT, "hovermode": "x"})
    return fig


def probability_bar(p_up: float) -> go.Figure:
    """P(up) on a 0-100% track with the 50% no-information line."""
    fig = go.Figure(go.Bar(x=[p_up], y=[""], orientation="h", marker_color=MODEL, width=0.5,
                           hovertemplate="P(up) %{x:.1%}<extra></extra>"))
    fig.add_vline(x=0.5, line_width=1, line_color=MUTED)
    fig.update_layout(height=60, margin={"l": 0, "r": 0, "t": 0, "b": 18}, showlegend=False,
                      xaxis={"range": [0, 1], "tickformat": ".0%", "dtick": 0.25},
                      yaxis={"visible": False})
    return fig


def contribution_bars(top: list[dict]) -> go.Figure:
    """SHAP contributions to the log-odds of 'up' for the newest forecast."""
    frame = pd.DataFrame(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=frame["contribution"], y=frame["feature"], orientation="h",
        marker_color=[UP if v >= 0 else DOWN for v in frame["contribution"]],
        customdata=frame["value"],
        hovertemplate="%{y}<br>contribution %{x:+.4f}<br>value %{customdata:.4g}<extra></extra>"))
    fig.add_vline(x=0, line_width=1, line_color=MUTED)
    fig.update_layout(height=60 + 34 * len(frame), xaxis_title="pushes P(up) down  |  up",
                      **{**_LAYOUT, "hovermode": "closest"})
    return fig


def importance_bars(imp: pd.DataFrame) -> go.Figure:
    frame = imp.sort_values("gain_share").tail(15)
    fig = go.Figure(go.Bar(
        x=frame["gain_share"], y=frame["feature"], orientation="h", marker_color=MODEL,
        customdata=frame["top_share"],
        hovertemplate="%{y}<br>gain share %{x:.1%}<br>in top set in %{customdata:.0%} of folds"
                      "<extra></extra>"))
    fig.update_layout(height=60 + 26 * len(frame), xaxis_tickformat=".0%",
                      xaxis_title="Share of split gain (mean over folds)",
                      **{**_LAYOUT, "hovermode": "closest"})
    return fig
