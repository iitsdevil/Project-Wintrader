"""Self-contained HTML report: no external files, opens offline in any browser."""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wintrader.config import AppConfig


@dataclass
class Detail:
    """Everything shown for one asset and horizon (primary training window)."""

    symbol: str
    horizon: str
    net: dict[str, pd.Series]  # strategy name -> net return per bar
    reliability: pd.DataFrame
    by_year: list[dict[str, Any]]
    by_regime: list[dict[str, Any]]
    monte_carlo: dict[str, float]
    sensitivity: list[dict[str, Any]]
    importance: pd.DataFrame  # feature, gain_share, top_share


@dataclass
class ReportData:
    forecast: pd.DataFrame
    strategies: pd.DataFrame  # model variants with flags and DSR
    baselines: pd.DataFrame
    details: list[Detail]
    meta: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------- formatting


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and not math.isfinite(v))


def pct(v: Any, digits: int = 1) -> str:
    return "–" if _missing(v) else f"{v * 100:.{digits}f}%"


def num(v: Any, digits: int = 2) -> str:
    return "–" if _missing(v) else f"{v:.{digits}f}"


def badge(ok: bool, yes: str = "beats", no: str = "fails") -> str:
    return (f'<span class="b ok">✓ {yes}</span>' if ok
            else f'<span class="b bad">✗ {no}</span>')


def table(headers: list[str], rows: list[list[str]], left: int = 1) -> str:
    """``left``: number of leading text columns (left-aligned); the rest are numeric."""
    head = "".join(f'<th class="{"l" if i < left else ""}">{html.escape(h)}</th>'
                   for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"l" if i < left else ""}">{c}</td>'
                         for i, c in enumerate(r)) + "</tr>"
        for r in rows)
    return _wrap_table(head, body)


def _wrap_table(head: str, body: str, cls: str = "") -> str:
    return (f'<div class="scroll"><table class="{cls}"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


# ----------------------------------------------------------------------------- charts


def _sample(n: int, points: int) -> np.ndarray:
    return np.unique(np.linspace(0, n - 1, min(points, n)).astype(int))


def equity_chart(net: dict[str, pd.Series], slots: dict[str, int], points: int,
                 title: str) -> dict[str, Any]:
    first = next(iter(net.values()))
    idx = _sample(len(first), points)
    return {
        "title": title, "xType": "time", "yScale": "log", "yFmt": "x", "base": 1,
        "x": [int(t.timestamp()) for t in first.index[idx]],
        "series": [{"name": name, "slot": slots[name],
                    "y": [round(float(v), 5) for v in (1 + s).cumprod().to_numpy()[idx]]}
                   for name, s in net.items()],
    }


def drawdown_chart(net: dict[str, pd.Series], slots: dict[str, int], points: int,
                   title: str) -> dict[str, Any]:
    """Each plotted point is the deepest drawdown since the previous point, so troughs
    survive the down-sampling."""
    first = next(iter(net.values()))
    idx = _sample(len(first), points)
    series = []
    for name, s in net.items():
        equity = (1 + s).cumprod()
        dd = (equity / equity.cummax() - 1).to_numpy()
        worst = np.minimum.reduceat(dd, np.concatenate([[0], idx[:-1] + 1]))
        series.append({"name": name, "slot": slots[name],
                       "y": [round(float(v), 5) for v in worst]})
    return {"title": title, "xType": "time", "yFmt": "pct", "base": 0, "yZero": True,
            "x": [int(t.timestamp()) for t in first.index[idx]], "series": series}


def calibration_chart(rel: pd.DataFrame, title: str) -> dict[str, Any]:
    x = [round(float(v), 4) for v in rel["predicted"]]
    return {
        "title": title, "xType": "num", "yFmt": "pct", "xFmt": "pct", "markers": True, "h": 220,
        "x": x,
        "series": [
            {"name": "Model", "slot": 1, "y": [round(float(v), 4) for v in rel["observed"]]},
            {"name": "Perfect calibration", "slot": 0, "y": x, "dash": True},
        ],
    }


class _Charts:
    def __init__(self) -> None:
        self.specs: list[dict[str, Any]] = []

    def add(self, spec: dict[str, Any], caption: str) -> str:
        self.specs.append(spec)
        return (f'<figure><figcaption>{html.escape(caption)}</figcaption>'
                f'<div class="chart" data-chart="{len(self.specs) - 1}"></div></figure>')


def heatmap(rows: list[dict[str, Any]], value: str, fmt: Any) -> str:
    """Entry threshold (rows) x taker fee (columns). Blue = positive, red = negative."""
    df = pd.DataFrame(rows).pivot(index="entry_band", columns="fee_bps", values=value)
    scale = max(1e-9, float(np.nanmax(np.abs(df.to_numpy()))))
    head = '<th class="l">|P(up) − 0.5| &gt;</th>' + "".join(
        f"<th>fee {c / 100:.3g}%</th>" for c in df.columns)
    body = ""
    for band, r in df.iterrows():
        cells = ""
        for v in r:
            alpha = 0 if _missing(v) else round(0.6 * abs(v) / scale, 3)
            tone = "pos" if (not _missing(v) and v >= 0) else "neg"
            cells += f'<td class="heat {tone}" style="--a:{alpha}">{fmt(v)}</td>'
        body += f'<tr><td class="l">{band:.2f}</td>{cells}</tr>'
    return _wrap_table(head, body, "hm")


def importance_bars(imp: pd.DataFrame) -> str:
    top = max(1e-12, float(imp["gain_share"].max()))
    rows = "".join(
        f'<div class="bar-row"><span class="bar-name">{html.escape(str(r.feature))}</span>'
        f'<span class="bar-track"><span class="bar" style="width:{r.gain_share / top * 100:.1f}%">'
        f'</span></span><span class="bar-val">{pct(r.gain_share)} · {pct(r.top_share, 0)}</span>'
        "</div>"
        for r in imp.itertuples())
    return f'<div class="bars">{rows}</div>'


# ------------------------------------------------------------------------------ pages

_ASSETS = Path(__file__).parent / "assets"
_CSS = (_ASSETS / "report.css").read_text(encoding="utf-8")
_JS = (_ASSETS / "report.js").read_text(encoding="utf-8")

SLOTS = {"Model (primary)": 1, "Model, unit size": 2, "Buy & hold": 3, "MA crossover": 4}


def _verdict(primary: pd.DataFrame) -> str:
    n, wins = len(primary), int(primary["beats_all_baselines"].sum())
    bh = int(primary["beats_buy_hold"].sum())
    failing = ", ".join(f"{r.symbol} {r.horizon}" for r in primary.itertuples()
                        if not r.beats_all_baselines)
    cls = "verdict pass" if wins == n else "verdict"
    lines = [
        f"<strong>{wins} of {n} primary configurations beat every baseline after costs; "
        f"{bh} of {n} beat buy-and-hold.</strong>",
    ]
    if failing:
        lines.append(f"<p>Fails to beat the baselines after costs: {html.escape(failing)}.</p>")
    best = primary["dsr"].max()
    lines.append(
        f"<p>Highest Deflated Sharpe Ratio among the primary configurations: {num(best)} "
        "(a value near 1 would be convincing; 0.5 or less is what luck alone produces).</p>")
    return f'<div class="{cls}">{"".join(lines)}</div>'


def _strategy_table(primary: pd.DataFrame) -> str:
    rows = [[
        html.escape(r.symbol), r.horizon, pct(r.cagr), num(r.sharpe), num(r.sortino),
        num(r.calmar), pct(r.max_drawdown), pct(r.win_rate), num(r.profit_factor),
        f"{int(r.n_trades)}", num(r.turnover_per_year, 0), pct(r.exposure, 0),
        num(r.sharpe_buy_hold), pct(r.total_return), pct(r.total_return_buy_hold),
        num(r.best_baseline_sharpe), num(r.dsr),
        badge(bool(r.beats_buy_hold)), badge(bool(r.beats_all_baselines)),
    ] for r in primary.itertuples()]
    return table(
        ["Asset", "Horizon", "CAGR", "Sharpe", "Sortino", "Calmar", "Max DD", "Win rate",
         "Profit factor", "Trades", "Turnover/yr", "Exposure", "B&H Sharpe", "Total return",
         "B&H return", "Best baseline Sharpe", "DSR", "vs buy & hold", "vs all baselines"],
        rows, left=2)


def _forecast_table(fc: pd.DataFrame) -> str:
    rows = []
    for r in fc.itertuples():
        best_naive = max(r.acc_prior, r.acc_persistence, r.acc_reversal)
        rows.append([
            html.escape(r.symbol), r.horizon, f"{pct(r.acc)} ± {pct(r.acc_se)}",
            pct(best_naive), pct(r.balanced_acc), num(r.f1), num(r.auc, 3),
            f"{num(r.brier, 4)} / {num(r.brier_prior, 4)}",
            f"{num(r.log_loss, 4)} / {num(r.log_loss_prior, 4)}",
            badge(bool(r.direction_beats_baselines)),
            f"{num(r.pinball * 1e4, 2)} / {num(r.pinball_base * 1e4, 2)}",
            badge(bool(r.quantiles_beat_baseline)),
            pct(r.coverage), badge(bool(r.coverage_ok), "ok", "off"),
            f"{num(r.ret_mae * 1e4, 1)} / {num(r.ret_mae_zero * 1e4, 1)}",
            f"{num(r.ret_rmse * 1e4, 1)} / {num(r.ret_rmse_zero * 1e4, 1)}",
            badge(bool(r.point_beats_random_walk)),
            f"{num(r.vol_qlike, 3)} / {num(r.vol_qlike_naive, 3)}",
            f"{num(r.vol_rmse * 1e4, 1)} / {num(r.vol_rmse_naive * 1e4, 1)}",
            badge(bool(r.vol_beats_naive)),
        ])
    return table(
        ["Asset", "Horizon", "Accuracy ± 1 SE", "Best naive acc.", "Balanced acc.", "F1", "AUC",
         "Brier model / base rate", "Log loss model / base rate", "Direction",
         "Pinball model / unconditional (bp)", "Quantiles", "q10–q90 coverage (target 80%)",
         "Coverage", "MAE model / zero (bp)", "RMSE model / zero (bp)", "Point forecast",
         "Vol QLIKE model / naive", "Vol RMSE model / naive (bp)", "Volatility"],
        rows, left=2)


def _window_table(fc: pd.DataFrame, strat: pd.DataFrame, cfg: AppConfig) -> str:
    p = cfg.backtest.primary
    s = strat[(strat["sizing"] == p.sizing) & (strat["entry_band"] == p.entry_band)]
    wide = fc.pivot_table(index=["symbol", "horizon"], columns="window",
                          values=["acc", "brier", "pinball"], sort=False)
    sharpe = s.pivot_table(index=["symbol", "horizon"], columns="window", values="sharpe",
                           sort=False)
    rows = []
    for key in wide.index:
        cells = [html.escape(key[0]), key[1]]
        for w in cfg.backtest.windows:
            cells += [pct(wide.loc[key, ("acc", w)]), num(wide.loc[key, ("brier", w)], 4),
                      num(wide.loc[key, ("pinball", w)] * 1e4, 2), num(sharpe.loc[key, w])]
        rows.append(cells)
    headers = ["Asset", "Horizon"] + [
        f"{w}: {m}" for w in cfg.backtest.windows
        for m in ("accuracy", "Brier", "pinball (bp)", "Sharpe")]
    return table(headers, rows, left=2)


def _detail(d: Detail, charts: _Charts, cfg: AppConfig, open_: bool) -> str:
    points = cfg.backtest.chart_points
    tag = f"{d.symbol} {d.horizon}"
    dd_net = {k: v for k, v in d.net.items() if k in ("Model (primary)", "Buy & hold")}
    year_rows = [[
        str(r["year"]), f"{r['bars']}", pct(r["ret"]), num(r["sharpe"]), pct(r["max_drawdown"]),
        pct(r["ret_buy_hold"]), num(r["sharpe_buy_hold"]), pct(r["acc"]),
        badge(bool(r["beats_buy_hold"])),
    ] for r in d.by_year]
    regime_rows = [[
        r["regime"], pct(r["share"], 0), pct(r["ann_return"]), num(r["sharpe"]),
        pct(r["ann_return_buy_hold"]), num(r["sharpe_buy_hold"]), pct(r["acc"]),
        badge(bool(r["sharpe"] > r["sharpe_buy_hold"])),
    ] for r in d.by_regime]
    mc = d.monte_carlo
    if _missing(mc.get("mc_ret_median")):
        mc_html = (f"<p>Only {int(mc['n_trades'])} trades: too few to resample "
                   f"(minimum {cfg.backtest.monte_carlo.min_trades}).</p>")
    else:
        mc_html = table(
            ["Trades", "Reordered: median max DD", "Reordered: 5% worst max DD",
             "Bootstrap return: 5th pct", "Median", "95th pct", "P(loss)"],
            [[f"{int(mc['n_trades'])}", pct(mc["mc_dd_median"]), pct(mc["mc_dd_p95"]),
              pct(mc["mc_ret_p05"]), pct(mc["mc_ret_median"]), pct(mc["mc_ret_p95"]),
              pct(mc["mc_prob_loss"], 0)]], left=0)
    return f"""<details{' open' if open_ else ''}><summary>{html.escape(tag)}</summary>
{charts.add(equity_chart(d.net, SLOTS, points, f'{tag} equity'),
            'Growth of 1 after costs (log scale), out-of-sample bars only')}
{charts.add(drawdown_chart(dd_net, SLOTS, points, f'{tag} drawdown'),
            'Drawdown from the running peak')}
<div class="two"><div>
{charts.add(calibration_chart(d.reliability, f'{tag} calibration'),
            'Calibration: predicted P(up) vs observed share of up bars (equal-count bins)')}
</div><div><h3>Top features (direction model)</h3>
<p class="sub">Share of split gain, mean over folds · share of folds in the top
{cfg.backtest.top_features}</p>
{importance_bars(d.importance)}</div></div>
<h3>Per year</h3>{table(["Year", "Bars", "Return", "Sharpe", "Max DD", "B&H return", "B&H Sharpe",
                        "Accuracy", "vs buy & hold"], year_rows, left=1)}
<h3>Per market regime</h3>{table(["Regime", "Share of bars", "Ann. return", "Sharpe",
                                 "B&H ann. return", "B&H Sharpe", "Accuracy", "Sharpe vs B&H"],
                                regime_rows, left=1)}
<h3>Monte Carlo trade resampling ({cfg.backtest.monte_carlo.n_paths} paths)</h3>{mc_html}
<h3>Sharpe by entry threshold and taker fee</h3>{heatmap(d.sensitivity, "sharpe", num)}
<h3>Total return by entry threshold and taker fee</h3>{heatmap(d.sensitivity, "total_return", pct)}
</details>"""


def render(data: ReportData, cfg: AppConfig) -> str:
    bt, p = cfg.backtest, cfg.backtest.primary
    strat, meta = data.strategies, data.meta
    primary = strat[strat["primary"]]
    fc_primary = data.forecast[data.forecast["window"] == p.window]
    charts = _Charts()
    sections = []
    for symbol in pd.unique(primary["symbol"]):
        blocks = "".join(_detail(d, charts, cfg, i == 0) for i, d in
                         enumerate(x for x in data.details if x.symbol == symbol))
        sections.append(f"<h2>{html.escape(symbol)}</h2>{blocks}")
    n_all = len(strat)
    all_wins = int(strat["beats_all_baselines"].sum())
    leak = data.forecast[data.forecast["suspected_leakage"]]
    leak_html = ("<p>No run exceeds the leakage accuracy thresholds.</p>" if leak.empty else
                 "<p><strong>Suspected leakage</strong> (accuracy above threshold): "
                 + html.escape(", ".join(f"{r.symbol} {r.horizon} {r.window}"
                                         for r in leak.itertuples())) + "</p>")
    costs = cfg.costs
    chart_json = json.dumps(charts.specs, separators=(",", ":")).replace("</", "<\\/")
    funding = ("stored funding rates, signed (longs pay a positive rate, shorts receive it)"
               if bt.funding == "actual" else "an assumed constant rate on |position|")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wintrader backtest report</title><style>{_CSS}</style></head><body><main>
<h1>Wintrader backtest report</h1>
<p class="sub">Development data only, out-of-sample bars {html.escape(meta['span'])}.
The final-test holdout (from {html.escape(cfg.evaluation.holdout_start)}) was not used.
Generated {html.escape(meta['generated'])}.</p>
{_verdict(primary)}
<h2>Strategy after costs — primary configuration</h2>
<p>Fixed in advance: {p.window} training window, {p.sizing.replace('_', '-')} sizing, trade when
|P(up) − 0.5| &gt; {p.entry_band}. Taker fee {costs.taker_fee_bps / 100:.3g}% and slippage
{costs.slippage_bps / 100:.3g}% per side, {bt.latency_bars}-bar execution latency.</p>
{_strategy_table(primary)}
<h2>Forecast quality — {p.window} window</h2>
<p>Each pair is model / naive baseline; lower is better for every loss. bp = 0.01%.</p>
{_forecast_table(fc_primary)}
{leak_html}
<h2>Rolling vs expanding training window</h2>
{_window_table(data.forecast, strat, cfg)}
<h2>Multiple testing</h2>
<p>{n_all} strategy variants were simulated here (windows × sizings × entry thresholds × assets ×
horizons) on top of {meta['prior_trials']} variants from earlier studies: {meta['n_trials']} trials
in total. {all_wins} of the {n_all} pass the beats-all-baselines test; the highest Deflated Sharpe
Ratio among all of them is {num(strat['dsr'].max())}.</p>
{''.join(sections)}
<h2>Method</h2>
<ul>
<li>Purged, embargoed walk-forward: each {cfg.cv.test_bars}-bar test block is predicted by models
fitted and calibrated on earlier rows only, with a gap of horizon + {cfg.cv.embargo_bars} bars.
Rolling = last {cfg.cv.max_train_bars} bars; expanding = all earlier bars.</li>
<li>A signal from the close of bar t is filled at the close of bar t+{bt.latency_bars} and first
earns on the following bar. Each signal is held for the horizon as one of h overlapping
sub-positions.</li>
<li>Volatility-target sizing: position = min({bt.sizing.max_leverage:g}, {bt.sizing.target_vol:.0%}
/ predicted annualised volatility), using the model's own out-of-sample volatility forecast.</li>
<li>Funding: {funding}; bars without a stored rate are charged {costs.funding_bps_per_8h:g} bp
per 8h. Buy-and-hold is a spot holding: one entry cost, no funding.</li>
<li>A trade is a run of bars on one side of the market. Win rate, profit factor and the Monte
Carlo resampling are computed on those trades.</li>
<li>Market regime: trailing {bt.market_regime.window}-bar return above
+{bt.market_regime.threshold:.0%} is bull, below −{bt.market_regime.threshold:.0%} bear, otherwise
sideways; known before the bar starts.</li>
<li>"Beats buy-and-hold" needs a higher Sharpe ratio and a higher total return. "Beats all
baselines" also needs a higher Sharpe than volatility-targeted buy-and-hold, the MA crossover and
the reversal rule, and a positive return.</li>
<li>Feature importance is split gain measured on each fold's training rows; it shows what the
model used, not what predicts out of sample.</li>
</ul>
</main><script type="application/json" id="chart-data">{chart_json}</script>
<script>{_JS}</script></body></html>"""
    return doc
