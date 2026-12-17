"""Model cards: one Markdown file per served model, written from the registry.

A card records exactly what is being served: version, feature-set hash, data range,
the gate thresholds it was judged against and its walk-forward validation numbers.
``wintrader model-cards`` regenerates them; nothing in a card is typed by hand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from wintrader import registry
from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.store.base import Store, dataset_id

INDEX = "MODEL_CARD.md"


def card_name(symbol: str, horizon: str) -> str:
    return f"{symbol.replace('/', '-')}-{horizon}.md"


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _check(passed: bool) -> str:
    return "pass" if passed else "FAIL"


def _training_start(cfg: AppConfig, store: Store, bundle: registry.ModelBundle) -> pd.Timestamp:
    """First bar of the production fit: the rolling window before ``train_end``, limited
    by where the stored history (after the feature warm-up) begins."""
    bar = timeframe_to_timedelta(cfg.data.base_timeframe)
    first = store.read(dataset_id("ohlcv", cfg.data.exchange, cfg.data.base_timeframe,
                                  bundle.symbol)).index[0] + cfg.cv.warmup_bars * bar
    end = pd.Timestamp(bundle.train_end)
    if cfg.cv.max_train_bars is None:
        return first
    return max(first, end - cfg.cv.max_train_bars * bar)


def render_card(cfg: AppConfig, store: Store, bundle: registry.ModelBundle,
                release: str) -> str:
    v, g, t = bundle.validation, cfg.production.gates.forecast, cfg.production.gates.trading
    excess = v["brier"] - v["brier_prior"]
    pin = (v["pinball"] - v["pinball_base"]) / v["pinball_base"]
    nominal = v["coverage_nominal"]
    forecast_rows: list[tuple[str, str, str, bool]] = [
        ("Effective out-of-sample samples", f"{v['n_effective']:,.0f}",
         f"at least {g.min_effective_samples:,.0f}", v["n_effective"] >= g.min_effective_samples),
        ("Brier score vs base rate", f"{v['brier']:.5f} vs {v['brier_prior']:.5f}",
         f"excess at most {g.max_brier_excess:g}", excess <= g.max_brier_excess),
        ("Quantile (pinball) loss vs unconditional", f"{pin:+.1%}",
         f"at most {g.max_pinball_excess:+.1%}", pin <= g.max_pinball_excess),
        ("q10-q90 coverage", _pct(v["coverage"]),
         f"{_pct(nominal, 0)} +/- {_pct(g.coverage_tolerance, 0)}",
         abs(v["coverage"] - nominal) <= g.coverage_tolerance),
        ("Calibration error (ECE)", f"{v['ece']:.4f}", f"at most {g.max_ece:g}",
         v["ece"] <= g.max_ece),
        ("Leakage flag", "raised" if v["suspected_leakage"] else "not raised", "not raised",
         not (g.forbid_leakage_flag and v["suspected_leakage"])),
    ]
    trading_rows: list[tuple[str, str, str, bool]] = [
        ("Beats buy-and-hold after costs",
         f"Sharpe {v['strategy_sharpe']:.2f} vs {v['sharpe_buy_hold']:.2f}", "required",
         bool(v["beats_buy_hold"]) or not t.require_beats_buy_hold),
        ("Beats every naive baseline after costs",
         f"best baseline Sharpe {v['best_baseline_sharpe']:.2f}", "required",
         bool(v["beats_all_baselines"]) or not t.require_beats_all_baselines),
        ("Deflated Sharpe Ratio", f"{v['dsr']:.4f} over {int(v['n_trials'])} trials",
         f"at least {t.min_dsr:g}", v["dsr"] >= t.min_dsr),
    ]

    def table(rows: list[tuple[str, str, str, bool]]) -> str:
        head = "| Gate | Value | Threshold | Result |\n|---|---|---|---|\n"
        return head + "\n".join(f"| {a} | {b} | {c} | {_check(d)} |" for a, b, c, d in rows)

    start = _training_start(cfg, store, bundle)
    fit_span = (f"{start:%Y-%m-%d %H:%M} to {pd.Timestamp(bundle.train_end):%Y-%m-%d %H:%M} UTC "
                f"(rolling window, at most {cfg.cv.max_train_bars or 'all'} bars; the newest "
                f"{_pct(cfg.cv.calibration_fraction, 0)} calibrate)")
    holdout = (f"{cfg.evaluation.holdout_start} to {cfg.evaluation.holdout_end}: locked, never "
               "used for selection or evaluation")
    edge = ("This model passed the trading gates." if bundle.trading_edge else
            "**No demonstrated trading edge.** Trading this forecast did not beat the "
            "baselines after costs. It is served as a calibrated forecast only.")
    return f"""# Model card: {bundle.symbol} {bundle.horizon}

Release **{release}**. Generated from the model registry by `wintrader model-cards`;
do not edit by hand.

## What it is

A probabilistic forecast for {bundle.symbol} over the next {bundle.horizon}: the
probability that the price is higher (`p_up`), return quantiles (q10 / q50 / q90) and
forecast volatility. Outputs are probabilities with uncertainty, not advice.

{edge}

## Identity

| | |
|---|---|
| Registry name | `{registry.model_name(cfg, bundle.symbol, bundle.horizon)}` |
| Version | {bundle.version} (role: champion) |
| Trained at | {bundle.trained_at} |
| Feature set hash | `{bundle.feature_set_hash}` ({len(bundle.features)} features) |
| Feature groups | {", ".join(cfg.features.groups)} |
| Data version | `{bundle.data_version}` |
| Model | LightGBM: direction (calibrated), quantiles (conformal), volatility |
| Base rate of "up" in training | {_pct(bundle.base_p_up)} |

## Data

| | |
|---|---|
| Production fit | {fit_span} |
| Validation | walk-forward on development data only, before {cfg.evaluation.holdout_start} |
| Validation size | {int(v["n_oos"]):,} out-of-sample rows in {int(v["folds"])} folds |
| Final-test holdout | {holdout} |

The production fit includes rows inside the holdout window. That is recorded in
`results/holdout_access.log`; the fit produces no performance number.

## Forecast-quality gates (decide whether the model is served)

{table(forecast_rows)}

Directional accuracy in validation: {_pct(v["acc"], 2)} (standard error {_pct(v["acc_se"], 2)}).
Volatility forecast beats trailing volatility: {"yes" if v["vol_beats_naive"] else "no"}.

## Trading gates (decide only the trading-edge label)

{table(trading_rows)}

Primary strategy in validation, after costs: Sharpe {v["strategy_sharpe"]:.2f}, total
return {_pct(v["strategy_total_return"])}.

## Limits

- The edge over the base rate is small and lasts about one horizon.
- Validation is on {bundle.symbol} history only; behaviour in a market regime unlike
  the training window is unknown. Daily monitoring checks drift and calibration and
  rolls the model back if its live Brier score falls behind.
- The weekly retrain replaces this version. The card describes the version above.
"""


def write_cards(cfg: AppConfig, store: Store, out_dir: Path, release: str) -> list[Path]:
    """Write one card per champion plus the index. Returns the files written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    rows: list[dict[str, Any]] = []
    for symbol in cfg.data.symbols:
        for horizon in cfg.production.horizons:
            bundle = registry.load(cfg, symbol, horizon, registry.CHAMPION)
            if bundle is None:
                continue
            path = out_dir / card_name(symbol, horizon)
            path.write_text(render_card(cfg, store, bundle, release), encoding="utf-8",
                            newline="\n")
            written.append(path)
            rows.append({"symbol": symbol, "horizon": horizon, "version": bundle.version,
                         "hash": bundle.feature_set_hash, "edge": bundle.trading_edge,
                         "trained": bundle.trained_at[:10], "file": path.name})
    lines = [f"# Model cards: release {release}", "",
             "The models served by this release. One card each; all are generated from the",
             "model registry by `wintrader model-cards`.", "",
             "| Asset | Horizon | Version | Feature set hash | Trained | Trading edge | Card |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['symbol']} | {r['horizon']} | {r['version']} | `{r['hash']}` | {r['trained']} "
              f"| {'yes' if r['edge'] else 'not demonstrated'} | [{r['file']}]({r['file']}) |"
              for r in rows]
    not_served = [f"{s} {h}" for s in cfg.data.symbols for h in cfg.production.horizons
                  if not any(r["symbol"] == s and r["horizon"] == h for r in rows)]
    lines += ["", "Not served (failed a forecast-quality gate): "
              + (", ".join(not_served) or "none") + ".", ""]
    index = out_dir / INDEX
    index.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return [*written, index]
