"""Command line: ``python -m wintrader {ingest|quality|evaluate|forecast}``."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from wintrader.config import AppConfig, load_config
from wintrader.features.inputs import FeatureInputs, load_feature_inputs
from wintrader.ingest import JobResult, build_jobs, run_jobs
from wintrader.pipeline import evaluate_symbol, latest_forecast
from wintrader.quality import log_report, quality_report
from wintrader.store import ParquetStore


def _load(cfg: AppConfig, symbol: str) -> FeatureInputs:
    return load_feature_inputs(ParquetStore(cfg.data.data_dir), cfg, symbol)


def _symbols(cfg: AppConfig, args: argparse.Namespace) -> list[str]:
    return args.symbols or cfg.data.symbols


def _jobs(cfg: AppConfig, args: argparse.Namespace) -> list:
    jobs = build_jobs(cfg, args.symbols)
    return [j for j in jobs if not args.only or j.group in args.only]


def _quality(cfg: AppConfig, jobs: list, results: list[JobResult]) -> None:
    now = pd.Timestamp.now(tz="UTC")
    report = quality_report(
        jobs, ParquetStore(cfg.data.data_dir), cfg.ingest.quality, now, results
    )
    path = Path(cfg.data.reports_dir) / "data_quality.json"
    table = log_report(report, path, now)
    with pd.option_context("display.width", 250, "display.max_columns", 20,
                           "display.max_colwidth", 60, "display.max_rows", 200):
        print(table.to_string())
    print(f"\n{table['status'].value_counts().to_dict()}  full report: {path}")


def cmd_ingest(cfg: AppConfig, args: argparse.Namespace) -> None:
    jobs = _jobs(cfg, args)
    results = run_jobs(jobs, ParquetStore(cfg.data.data_dir))
    _quality(cfg, jobs, results)


def cmd_quality(cfg: AppConfig, args: argparse.Namespace) -> None:
    _quality(cfg, _jobs(cfg, args), [])


def _summary_row(symbol: str, horizon: str, m: dict) -> dict:
    d, q, v, s = m["direction"], m["quantiles"], m["volatility"], m["strategies_after_costs"]
    return {
        "symbol": symbol, "h": horizon, "n_eff": m["n_effective"],
        "acc": d["accuracy"], "se": d["accuracy_se"], "acc_prior": d["baseline_prior_accuracy"],
        "acc_rev": d["baseline_reversal_accuracy"],
        "auc": d["auc"], "brier": d["brier"], "brier_prior": d["baseline_prior_brier"],
        "ece": d["ece"], "pinball": q["pinball"], "pinball_base": q["baseline_unconditional_pinball"],
        "cover": q["coverage"], "qlike": v["qlike"], "qlike_naive": v["baseline_naive_qlike"],
        "sharpe": s["model"]["sharpe"], "sharpe_gross": s["model"]["sharpe_gross"],
        "sharpe_bh": s["buy_hold"]["sharpe"], "sharpe_ma": s["ma_cross"]["sharpe"],
        "leak?": m["suspected_leakage"],
    }


def cmd_evaluate(cfg: AppConfig, args: argparse.Namespace) -> None:
    out_dir = Path(cfg.data.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    rows = []
    for symbol in _symbols(cfg, args):
        results = evaluate_symbol(_load(cfg, symbol), cfg)
        summary[symbol] = {}
        for name, res in results.items():
            tag = f"{symbol.replace('/', '-')}_{name}"
            res.predictions.to_parquet(out_dir / f"{tag}_oos_predictions.parquet")
            summary[symbol][name] = res.metrics
            rows.append(_summary_row(symbol, name, res.metrics))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))
    print(f"\nfull metrics: {out_dir / 'summary.json'}")


def cmd_forecast(cfg: AppConfig, args: argparse.Namespace) -> None:
    out = {
        symbol: latest_forecast(_load(cfg, symbol), cfg)
        for symbol in _symbols(cfg, args)
    }
    print(json.dumps(out, indent=2))


COMMANDS = {
    "ingest": cmd_ingest, "quality": cmd_quality, "evaluate": cmd_evaluate,
    "forecast": cmd_forecast,
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="wintrader")
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--symbols", nargs="*", help="override data.symbols")
    parser.add_argument("--only", nargs="*", help="ingest/quality: limit to feed groups",
                        choices=["ohlcv", "derivatives", "onchain", "sentiment", "macro"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    COMMANDS[args.command](load_config(args.config), args)


if __name__ == "__main__":
    main()
