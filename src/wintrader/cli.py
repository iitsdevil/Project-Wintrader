"""Command line: ``python -m wintrader <command>``; the commands are listed in ``COMMANDS``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from pathlib import Path

import pandas as pd

from wintrader.config import AppConfig, load_config
from wintrader.features.inputs import FeatureInputs, load_feature_inputs
from wintrader.holdout import development_inputs, holdout_start
from wintrader.ingest import JobResult, build_jobs, run_jobs
from wintrader.pipeline import evaluate_symbol
from wintrader.quality import log_report, quality_report
from wintrader.store import ParquetStore


def _load(cfg: AppConfig, symbol: str) -> FeatureInputs:
    """Development data only: everything from the holdout start onward is cut off."""
    bounded = load_feature_inputs(ParquetStore(cfg.data.data_dir), cfg, symbol,
                                  available_before=holdout_start(cfg))
    return development_inputs(bounded, cfg)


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


def cmd_research(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.research import run_step  # heavy imports only when needed

    run_step(args.step, cfg, _symbols(cfg, args), lambda symbol: _load(cfg, symbol))


def cmd_backtest(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.evaluation import run  # heavy imports only when needed

    data = run(cfg, _symbols(cfg, args), lambda symbol: _load(cfg, symbol), reuse=args.reuse)
    cols = ["symbol", "horizon", "cagr", "sharpe", "sortino", "calmar", "max_drawdown",
            "win_rate", "profit_factor", "turnover_per_year", "exposure", "sharpe_buy_hold",
            "best_baseline_sharpe", "dsr", "beats_buy_hold", "beats_all_baselines"]
    primary = data.strategies[data.strategies["primary"]]
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(primary[cols].to_string(index=False))
    failing = primary[~primary["beats_all_baselines"]]
    print(f"\n{len(failing)} of {len(primary)} primary configurations FAIL to beat the "
          f"baselines after costs.\nreport: {cfg.backtest.report}")


def cmd_retrain(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.training import retrain

    results = retrain(cfg, ParquetStore(cfg.data.data_dir), args.symbols)
    for r in results:
        verdict = ("NOT promoted" if not r["approved"] else
                   "PROMOTED to champion, with a trading edge" if r["trading_edge"] else
                   "PROMOTED to champion as a forecast (no demonstrated trading edge)")
        print(f"{r['symbol']} {r['horizon']}: version {r['version']} {verdict}")
        for failure in r["gate_failures"]:
            print(f"    forecast gate failed: {failure}")
        for failure in r["trading_failures"]:
            print(f"    trading gate failed: {failure}")
    passed = sum(r["approved"] for r in results)
    edge = sum(r["trading_edge"] for r in results)
    print(f"\n{passed} of {len(results)} models passed the forecast-quality gates; "
          f"{edge} of them also passed the trading gates.")


def cmd_cycle(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.scheduler import run_cycle

    out = run_cycle(cfg, ParquetStore(cfg.data.data_dir), ingest=not args.no_ingest)
    print(json.dumps(out, indent=1, default=str))


def cmd_monitor(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.monitor.run import run

    report = run(cfg, ParquetStore(cfg.data.data_dir))
    print(json.dumps(report, indent=1, default=str))


def cmd_models(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.registry import list_models

    print(pd.DataFrame(list_models(cfg)).to_string(index=False))


def cmd_schedule(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader import keeper
    from wintrader.scheduler import build_scheduler

    keeper.start(cfg, Path.cwd(), threading.Event())
    sched = build_scheduler(cfg)
    for job in sched.get_jobs():
        logging.getLogger("wintrader").info("job %s: %s", job.id, job.trigger)
    sched.start()


def cmd_serve(cfg: AppConfig, args: argparse.Namespace) -> None:
    import uvicorn

    from wintrader.serve.api import create_app

    if args.with_scheduler:
        from wintrader.scheduler import build_scheduler

        build_scheduler(cfg, blocking=False).start()
    else:
        from wintrader import ops

        ops.start_watchdog_thread(cfg)  # notices a dead scheduler from outside it
    uvicorn.run(create_app(cfg), host=cfg.serving.host, port=cfg.serving.port)


def cmd_dashboard(cfg: AppConfig, args: argparse.Namespace) -> None:
    import subprocess
    import sys
    from pathlib import Path as _Path

    app = _Path(__file__).parent / "dashboard" / "app.py"
    env = {**os.environ, "WINTRADER_CONFIG": args.config}
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.port",
                    str(cfg.dashboard.port), "--server.headless", "true",
                    "--browser.gatherUsageStats", "false"], env=env, check=False)


def cmd_model_cards(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.cards import write_cards

    files = write_cards(cfg, ParquetStore(cfg.data.data_dir), Path(args.out), args.release)
    print("\n".join(str(f) for f in files))


def cmd_live_report(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.monitor import live_report

    report = live_report.run(cfg, ParquetStore(cfg.data.data_dir))
    print("\n".join(live_report.summary_lines(report)))
    print(f"report: {report['path']}")


def cmd_status(cfg: AppConfig, args: argparse.Namespace) -> None:
    """Print the run status and run the self-checks. Exit code 1 if anything is wrong,
    so it doubles as a container health check."""
    from wintrader import ops

    store = ParquetStore(cfg.data.data_dir)
    print(json.dumps(ops.summary(cfg, store), indent=1, default=str))
    problems = ops.watchdog(cfg)
    for text in problems.values():
        print(f"PROBLEM: {text}")
    raise SystemExit(1 if problems else 0)


def cmd_heartbeat(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader import ops

    print("\n".join(ops.heartbeat(cfg, ParquetStore(cfg.data.data_dir))))


def cmd_backup(cfg: AppConfig, args: argparse.Namespace) -> None:
    from wintrader.backup import create_backup

    print(create_backup(cfg))


def cmd_restore(cfg: AppConfig, args: argparse.Namespace) -> None:
    from pathlib import Path as _Path

    from wintrader.backup import latest_backup, restore

    archive = _Path(args.archive) if args.archive else latest_backup(cfg)
    if archive is None:
        raise SystemExit("no backup archive found")
    names = restore(archive, _Path(args.target), force=args.force)
    print(f"restored {', '.join(names)} from {archive.name} into {args.target}")


COMMANDS = {
    "live-report": cmd_live_report, "model-cards": cmd_model_cards, "status": cmd_status,
    "heartbeat": cmd_heartbeat, "backup": cmd_backup, "restore": cmd_restore,
    "ingest": cmd_ingest, "quality": cmd_quality, "evaluate": cmd_evaluate,
    "research": cmd_research, "backtest": cmd_backtest,
    "retrain": cmd_retrain, "cycle": cmd_cycle, "monitor": cmd_monitor, "models": cmd_models,
    "schedule": cmd_schedule, "serve": cmd_serve, "dashboard": cmd_dashboard,
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="wintrader")
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--config",
                        default=os.environ.get("WINTRADER_CONFIG", "configs/default.yaml"))
    parser.add_argument("--no-ingest", action="store_true",
                        help="cycle: predict from stored data without downloading")
    parser.add_argument("--with-scheduler", action="store_true",
                        help="serve: also run the scheduled jobs in this process")
    parser.add_argument("--symbols", nargs="*", help="override data.symbols")
    parser.add_argument("--only", nargs="*", help="ingest/quality: limit to feed groups",
                        choices=["ohlcv", "derivatives", "orderflow", "onchain", "sentiment",
                                 "macro"])
    parser.add_argument("--step", help="research: which study to run",
                        choices=["snr", "selection", "ablation", "deadzone", "volatility",
                                 "models", "sequence", "regime", "tuning", "stable",
                                 "execution", "orderflow", "sizing", "news_events",
                                 "news_history", "news_vol", "summary"])
    parser.add_argument("--reuse", action="store_true",
                        help="backtest: reuse cached predictions instead of retraining")
    parser.add_argument("--out", default="docs/model_cards",
                        help="model-cards: folder to write the cards to")
    parser.add_argument("--release", default="unreleased",
                        help="model-cards: release name printed on the cards")
    parser.add_argument("--archive", help="restore: archive to restore (default: newest)")
    parser.add_argument("--target", default=".", help="restore: folder to restore into")
    parser.add_argument("--force", action="store_true",
                        help="restore: overwrite files that already exist")
    parser.add_argument("--log-file", default=os.environ.get("WINTRADER_LOG_FILE"),
                        help="also log to this file, rotated (5 files of 5 MB)")
    args = parser.parse_args()
    import sys

    if sys.stdout is None or sys.stderr is None:
        # started without a console (pythonw, the Windows logon task): libraries that
        # print progress must not crash on a missing stream, and a crash must leave a trace
        name = (Path(args.log_file).with_name("scheduler_console.log")
                if args.log_file and args.command == "schedule" else Path(os.devnull))
        if args.log_file:
            name.parent.mkdir(parents=True, exist_ok=True)
        sink = open(name, "w", encoding="utf-8", buffering=1)  # noqa: SIM115 - lives as long as we do
        sys.stdout, sys.stderr = sys.stdout or sink, sys.stderr or sink
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:  # rotating file, for runs without a console
        from logging.handlers import RotatingFileHandler

        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=5,
                                            encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    COMMANDS[args.command](load_config(args.config), args)


if __name__ == "__main__":
    main()
