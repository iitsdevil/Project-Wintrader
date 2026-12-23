"""Local dashboard and public data recorder. No order submission."""

import argparse
import errno
import logging
import os
import socket
import sys
import threading
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8792/"
# This copy's own code: the Python environment can have another copy installed.
sys.path.insert(0, str(ROOT / "src"))
# The math library sets aside about 30 MB per processor core, twice, in every program. Nothing
# here needs that, and one thread gives the same forecasts (checked bit by bit, 2026-12-23).
# Must come before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", help="log here, rotated (5 files of 5 MB), not to the console")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            handlers=[RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=5,
                                          encoding="utf-8", delay=True)],
        )
    try:
        # Taken before anything else loads, so a second copy never starts a recorder.
        address = socket.create_server(("127.0.0.1", 8792))
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        print("Wintrader is already running at", URL)
        return 0
    if sys.stdout is None or sys.stderr is None:
        # Started by the Windows task without a console: a crash must still leave a trace, and
        # libraries that print must not fail.
        os.makedirs("logs", exist_ok=True)
        sink = open("logs/site_console.log", "w", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout, sys.stderr = sys.stdout or sink, sys.stderr or sink

    import uvicorn

    from wintrader import keeper
    from wintrader.collector import run
    from wintrader.config import load_config
    from wintrader.serve.api import create_app

    cfg = load_config("configs/default.yaml")

    @asynccontextmanager
    async def lifespan(app):
        stop = threading.Event()
        worker = threading.Thread(target=run, args=(cfg, stop), daemon=True)
        worker.start()
        keeper.start(cfg, ROOT, stop)
        try:
            yield
        finally:
            stop.set()
            worker.join(timeout=10)

    app = create_app(cfg)
    app.router.lifespan_context = lifespan
    style = {"log_config": None} if args.log_file else {}
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8792, **style))
    try:
        server.run(sockets=[address])
    except KeyboardInterrupt:
        pass
    return 0 if server.started else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        logging.exception("The site stopped")
        sys.exit(1)
