"""Local dashboard and public data recorder. No order submission."""

import argparse
import ctypes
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", help="log here, rotated (5 files of 5 MB), not to the console")
    parser.add_argument("--hide-window", action="store_true",
                        help="Windows sign-in task: hide the console, where a stray Ctrl+C stops it")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.hide_window:
        ctypes.windll.user32.ShowWindow(ctypes.windll.kernel32.GetConsoleWindow(), 0)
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

    import uvicorn

    from wintrader.collector import run
    from wintrader.config import load_config
    from wintrader.serve.api import create_app

    cfg = load_config("configs/default.yaml")

    @asynccontextmanager
    async def lifespan(app):
        stop = threading.Event()
        worker = threading.Thread(target=run, args=(cfg, stop), daemon=True)
        worker.start()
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
