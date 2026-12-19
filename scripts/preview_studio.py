"""Local inspection of the desktop snapshot. No recorder, news refresh or ML scheduler."""
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 8796


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import PlainTextResponse, RedirectResponse

    from wintrader.config import load_config
    from wintrader.serve.api import create_app

    cfg = load_config("configs/default.yaml")
    app: FastAPI = create_app(cfg)
    ledger = cfg.data.data_dir / "pulse.sqlite"
    if ledger.exists():
        app.state.studio_snapshot = int(ledger.stat().st_mtime)

    @app.middleware("http")
    async def inspection_only(request: Request, call_next):
        path = request.url.path
        if path == "/":
            return RedirectResponse("/studio")
        if path == "/studio" or path.startswith(("/static/studio.", "/api/studio/")):
            return await call_next(request)
        return PlainTextResponse("Snapshot preview only", status_code=404)

    with socket.create_server(("127.0.0.1", PORT)) as listener:
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT))
        if "--no-browser" not in sys.argv:
            threading.Timer(1, webbrowser.open, args=[f"http://127.0.0.1:{PORT}/studio"]).start()
        server.run(sockets=[listener])


if __name__ == "__main__":
    main()
