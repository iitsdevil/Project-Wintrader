"""Local inspection of the desktop snapshot. No recorder, news refresh or ML scheduler."""
import os
import re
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
    from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse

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
        if request.method in ("GET", "HEAD") and re.fullmatch(
            r"/forward-15m/daily/(?:index\.html|[0-9]{4}-[0-9]{2}-[0-9]{2}\.(?:html|csv))", path
        ):
            item = ROOT / "reports/focus15-forward/daily" / Path(path).name
            if item.is_file() and item.resolve() == item:
                return PlainTextResponse(
                    item.read_text(encoding="utf8"),
                    media_type="text/html" if item.suffix == ".html" else "text/csv",
                    headers={"Cache-Control": "no-store"},
                )
            return PlainTextResponse("No report for this date.", status_code=404)
        if path == "/forward-15m" and request.method in ("GET", "HEAD"):
            report = ROOT / "reports/focus15-forward/index.html"
            if report.is_file() and report.resolve() == report:
                return HTMLResponse(
                    report.read_text(encoding="utf8"), headers={"Cache-Control": "no-store"}
                )
            return PlainTextResponse("No desktop trial has been started yet.", status_code=404)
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
