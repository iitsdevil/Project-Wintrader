"""The website: a live price chart and the forecast for every timeframe, in plain words.

Served by the API (``wintrader serve``) at http://localhost:8000/.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from wintrader import evidence, keeper, news, paper, pulse, studio
from wintrader.config import AppConfig
from wintrader.store.base import Store
from wintrader.web import listing, plain, summary

STATIC = Path(__file__).parent / "static"


class Order(BaseModel):
    """A practice order. It carries no price: the server looks that up."""

    pair: str
    side: str
    key: str
    usd: float | None = None
    share: float | None = None


def mount(app: FastAPI, cfg: AppConfig, store: Store,
          resolve: Any) -> None:
    """Add the site's page and its two data endpoints to ``app``. ``resolve`` turns a
    symbol as typed in a URL into a configured symbol (404 if unknown)."""
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def any_coin(raw: str) -> str:
        """A configured symbol, or any other coin Binance trades against USDT."""
        try:
            return str(resolve(cfg, raw))
        except HTTPException:
            try:
                found = listing.find(raw)
            except (requests.RequestException, ValueError, KeyError) as exc:
                raise HTTPException(502, "Binance unavailable") from exc
            if found is None:
                raise
            return found

    @app.middleware("http")
    async def revalidate(request: Request, call_next: Any) -> Response:
        """The page and its files are small: browsers re-check them on every load, so an
        update is never hidden behind a cached copy."""
        response: Response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/studio", include_in_schema=False)
    def research_page() -> FileResponse:
        return FileResponse(STATIC / "studio.html", headers={"Cache-Control":"no-cache"})

    @app.get("/api/studio/{horizon}")
    def research_data(horizon: str, days: int = Query(7, ge=1, le=30)) -> dict[str, Any]:
        if horizon not in pulse.STEPS:
            raise HTTPException(422, "Unsupported horizon")
        snapshot = getattr(app.state, "studio_snapshot", None)
        report = studio.report(cfg.data.data_dir / "pulse.sqlite",
                               [summary.exchange_pair(s) for s in cfg.data.symbols],
                               horizon, snapshot or int(time.time()), days)
        report["preview"] = snapshot is not None
        try:
            items = news.read(cfg).sort_values("first_seen", ascending=False).head(60)
            report["events"] = [
                dict(title=r.title, at=max(r.published, r.first_seen).timestamp(),
                     coins=r.coins.split(","))
                for r in items.itertuples() if isinstance(r.coins, str)
            ]
        except (OSError, ValueError, KeyError, AttributeError):
            report["events"] = []
        return report

    @app.post("/api/studio/topic")
    def question(body: dict[str, str]) -> dict[str, str]:
        from wintrader.web.questions import topic
        return {"topic": topic(body.get("question", "")[:500])}

    @app.get("/api/coins")
    def coins() -> list[dict[str, str]]:
        return [{"symbol": s, "pair": summary.exchange_pair(s), "name": s.split("/")[0]}
                for s in cfg.data.symbols]

    @app.get("/api/listing")
    def all_coins() -> list[dict[str, str]]:
        """Every coin the search box can open, most traded first."""
        try:
            return listing.coins()
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise HTTPException(502, "Binance unavailable") from exc

    @app.get("/api/score/{symbol}")
    def score(symbol: str) -> list[dict[str, Any]]:
        """The live record of the ranges, for the configured coins only."""
        return plain.score(cfg, resolve(cfg, symbol))

    @app.get("/api/problems")
    def problems() -> list[str]:
        """What the watcher found on its last look, in plain words. Empty when all is well."""
        return keeper.current

    def same_site(request: Request) -> None:
        """Only our own page may change the practice account."""
        if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            raise HTTPException(403, "Open Wintrader to trade")

    practice = cfg.data.data_dir / "paper.sqlite"

    @app.get("/api/paper")
    def paper_account() -> dict[str, Any]:
        """The practice account: pretend money, live prices."""
        return paper.report(practice)

    @app.post("/api/paper/trade")
    def paper_trade(order: Order, request: Request) -> dict[str, Any]:
        same_site(request)
        pair = summary.exchange_pair(any_coin(order.pair))
        try:
            paper.trade(practice, pair, order.side, order.key, order.usd, order.share)
        except paper.Refused as exc:
            raise HTTPException(409, str(exc)) from exc
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(502, "No live price right now, so nothing was traded.") from exc
        except sqlite3.OperationalError as exc:
            raise HTTPException(503, "The practice account is busy. Nothing was traded.") from exc
        return paper.report(practice)

    @app.post("/api/paper/restart")
    def paper_restart(request: Request) -> dict[str, Any]:
        same_site(request)
        paper.restart(practice)
        return paper.report(practice)

    @app.get("/api/market")
    def market() -> list[dict[str, float | str]]:
        """The most traded coins with their price and 24-hour change."""
        try:
            return listing.market()
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise HTTPException(502, "Binance unavailable") from exc

    @app.get("/api/overview/{symbol}")
    def overview(symbol: str) -> dict[str, Any]:
        """The forecast for every timeframe, in plain words, with its track record."""
        return summary.overview(cfg, store, resolve(cfg, symbol))

    @app.get("/api/simple/{symbol}")
    def simple(symbol: str) -> dict[str, Any]:
        """One action and three timeframes, for the simple view."""
        known = any_coin(symbol)
        try:
            return plain.quick_view(cfg, known)
        except requests.RequestException as exc:
            raise HTTPException(502, "Binance unavailable") from exc
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/api/pulse/{symbol}/{horizon}")
    def reference(symbol: str, horizon: str) -> dict[str, Any]:
        pair = summary.exchange_pair(resolve(cfg, symbol))
        if horizon not in pulse.STEPS:
            raise HTTPException(422, "Unsupported horizon")
        try:
            rows = summary.fetch_candles(pair, horizon, pulse.WINDOW + 4, timeout_s=5)
            return pulse.snapshot(rows, pair, horizon, cfg.data.data_dir / "pulse.sqlite")
        except requests.RequestException as exc:
            raise HTTPException(502, "Binance unavailable") from exc
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/api/evidence/{symbol}")
    def observations(symbol: str) -> dict[str, Any]:
        return evidence.observe(cfg, summary.exchange_pair(resolve(cfg, symbol)))

    @app.get("/api/comparisons/{symbol}")
    def comparisons(symbol: str) -> list[dict[str, str]]:
        return evidence.comparisons(summary.exchange_pair(resolve(cfg, symbol)))

    @app.get("/api/news")
    def headlines(coin: str | None = Query(None), limit: int = Query(30, ge=1, le=100)
                  ) -> dict[str, Any]:
        """Newest crypto headlines from the RSS feeds, optionally for one coin."""
        if coin is not None and coin not in cfg.news.coins:
            raise HTTPException(404, f"unknown coin {coin!r}")
        return news.latest(cfg, coin, limit)

    @app.get("/api/candles/{symbol}")
    def candles(symbol: str, interval: str = Query("1h"),
                limit: int = Query(300, ge=10, le=2000)) -> list[dict[str, float]]:
        """Recent spot candles from the exchange, for the chart."""
        pair = summary.exchange_pair(any_coin(symbol))
        if interval not in summary.INTERVALS:
            raise HTTPException(422, f"interval must be one of {summary.INTERVALS}")
        try:
            return summary.chart_candles(pair, interval, limit)
        except (requests.RequestException, ValueError) as exc:
            raise HTTPException(502, f"exchange unavailable: {type(exc).__name__}") from exc
