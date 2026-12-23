"""Live crypto news headlines from public RSS feeds, for the website.

Public sources (configured in ``news.feeds``), all free and keyless. A feed
that is down or slow is skipped; the others still deliver. Only the headline, its link,
the source and the times are kept, never article text.

Every headline is stored once (``news.store``), keyed by its link, with two times:
``published`` (what the source says) and ``first_seen`` (when this system first read
it). The second is the honest one for any later test: a forecast can only have used a
headline from the moment it was actually seen. Headlines are not used by the forecasts.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from wintrader.config import AppConfig

log = logging.getLogger(__name__)
COLUMNS = ["link", "title", "source", "published", "first_seen", "coins"]
_lock = threading.Lock()
_last_collect: dict[str, pd.Timestamp] = {}
_statuses: dict[str, dict[str, str]] = {}


@contextmanager
def _exclusive(store: Path) -> Iterator[None]:
    """One writer at a time, across programs: the site and the scheduler share the file.
    SQLite holds the lock, so a program that dies never leaves it behind."""
    store.parent.mkdir(parents=True, exist_ok=True)
    with _lock, closing(sqlite3.connect(store.with_suffix(".lock"), timeout=30)) as con:
        con.execute("BEGIN IMMEDIATE")
        yield


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def parse_feed(raw: bytes, source: str) -> list[dict[str, Any]]:
    """Items of an RSS 2.0 (or Atom) feed: title, link and publication time in UTC.
    Items without a usable http(s) link or time are dropped."""
    root = ET.fromstring(raw)
    out = []
    atom = "{http://www.w3.org/2005/Atom}"
    for item in root.findall(".//item") + root.findall(f".//{atom}entry"):
        title = _clean(item.findtext("title") or item.findtext(f"{atom}title"))
        link = (item.findtext("link") or "").strip()
        if not link:
            node = item.find(f"{atom}link")
            link = (node.get("href") or "") if node is not None else ""
        when = item.findtext("pubDate") or item.findtext(f"{atom}updated") or ""
        try:
            published = (pd.Timestamp(parsedate_to_datetime(when)) if "," in when
                         else pd.Timestamp(when))
            published = published.tz_convert("UTC") if published.tzinfo else (
                published.tz_localize("UTC"))
        except (TypeError, ValueError):
            continue
        if title and pd.notna(published) and link.startswith(("http://", "https://")):
            out.append({"title": title, "link": link, "source": source, "published": published})
    return out


def tag_coins(title: str, coins: dict[str, list[str]]) -> list[str]:
    """Coins a headline is about. A ticker (BTC) must match in capitals as a whole word;
    a name (bitcoin) matches in any case."""
    found = []
    for coin, terms in coins.items():
        for term in terms:
            flags = 0 if term.isupper() else re.IGNORECASE
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", title, flags):
                found.append(coin)
                break
    return found


def read(cfg: AppConfig) -> pd.DataFrame:
    path = Path(cfg.news.store)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_parquet(path)


def _fetch(name: str, url: str, timeout: float) -> tuple[str, list[dict[str, Any]], str | None]:
    try:
        resp = requests.get(url, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0 (compatible; news-reader/1.0)"})
        resp.raise_for_status()
        items = parse_feed(resp.content, name)
        return name, items, None if items else "Empty feed"
    except (requests.RequestException, ET.ParseError) as exc:
        return name, [], type(exc).__name__


def collect(cfg: AppConfig, now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Read every feed, add headlines not seen before, and return what happened per
    source. Existing rows are never changed: ``first_seen`` keeps its first value."""
    n = cfg.news
    with ThreadPoolExecutor(max_workers=len(n.feeds) or 1) as pool:
        results = list(pool.map(lambda kv: _fetch(kv[0], kv[1], n.timeout_s), n.feeds.items()))
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    with _exclusive(Path(n.store)):
        old = read(cfg)
        known = set(old["link"])
        new = []
        for _, items, _ in results:
            for it in items:
                if it["link"] in known or it["published"] > now:
                    continue
                known.add(it["link"])
                tags = tag_coins(it["title"], n.coins)
                if it["source"] == "Solana Status":
                    tags.append("SOL")
                if it["source"] in {"Federal Reserve", "US Treasury OFAC"}:
                    tags.append("US")
                new.append({**it, "first_seen": now, "coins": ",".join(dict.fromkeys(tags))})
        if new:
            frame = pd.concat([old, pd.DataFrame(new, columns=COLUMNS)], ignore_index=True)
            frame = frame.sort_values("published", ascending=False).reset_index(drop=True)
            path = Path(n.store)
            tmp = path.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            os.replace(tmp, path)
        _last_collect[str(n.store)] = now
    status = {name: ("ok" if err is None else err) for name, _, err in results}
    _statuses[str(n.store)] = status
    failed = [k for k, v in status.items() if v != "ok"]
    if failed:
        log.warning("news feeds failed: %s", ", ".join(failed))
    return {"added": len(new), "sources": status}


def latest(cfg: AppConfig, coin: str | None = None, limit: int = 30,
           now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Newest headlines (for one coin, or all), refreshing the feeds first if the last
    read is older than ``news.refresh_minutes``. Works with or without the scheduler."""
    clock = now
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    last = _last_collect.get(str(cfg.news.store))
    status = _statuses.get(str(cfg.news.store))
    if last is None or now - last > pd.Timedelta(minutes=cfg.news.refresh_minutes):
        status = collect(cfg, clock)["sources"]
    frame = read(cfg)
    if coin:
        frame = frame[frame["coins"].str.split(",").apply(lambda cs: coin in cs)]
    frame = frame.sort_values("published", ascending=False).head(limit)
    items = [{"title": r.title, "link": r.link, "source": r.source,
              "published": pd.Timestamp(r.published).isoformat(),
              "first_seen": pd.Timestamp(r.first_seen).isoformat(),
              "coins": [c for c in str(r.coins).split(",") if c]}
             for r in frame.itertuples()]
    return {"items": items, "sources": list(cfg.news.feeds), "status": status,
            "checked": _last_collect[str(cfg.news.store)].isoformat()}
