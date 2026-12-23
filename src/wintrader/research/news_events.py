"""News event study: how fast does free news data (GDELT) see big crypto news, and how
much of the price move has already happened by then? (``research --step news_events``)

For a handful of large, sudden news events with a documented first-report time, this
lines up three clocks at 15-minute resolution:

1. **first report**  the original post or announcement (the time is from a primary or
                     well-documented source, noted with each event)
2. **GDELT**         the first 15-minute batch in which GDELT's count of matching
                     articles jumps well above its level of the hours before, plus the
                     time before that batch could be read
3. **price**         BTC, ETH and SOL spot prices from the stored 15-minute candles

GDELT data comes from its raw 15-minute files (the "GKG" files it publishes for heavy
users), because its free search API refused every request on 2026-12-14. Each file is
read in memory and only the article counts are kept (``reports/gdelt_cache``).

The key number is the share of the next day's price move that had already happened by
the time GDELT could have told us. It is a descriptive check on development data, not a
traded strategy, so it adds no trials.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from wintrader.config import AppConfig
from wintrader.data.ohlcv import load_ohlcv
from wintrader.holdout import guard_development, holdout_start
from wintrader.research.common import save
from wintrader.store.base import Store

log = logging.getLogger(__name__)
GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
CRYPTO_QUERY = "(bitcoin OR cryptocurrency OR crypto)"
GKG = "http://data.gdeltproject.org/gdeltv2/{:%Y%m%d%H%M%S}.gkg.csv.zip"
# a match needs one term from EVERY group (AND of ORs), searched in the article's URL,
# organisations, names and themes, lower-cased, with - and _ read as spaces
Terms = tuple[tuple[str, ...], ...]
CRYPTO_TERMS: Terms = (("bitcoin", "crypto", "ethereum", "solana", "stablecoin"),)
_GKG_COLUMNS = {4: "url", 7: "themes", 13: "orgs", 15: "tone", 23: "names"}
COINS = ("BTC/USDT", "ETH/USDT", "SOL/USDT")
BUCKET = pd.Timedelta(minutes=15)
# GDELT publishes a 15-minute batch after it closes; assume another 15 minutes before
# an API call can see it. Conservative: a live system could not act sooner.
GDELT_DELAY = pd.Timedelta(minutes=15)


@dataclass(frozen=True)
class Event:
    key: str
    title: str
    first_report: pd.Timestamp  # UTC
    source: str  # where the time comes from
    query: str  # GDELT search for this story (free API form)
    terms: Terms  # the same story for the raw files
    note: str = ""


EVENTS = (
    Event("ftx", "Binance agrees to buy FTX", pd.Timestamp("2022-11-08 16:09", tz="UTC"),
          "CZ's post on X (time decoded from the post ID)", "FTX", (("ftx",),)),
    Event("sec_fake", "Fake SEC post: 'Bitcoin ETFs approved'",
          pd.Timestamp("2024-01-09 21:11", tz="UTC"),
          "Reuters: SEC X account post, about 4:11 pm ET", '"bitcoin ETF"',
          (("bitcoin",), ("etf", "securities and exchange commission")),
          "The post was false and deleted within minutes."),
    Event("bybit", "Bybit hack ($1.4bn of ETH)", pd.Timestamp("2025-02-21 14:16", tz="UTC"),
          "theft transaction on-chain at 14:16 UTC; Bybit's CEO confirmed at 15:44",
          "Bybit", (("bybit",),)),
    Event("reserve", "Trump names SOL, XRP, ADA for a US crypto reserve",
          pd.Timestamp("2025-03-02 15:24", tz="UTC"),
          "Truth Social post (time decoded from the post ID)", '"crypto reserve"',
          (("reserve",), ("crypto", "bitcoin", "xrp", "solana")),
          "A second post naming BTC and ETH followed at 17:11 UTC."),
    Event("tariffs", "Trump tariff threat against China, then the 10/10 crash",
          pd.Timestamp("2025-10-10 14:57", tz="UTC"),
          "CoinGecko's timeline of the 10 October crash", "tariffs China",
          (("tariff",), ("china", "chinese")),
          "The 100% tariff post came that evening; the liquidation cascade hit at 21:15 UTC."),
)


# ------------------------------------------------------------------------------- GDELT


def fetch_timeline(query: str, start: pd.Timestamp, end: pd.Timestamp, cache: Path,
                   spacing_s: float = 15.0, tries: int = 6) -> pd.DataFrame:
    """Article counts per 15 minutes (spans under 72 hours) from GDELT's free DOC API,
    cached on disk. GDELT allows few requests, so calls are spaced and a refusal
    (HTTP 429) is retried after a growing pause."""
    params = {"query": query, "mode": "timelinevolraw", "format": "json",
              "startdatetime": start.strftime("%Y%m%d%H%M%S"),
              "enddatetime": end.strftime("%Y%m%d%H%M%S")}
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    path = cache / f"{key}.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        for attempt in range(tries):
            time.sleep(spacing_s * (1 if attempt == 0 else 4 * attempt))
            resp = requests.get(GDELT, params=params, timeout=60,
                                headers={"User-Agent": "research-client"})
            if resp.status_code == 429:
                log.warning("GDELT asked to slow down; waiting (attempt %d)", attempt + 1)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        else:
            raise RuntimeError("GDELT kept refusing requests (HTTP 429)")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    points = payload["timeline"][0]["data"] if payload.get("timeline") else []
    frame = pd.DataFrame({
        "articles": [float(p["value"]) for p in points],
        "all_articles": [float(p.get("norm", np.nan)) for p in points]},
        index=pd.DatetimeIndex([pd.Timestamp(p["date"]) for p in points]))
    return frame.sort_index()


def matches(text: pd.Series, terms: Terms) -> pd.Series:
    """Rows of ``text`` (lower-case) containing one term from every group."""
    ok = pd.Series(True, index=text.index)
    for group in terms:
        hit = pd.Series(False, index=text.index)
        for term in group:
            hit |= text.str.contains(term, regex=False)
        ok &= hit
    return ok


def count_file(raw: bytes, specs: dict[str, Terms]) -> dict[str, float]:
    """Article counts (and mean tone of the matches) in one zipped GKG file."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        data = z.read(z.namelist()[0])
    frame = pd.read_csv(io.BytesIO(data), sep="\t", header=None, usecols=list(_GKG_COLUMNS),
                        dtype=str, quoting=3, on_bad_lines="skip", encoding="utf-8",
                        encoding_errors="replace").rename(columns=_GKG_COLUMNS).fillna("")
    text = (frame["url"] + " " + frame["orgs"] + " " + frame["names"] + " "
            + frame["themes"]).str.lower().str.replace(r"[-_/]", " ", regex=True)
    tone = pd.to_numeric(frame["tone"].str.split(",").str[0], errors="coerce")
    out: dict[str, float] = {"all": float(len(frame))}
    for name, terms in specs.items():
        hit = matches(text, terms)
        out[name] = float(hit.sum())
        out[f"{name}_tone"] = float(tone[hit].mean()) if hit.any() else float("nan")
    return out


def file_counts(stamp: pd.Timestamp, specs: dict[str, Terms], cache: Path) -> dict[str, float]:
    """Counts for the raw file stamped ``stamp``, cached on disk. Empty if GDELT has no
    file for that time (it has a few gaps) or it cannot be read after a few tries."""
    tag = hashlib.sha1(json.dumps(specs, sort_keys=True).encode()).hexdigest()[:10]
    path = cache / f"gkg_{stamp:%Y%m%d%H%M%S}_{tag}.json"
    if path.exists():
        return dict(json.loads(path.read_text(encoding="utf-8")))
    for attempt in range(4):
        try:
            resp = requests.get(GKG.format(stamp), timeout=120)
            if resp.status_code == 404:
                return {}
            resp.raise_for_status()
            counts = count_file(resp.content, specs)
            break
        except (requests.RequestException, zipfile.BadZipFile) as exc:
            log.warning("GDELT file %s: %s (attempt %d)", stamp, type(exc).__name__, attempt)
            time.sleep(5 * (attempt + 1))
    else:
        return {}
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(counts), encoding="utf-8")
    return counts


def gkg_counts(start: pd.Timestamp, end: pd.Timestamp, specs: dict[str, Terms], cache: Path,
               workers: int = 4) -> pd.DataFrame:
    """Counts per 15-minute batch from GDELT's raw files, indexed by the START of each
    batch (a file stamped T holds the batch [T - 15 min, T))."""
    stamps = pd.date_range(start.ceil("15min") + BUCKET, end, freq="15min")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda s: file_counts(s, specs, cache), stamps))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(stamps - BUCKET)).sort_index()


def detect_spike(counts: pd.Series, first_report: pd.Timestamp,
                 baseline_hours: tuple[int, int] = (24, 2), factor: float = 3.0,
                 floor: float = 5.0) -> pd.Timestamp | None:
    """Start of the first 15-minute bucket, from six hours before the first report on,
    whose article count is at least ``factor`` x the median of the day before (and at
    least ``floor`` articles). None if the story never stands out."""
    lo, hi = (first_report - pd.Timedelta(hours=h) for h in baseline_hours)
    base = float(counts[(counts.index >= lo) & (counts.index < hi)].median())
    need = max(factor * base, base + floor, floor)
    after = counts[counts.index >= first_report - pd.Timedelta(hours=6)]
    hits = after[after >= need]
    return None if hits.empty else pd.Timestamp(hits.index[0])


# ------------------------------------------------------------------------------- price


def price_at(close: pd.Series, t: pd.Timestamp) -> float:
    """Last close known at time ``t``: the bar that ended at or before ``t``."""
    known = close[close.index + BUCKET <= t]
    return float(known.iloc[-1]) if len(known) else float("nan")


def event_rows(ev: Event, closes: dict[str, pd.Series], story: pd.DataFrame,
               crypto: pd.DataFrame, baseline_hours: tuple[int, int] = (24, 2)
               ) -> list[dict[str, Any]]:
    t0 = ev.first_report
    spike = detect_spike(story["articles"], t0, baseline_hours)
    crypto_spike = detect_spike(crypto["articles"], t0, baseline_hours)
    seen = None if spike is None else spike + BUCKET + GDELT_DELAY
    hourly = None if seen is None else seen.ceil("h") + pd.Timedelta(minutes=30)
    rows = []
    for coin, close in closes.items():
        p0 = price_at(close, t0)

        def move(t: pd.Timestamp | None, p0: float = p0, close: pd.Series = close) -> float:
            return float("nan") if t is None else price_at(close, t) / p0 - 1

        day = move(t0 + pd.Timedelta(hours=24))
        window = close[(close.index >= t0) & (close.index < t0 + pd.Timedelta(hours=24))]
        extreme = window.iloc[int(np.argmax(np.abs(window / p0 - 1)))] / p0 - 1
        rows.append({
            "event": ev.key, "title": ev.title, "coin": coin.split("/")[0],
            "first_report": t0, "time_source": ev.source,
            "gdelt_spike_bucket": spike, "gdelt_readable_at": seen,
            "gdelt_delay_min": None if seen is None else (seen - t0) / pd.Timedelta(minutes=1),
            "hourly_feed_readable_at": hourly,
            "crypto_news_spike_bucket": crypto_spike,
            "move_6h_before": p0 / price_at(close, t0 - pd.Timedelta(hours=6)) - 1,
            "move_15m": move(t0 + BUCKET), "move_1h": move(t0 + pd.Timedelta(hours=1)),
            "move_4h": move(t0 + pd.Timedelta(hours=4)), "move_24h": day,
            "largest_move_24h": float(extreme),
            "move_by_gdelt": move(seen), "move_by_hourly_feed": move(hourly),
            "share_of_24h_move_done_by_gdelt": (
                move(seen) / day if seen is not None and abs(day) > 1e-4 else float("nan")),
            "move_after_gdelt_to_24h": (
                (1 + day) / (1 + move(seen)) - 1 if seen is not None else float("nan")),
        })
    return rows


# ------------------------------------------------------------------------------ report


def chart(ev: Event, closes: dict[str, pd.Series], story: pd.DataFrame,
          seen: pd.Timestamp | None) -> Any:
    from plotly.subplots import make_subplots

    t0 = ev.first_report
    lo, hi = t0 - pd.Timedelta(hours=8), t0 + pd.Timedelta(hours=24)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32],
                        vertical_spacing=0.06,
                        subplot_titles=("Price (100 = price at first report)",
                                        f"GDELT articles per 15 min about: {ev.query}"))
    palette = {"BTC": "#f7931a", "ETH": "#8c8cff", "SOL": "#14f195"}
    for coin, close in closes.items():
        name = coin.split("/")[0]
        part = close[(close.index >= lo) & (close.index <= hi)]
        base = price_at(close, t0)
        fig.add_scatter(x=part.index + BUCKET, y=100 * part / base, name=name, row=1, col=1,
                        line={"color": palette[name], "width": 2})
    s = story["articles"]
    s = s[(s.index >= lo) & (s.index <= hi)]
    fig.add_bar(x=s.index + BUCKET / 2, y=s, name="articles", row=2, col=1,
                marker_color="#64748b", showlegend=False)
    for t, label, color in ((t0, "first report", "#ef4444"),
                            (seen, "GDELT readable", "#3b82f6")):
        if t is not None:
            fig.add_vline(x=t, line_dash="dash", line_color=color)
            fig.add_annotation(x=t, y=1.0, yref="paper", text=label, showarrow=False,
                               font={"color": color}, yanchor="bottom")
    fig.update_layout(height=520, template="plotly_dark", margin={"l": 50, "r": 20, "t": 60},
                      title=f"{ev.title} ({t0:%d %b %Y %H:%M} UTC)",
                      legend={"orientation": "h", "y": -0.12})
    return fig


def run(cfg: AppConfig, store: Store) -> pd.DataFrame:
    cache = Path(cfg.data.reports_dir) / "gdelt_cache"
    start = holdout_start(cfg)  # development data only: cut before the holdout
    closes_all = {}
    for c in COINS:
        close = load_ohlcv(store, cfg.data.exchange, c, "15m")["close"]
        closes_all[c] = close[close.index < start]
    rows: list[dict[str, Any]] = []
    figures = []
    for ev in EVENTS:
        t0 = ev.first_report
        lo, hi = t0 - pd.Timedelta(hours=30), t0 + pd.Timedelta(hours=36)  # < 72 h: 15-min
        closes = {}
        for coin, close in closes_all.items():
            part = close[(close.index >= lo) & (close.index < hi)]
            guard_development(part.index, cfg, f"{coin} prices around {ev.key}")
            if len(part) > 100:
                closes[coin] = part
        counts = gkg_counts(t0 - pd.Timedelta(hours=6), t0 + pd.Timedelta(hours=9),
                            {"story": ev.terms, "crypto": CRYPTO_TERMS}, cache)
        story = counts.rename(columns={"story": "articles"})
        crypto = counts.rename(columns={"crypto": "articles"})
        event = event_rows(ev, closes, story, crypto, baseline_hours=(6, 2))
        rows += event
        figures.append((ev, chart(ev, closes, story, event[0]["gdelt_readable_at"])))
        log.info("%s: GDELT readable %s after the first report", ev.key,
                 event[0]["gdelt_delay_min"])
    table = save(rows, cfg, "news_events")
    page = ["<!doctype html><html><head><meta charset='utf-8'><title>News event study</title>",
            "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>",
            "<style>body{background:#0b1220;color:#e6ebf5;font-family:system-ui;margin:24px}"
            "p,li{color:#93a0bb;max-width:900px}</style></head><body>",
            "<h1>Does free news data (GDELT) arrive in time?</h1>",
            "<p>Red line: when the news first appeared. Blue line: when GDELT's article count "
            "could first have shown it. Prices are spot BTC, ETH and SOL, 15-minute candles."
            "</p>"]
    def pct(v: float) -> str:
        return "–" if v is None or not np.isfinite(v) else f"{100 * v:+.1f}%"

    head = ("<tr><th>Event</th><th>Coin</th><th>GDELT readable after first report</th>"
            "<th>Move in first hour</th><th>Move by GDELT time</th>"
            "<th>Move after GDELT time, to +24h</th><th>Move over 24h</th></tr>")
    def minutes(v: float | None) -> str:
        return "–" if v is None else f"{v:+.0f} min"

    body = "".join(
        f"<tr><td>{r['title']}</td><td>{r['coin']}</td><td>{minutes(r['gdelt_delay_min'])}</td>"
        f"<td>{pct(r['move_1h'])}</td><td>{pct(r['move_by_gdelt'])}</td>"
        f"<td>{pct(r['move_after_gdelt_to_24h'])}</td><td>{pct(r['move_24h'])}</td></tr>"
        for r in rows)
    page.append("<style>table{border-collapse:collapse;margin:12px 0 24px}td,th{border-bottom:"
                "1px solid #24314f;padding:4px 10px;text-align:right}td:first-child,"
                "th:first-child{text-align:left}</style>")
    page.append(f"<table><thead>{head}</thead><tbody>{body}</tbody></table>")
    for ev, fig in figures:
        if ev.note:
            page.append(f"<p>{ev.note} Time source: {ev.source}.</p>")
        else:
            page.append(f"<p>Time source: {ev.source}.</p>")
        page.append(fig.to_html(full_html=False, include_plotlyjs=False))
    page.append("</body></html>")
    out = Path(cfg.research.results_dir) / "news_events.html"
    out.write_text("\n".join(page), encoding="utf-8")
    log.info("report written to %s", out)
    return table
