"""Dated, local 15-minute detector reports. Reads only the shadow ledger."""

import json
import logging
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from string import Template

from focus15_daily import DAY, STEP, comparisons, csv_text
from shadow_models import MODELS, NAMES

from wintrader.surge import PAIRS

PAGE = Path(__file__).with_suffix(".html")


def daily_data(db, now):
    days = comparisons(db, NAMES, now)
    coverage = defaultdict(int)
    events = defaultdict(list)
    for date, pair, n in db.execute("""
        SELECT date(origin,'unixepoch'),pair,sum(usable)
        FROM outcomes JOIN signals USING(origin,pair) GROUP BY 1,2"""):
        coverage[date, pair] = n
        coverage[date, "all"] += n
    for origin, pair, price, close, usable, alerts in db.execute("""
        SELECT i.origin,i.pair,i.price,o.price,s.usable,group_concat(i.model)
        FILTER (WHERE i.alert) FROM issued i JOIN outcomes o USING(origin,pair)
        JOIN signals s USING(origin,pair) WHERE o.event
        GROUP BY i.origin,i.pair ORDER BY i.origin,i.pair"""):
        t = datetime.fromtimestamp(origin, UTC)
        names = set((alerts or "").split(","))
        calls = [
            "Caught" if m in names else "Watch only" if m + "_watch" in names else "Missed"
            for m in MODELS
        ]
        events[t.date().isoformat()].append(
            [
                t.strftime("%H:%M"),
                pair.removesuffix("USDT"),
                f"{close / price - 1:+.3%}",
                *calls,
                "Used" if usable else "Fallback",
            ]
        )
    for day in days:
        for r in day["rows"]:
            good = coverage[day["date"], r["pair"]]
            r["pressure_usable"] = good
            r["pressure_fallback"] = r["settled"] - good
        day["events"] = events[day["date"]]
    return days


def pct(n):
    return "—" if n is None else f"{n:.2%}"


def rows_html(rows):
    return "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)


def render(page, day, dates):
    date = day["date"]
    rows = {(r["pair"], r["model"]): r for r in day["rows"]}
    total = rows["all", "focus"]
    sections = {}
    for tier in ("standard", "wide"):
        values = []
        for pair in (*PAIRS, "all"):
            for model in MODELS:
                r = rows[pair, model + ("_watch" if tier == "wide" else "")]
                values.append(
                    [
                        pair.removesuffix("USDT").replace("all", "All"),
                        model.title(),
                        r["settled"],
                        pct(r["accuracy"]),
                        r["events"],
                        r["hits"],
                        r["missed"],
                        r["false_alerts"],
                        pct(r["recall"]),
                        pct(r["precision"]),
                    ]
                )
        sections[tier] = rows_html(values)
    links = "".join(f'<a href="{d}.html">{d}</a>' for d in dates)
    feed = []
    for p in PAIRS:
        r = rows[p, "focus"]
        feed.append(
            f"<span>{p.removesuffix('USDT')} <b>{r['pressure_usable']}/{r['settled']}</b></span>"
        )
    events = (
        rows_html(day["events"]) or '<tr><td colspan="7">No significant moves recorded.</td></tr>'
    )
    return page.substitute(
        date=date,
        state=day["state"],
        links=links,
        refresh='<meta http-equiv="refresh" content="60">' if day["state"] != "Closed" else "",
        scheduled=day["scheduled"],
        settled=total["settled"],
        moves=total["events"],
        missing=total["missing_slots"],
        pending=total["pending"],
        feed="".join(feed),
        events=events,
        **sections,
    )


def include_sync(html, folder, date):
    source = folder / f"{date}.json"
    if not source.is_file():
        return html
    try:
        from sync_report import panels

        info = json.loads(source.read_text(encoding="utf8"))
        if info["date"] != date:
            raise ValueError("Mismatched synchronized report date")
        extra = (
            f"<section><h2>Matched comparison</h2><p>{int(info['pending'])} pending · "
            f"{int(info['missing'])} missing forecasts · "
            f"{int(info['missed_checks'])} missed checks · "
            f"{int(info['warnings'])} additional warnings issued</p>"
            f'<div class="strip"><a href="../../focus15-sync/daily/{date}.html">Check details</a>'
            f'<a href="../../focus15-sync/daily/{date}.csv" download>Four-model CSV</a>'
            "</div></section>"
            + panels(info)
            + "<section><h2>Original three detectors · full day</h2>"
            "<p>Includes any intervals before the fourth detector joined.</p></section>"
        )
        anchor = "<section><h2>Standard alerts</h2>"
        return html.replace(anchor, extra + anchor, 1)
    except (ImportError, OSError, KeyError, TypeError, ValueError):
        logging.exception("Could not include synchronized daily comparison")
        return html


def include_variants(html, folder, date):
    source = folder / f"{date}.json"
    if not source.is_file():
        return html
    try:
        from variant_report import panels

        info = json.loads(source.read_text(encoding="utf8"))
        if info["date"] != date:
            raise ValueError("Mismatched seven-detector date")
        base = f"../../focus15-variants/daily/{date}"
        extra = (
            f'<div class="strip"><a href="{base}.html">Seven-detector details</a>'
            f'<a download href="{base}.csv">Seven-model CSV</a></div>'
            + panels(info)
            + "<section><h2>Earlier trials · longer samples</h2>"
            "<p>These comparisons include intervals before the three variants joined.</p></section>"
        )
        return html.replace("<section>", extra + "<section>", 1)
    except (ImportError, OSError, KeyError, TypeError, ValueError):
        logging.exception("Could not include seven-detector daily comparison")
        return html


def publish(db, out, now, write):
    start, end = db.execute("SELECT start,finish FROM trial").fetchone()
    if now < start:
        return
    folder = out / "daily"
    folder.mkdir(exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("Redirected report folder")
    marker = folder / "generation.json"
    sync = out.parent / "focus15-sync" / "daily"
    latest = sync / "index.html"
    variants = out.parent / "focus15-variants" / "daily"
    seven = variants / "index.html"
    key = json.dumps(
        [
            os.getpid(),
            latest.stat().st_mtime_ns if latest.is_file() else 0,
            seven.stat().st_mtime_ns if seven.is_file() else 0,
            min(now, end) // DAY,
            (min(now, end) - 10) // STEP,
            now >= end,
            db.execute("SELECT count(*) FROM signals").fetchone()[0],
            db.execute("SELECT count(*) FROM outcomes").fetchone()[0],
        ]
    )
    if marker.exists() and marker.read_text() == key and (folder / "index.html").is_file():
        return
    days = daily_data(db, now)
    dates = [day["date"] for day in reversed(days)]
    template = Template(PAGE.read_text(encoding="utf8"))
    for day in days:
        date = day["date"]
        html = render(template, day, dates if date == dates[0] else [date])
        html = include_sync(html, sync, date)
        html = include_variants(html, variants, date)
        for suffix, body in (("html", html), ("csv", csv_text(day["rows"]))):
            path = folder / f"{date}.{suffix}"
            if not path.exists() or path.read_text(encoding="utf8") != body:
                write(path, body)
        if date == dates[0]:
            write(folder / "index.html", html)
    write(marker, key)


def update(db, out, now, write):
    try:
        publish(db, out, now, write)
    except Exception:
        logging.exception("Daily shadow export failed. Retrying on the next update.")
