"""Build daily desktop comparisons from the immutable ledger, grouped by UTC origin."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from wintrader.surge import PAIRS

DAY = 86400
STEP = 900
TEMPLATE = Path(__file__).with_suffix(".html")


def ratio(n, d):
    return n / d if d else None


def comparisons(db, names, now):
    start, finish = db.execute("SELECT start,finish FROM trial").fetchone()
    # All models share the same origin and coin. Sum counts before computing ratios.
    counts = {}
    for key, pair, model, issued, settled, events, alerts, hits in db.execute("""
        SELECT CAST(i.origin/86400 AS INTEGER), i.pair,i.model,
               count(*),count(o.event),total(o.event),
               total(CASE WHEN o.event IS NOT NULL THEN i.alert ELSE 0 END),
               total(i.alert*o.event)
        FROM issued i LEFT JOIN outcomes o USING(origin,pair)
        GROUP BY 1,2,3"""):
        counts[key, pair, model] = (issued, settled, int(events), int(alerts), int(hits))
    days = []
    for day in range(start // DAY, min(int(now), finish - 1) // DAY + 1):
        date = datetime.fromtimestamp(day * DAY, UTC).date().isoformat()
        first = max(start, day * DAY)
        stop = min(finish, (day + 1) * DAY)
        # Only count a missing issue after its ten-second window has passed.
        due = max(0, min((stop - first) // STEP, int((now - first - 10) // STEP) + 1))
        rows = []
        for scope in ("all", *PAIRS):
            coins = PAIRS if scope == "all" else (scope,)
            by_model = {}
            for model in names:
                parts = [counts.get((day, p, model), (0,) * 5) for p in coins]
                issued, n, events, alerts, hits = map(sum, zip(*parts, strict=True))
                fp = alerts - hits
                missed = events - hits
                by_model[model] = dict(
                    utc_date=date,
                    pair=scope,
                    model=model,
                    issued=issued,
                    settled=n,
                    pending=issued - n,
                    missing_slots=max(0, due * len(coins) - issued),
                    events=events,
                    alerts=alerts,
                    hits=hits,
                    false_alerts=fp,
                    missed=missed,
                    accuracy=ratio(n - fp - missed, n),
                    false_rate=ratio(fp, n - events),
                    precision=ratio(hits, alerts),
                    recall=ratio(hits, events),
                )
            for model, r in by_model.items():
                focus = by_model["focus_watch" if model.endswith("_watch") else "focus"]
                if (r["settled"], r["issued"], r["events"]) != (
                    focus["settled"],
                    focus["issued"],
                    focus["events"],
                ):
                    raise ValueError("Daily rows are unmatched")
                r["focused_accuracy_gain_pp"] = (
                    100 * (focus["accuracy"] - r["accuracy"]) if r["settled"] else None
                )
                r["focused_false_alarms_avoided"] = (
                    r["false_alerts"] - focus["false_alerts"] if r["settled"] else None
                )
                rows.append(r)
        pending = any(r["pending"] for r in rows)
        state = "In progress" if now < stop else ("Awaiting outcomes" if pending else "Closed")
        days.append(dict(date=date, state=state, scheduled=(stop - first) // STEP, rows=rows))
    return days


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def publish_days(db, out, names, now, write):
    folder = out / "daily"
    folder.mkdir(exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("Unexpected daily directory")
    start, finish = db.execute("SELECT start,finish FROM trial").fetchone()
    if now < start:
        return
    # The ledger is append-only. Rebuild at the next deadline, settlement or day
    # boundary, and always on a new process so missed reports can be recovered.
    key = [
        os.getpid(),
        int(min(now, finish) // DAY),
        int((min(now, finish) - 10) // STEP),
        db.execute("SELECT count(*) FROM issued").fetchone()[0],
        db.execute("SELECT count(*) FROM outcomes").fetchone()[0],
        now >= finish,
    ]
    marker = folder / "generation.json"
    if marker.exists() and marker.read_text() == json.dumps(key) and (folder / "index.html").exists():
        return
    days = comparisons(db, names, now)
    dates = [d["date"] for d in reversed(days)]
    template = TEMPLATE.read_text(encoding="utf8")
    for day in days:
        date = day["date"]
        data = dict(day=day, names=names, dates=dates if date == dates[0] else [date])
        html = template.replace(
            "__DAILY_DATA__", json.dumps(data, allow_nan=False).replace("<", "\\u003c")
        )
        for suffix, body in (("html", html), ("csv", csv_text(day["rows"]))):
            dest = folder / f"{date}.{suffix}"
            if not dest.exists() or dest.read_text(encoding="utf8") != body:
                write(dest, body)
        if date == dates[0]:
            write(folder / "index.html", html)
    write(marker, json.dumps(key))


def update(db, out, names, now, write):
    # Report failures must never interrupt prospective issuance.
    try:
        publish_days(db, out, names, now, write)
    except Exception:
        logging.exception("Daily comparison export failed. Will retry on next heartbeat.")
