"""Render the prospective report without contacting any outside service."""

import csv
import io
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import focus15_daily

from wintrader import focus_trial
from wintrader.surge import PAIRS

TEMPLATE = Path(__file__).with_name("focus15_report.html")


def stamp(t):
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def write(path, body):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(body, encoding="utf8")
    temp.replace(path)


def daily(db):
    """One row per coin, model and UTC forecast date. Pending calls are excluded."""
    activity = db.execute("""
        SELECT date(i.origin,'unixepoch') AS utc_date, pair, model,
            count(*) AS settled, sum(event) AS events, sum(alert) AS alerts,
            sum(alert*event) AS hits, sum(alert*(1-event)) AS false_alerts,
            sum((1-alert)*event) AS missed, avg(alert=event) AS accuracy,
            avg((probability-event)*(probability-event)) AS brier
        FROM issued i JOIN outcomes USING(origin,pair)
        GROUP BY utc_date,pair,model ORDER BY utc_date,pair,model""")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([col[0] for col in activity.description])
    writer.writerows(activity)
    return buf.getvalue()


def recent(db):
    rows = db.execute("""
        SELECT o.origin,o.pair,o.event,o.price,i.price,
            max(CASE WHEN model='focus' THEN alert END),
            max(CASE WHEN model='surge' THEN alert END),
            max(CASE WHEN model='focus_watch' THEN alert END),
            max(CASE WHEN model='blend_watch' THEN alert END)
        FROM (SELECT * FROM outcomes ORDER BY origin DESC LIMIT 36) o
        JOIN issued i USING(origin,pair)
        GROUP BY o.origin,o.pair ORDER BY o.origin DESC,o.pair""")
    return [
        dict(
            target=stamp(origin + 900),
            pair=pair,
            event=event,
            change=close / price - 1,
            focus=focus,
            surge=surge,
            focus_watch=wide,
            blend_watch=old,
        )
        for origin, pair, event, close, price, focus, surge, wide, old in rows
    ]


def publish(db, out, names, status, message):
    now = time.time()
    focus15_daily.update(db, out, names, now, write)
    start, end, version = db.execute("SELECT start,finish,version FROM trial").fetchone()
    latest = db.execute("SELECT max(origin) FROM issued").fetchone()[0]
    issued = db.execute("SELECT count(*) FROM issued WHERE model='focus'").fetchone()[0]
    settled = db.execute("SELECT count(*) FROM outcomes").fetchone()[0]
    slots = max(0, min((end - start) // 900, int((now - start - 10) // 900) + 1))
    # A forecast may already be issued before the ten-second deadline.
    due = max(0, min((end - start) // 900, int((now - start) // 900) + 1))
    expected = slots * len(PAIRS)
    done = db.execute(
        "SELECT count(*) FROM issued WHERE model='focus' AND origin<?", (start + slots * 900,)
    ).fetchone()[0]
    info = dict(
        status=status,
        detail=message,
        pid=os.getpid(),
        heartbeat=now,
        updated=stamp(now),
        start=stamp(start),
        end=stamp(end),
        version=version,
        issued=issued,
        settled=settled,
        pending=issued - settled,
        missed_slots=expected - done,
        next=stamp(start + due * 900) if start + due * 900 <= end else None,
        origin=stamp(latest) if latest else None,
        target=stamp(latest + 900) if latest else None,
    )
    rows = focus_trial.summary(db)
    results = []
    for pair, model, p, flag, level, price, delay, close, event in db.execute(
        """
        SELECT i.pair,i.model,i.probability,i.alert,i.threshold,i.price,i.issued-i.origin,
               o.price,o.event FROM issued i LEFT JOIN outcomes o USING(origin,pair)
        WHERE i.origin=? ORDER BY i.pair,i.model""",
        (latest,),
    ):
        results.append(
            dict(
                pair=pair,
                model=model,
                p=p,
                alert=flag,
                level=level,
                price=price,
                delay=delay,
                close=close,
                event=event,
            )
        )
    data = dict(info=info, metrics=rows, latest=results, names=names, pairs=PAIRS, recent=recent(db))
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "pair",
            "model",
            "n",
            "events",
            "alerts",
            "hits",
            "false_alerts",
            "missed",
            "accuracy",
            "precision",
            "recall",
            "false_rate",
            "brier",
        ],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    # Don't rewrite the larger daily file on heartbeats without new outcomes.
    previous = out / "status.json"
    if (
        not (out / "daily.csv").is_file()
        or not previous.is_file()
        or (json.loads(previous.read_text(encoding="utf8"))["settled"] != settled)
    ):
        write(out / "daily.csv", daily(db))
    write(out / "metrics.csv", buf.getvalue())
    write(out / "status.json", json.dumps(info, indent=2))
    write(out / "scores.json", json.dumps(data, indent=2, allow_nan=False))
    html = TEMPLATE.read_text(encoding="utf8")
    write(
        out / "index.html",
        html.replace("__TRIAL_DATA__", json.dumps(data, allow_nan=False).replace("<", "\\u003c")),
    )
