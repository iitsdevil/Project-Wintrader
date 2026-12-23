"""Read-only metrics for equal-origin comparisons, including fallback coverage."""

import json
import os
import time
from html import escape

import pandas as pd
import shadow_daily
from focus15_report import daily, stamp, write

from wintrader.surge import PAIRS


def results(db):
    return pd.read_sql_query(
        """
    WITH x AS (
        SELECT a.pair,a.model,a.alert,o.event,s.usable,b.alert AS base
        FROM issued a JOIN outcomes o USING(origin,pair) JOIN signals s USING(origin,pair)
        JOIN issued b ON b.pair=a.pair AND b.origin=a.origin AND
         b.model=CASE WHEN a.model LIKE '%watch' THEN 'focus_watch' ELSE 'focus' END
    ), expanded AS (
        SELECT 'All' AS sample,* FROM x UNION ALL SELECT 'Feed',* FROM x WHERE usable
    ), pooled AS (
        SELECT * FROM expanded UNION ALL
        SELECT sample,'All',model,alert,event,usable,base FROM expanded
    )
    SELECT sample,pair,model,count(*) AS settled,sum(event) AS events,
        sum(alert*event) AS hits,sum((1-alert)*event) AS missed,
        sum(alert*(1-event)) AS false_alerts,
        sum(event*alert*(1-base)) AS recovered,sum(event*(1-alert)*base) AS lost,
        avg(alert=event) AS accuracy,1.0*sum(alert*event)/nullif(sum(alert),0) AS precision,
        1.0*sum(alert*event)/nullif(sum(event),0) AS recall,
        1.0*sum(alert*(1-event))/nullif(sum(1-event),0) AS false_rate
    FROM pooled GROUP BY sample,pair,model ORDER BY sample,pair,model LIKE '%watch',model
    """,
        db,
    )


def table(data):
    def pct(x):
        return f"{x:.2%}"

    fmt = {k: pct for k in ("accuracy", "precision", "recall", "false_rate") if k in data}
    return data.to_html(
        index=False, border=0, formatters=fmt, na_rep="—", float_format=lambda v: f"{v:.4f}"
    )


def publish(db, out, stream, status, detail):
    now = time.time()
    start, end, key = db.execute("SELECT start,finish,version FROM trial").fetchone()
    latest, n, good = db.execute("SELECT max(origin),count(*),sum(usable) FROM signals").fetchone()
    settled = db.execute("SELECT count(*) FROM outcomes").fetchone()[0]
    slots = max(0, min((end - start) // 900, int((now - start - 10) // 900) + 1))
    next_slot = max(start, (int(now) // 900 + 1) * 900)
    live = stream.snapshot(int(now))
    data = dict(
        status=status,
        detail=detail,
        pid=os.getpid(),
        version=key,
        start=stamp(start),
        end=stamp(end),
        updated=stamp(now),
        heartbeat=now,
        issued=n,
        settled=settled,
        pending=n - settled,
        missed=max(0, len(PAIRS) * slots - n),
        usable=good or 0,
        origin=stamp(latest) if latest else None,
        next=stamp(next_slot) if next_slot < end else None,
        connected=stream.active and now - stream.last < 8,
        live=live,
    )
    write(out / "status.json", json.dumps(data, indent=2, allow_nan=False))
    scores = results(db)
    write(out / "metrics.csv", scores.to_csv(index=False))
    write(out / "daily.csv", daily(db))
    shadow_daily.update(db, out, now, write)
    last = pd.read_sql_query(
        """SELECT pair,model,round(probability,5) AS score,
        threshold,alert,round(issued-origin,3) AS delay_s,usable FROM issued
        JOIN signals USING(origin,pair) WHERE origin=? ORDER BY pair,model LIKE '%watch',model""",
        db,
        params=(latest,),
    )
    ready = pd.DataFrame.from_dict(live, orient="index").rename_axis("pair").reset_index()
    cols = [
        k
        for k in ("pair", "samples", "trades", "book", "near", "flow", "spread_bps", "usable")
        if k in ready
    ]
    panels = ""
    if settled:
        for p in ["All", *PAIRS]:
            panels += f"<h3>{p}</h3>" + table(scores.loc[scores.pair == p].drop(columns="pair"))
    else:
        panels = "<p>Waiting for the first matched close. Pending forecasts are excluded.</p>"
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta http-equiv="refresh" content="30"><meta name="viewport" content="width=device-width">
    <title>Wintrader · 15m shadow study</title>
    <style>body{{margin:4vw;background:#081526;color:#eaf2ff;font:16px system-ui}}
    h1{{font-size:clamp(24px,4vw,40px)}}h2{{margin-top:36px}}p{{color:#b7cbe0;line-height:1.6}}
    section{{overflow:auto}}table{{width:100%;background:#102239;font:14px monospace;
    border-collapse:collapse}}th,td{{text-align:right;padding:10px;border-bottom:1px solid #25405d}}
    th,a,b{{color:#69e3c3}}tr:hover{{background:#1a3757}}</style>
    <b>WINTRADER &nbsp; / &nbsp; DESKTOP RESEARCH</b><h1>15-minute breakout study</h1>
    <a href="daily/index.html">Daily comparisons by coin →</a>
    <p>{escape(status)} {escape(detail)} · {stamp(now)} · Next origin {data["next"] or "—"}<br>
    {stamp(start)} to {stamp(end)} · No notifications or trades</p>
    <b>{settled} settled &nbsp; {n - settled} pending &nbsp; {data["missed"]} missed forecasts
    &nbsp; {good or 0}/{n} with usable depth and trades</b>
    <h2>Matched performance</h2><p>Focus is the existing detector. Range uses the capped model.
    Pressure adds order flow. Watch rows include standard alerts.
    All includes fallbacks. Feed selects usable inputs. Recovered and lost hits compare with Focus.
    A move requires an absolute change of at least 0.5% at the next close.</p>
    <section>{panels}</section><h2>Latest forecasts · {data["origin"] or "waiting"}</h2>
    <p>Alert 1 means triggered. Both challengers must also pass the false-alarm limit.
    The pressure score is experimental.</p>
    <section>{table(last) if n else ""}</section>
    <h2>Live inputs · {"connected" if data["connected"] else "waiting"}</h2>
    <p>Rolling preview. Positive values indicate bid depth or aggressive buying.
    Book uses 20 levels and near uses five. Each decision saves its own input window.</p>
    <section>{table(ready[cols])}</section>
    <p><a href="metrics.csv">Metrics</a> · <a href="daily.csv">Daily CSV</a></p></html>"""
    write(out / "index.html", page)
