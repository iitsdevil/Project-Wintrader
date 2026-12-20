"""Matched four-detector daily and cumulative reports. No writes to either ledger."""

import json
import os
from collections import defaultdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from string import Template

from focus15_daily import DAY, csv_text
from focus15_report import stamp, write
from sync_trial import DEADLINE, STEP

from wintrader.surge import PAIRS

PAGE = Path(__file__).with_suffix(".html")
MODELS = ("focus", "range", "pressure", "sync")
LABELS = dict(focus="Focus", range="Range", pressure="Pressure", sync="Synchronized")


def decisions(db):
    cursor = db.execute("""
        SELECT a.origin,a.pair,a.issued,a.price,a.score,a.level,a.balance,
            a.standard AS sync,a.proposed AS early_proposed,a.alert AS sync_watch,
            b.issued AS checked,b.change,b.threshold,b.excursion,b.joint,b.eligible,
            b.proposed AS late_proposed,b.alert AS late,
            max(a.alert,coalesce(b.alert,0)) AS combined,
            o.event,o.price AS close,s.usable,
            max(CASE i.model WHEN 'focus' THEN i.alert END) AS focus,
            max(CASE i.model WHEN 'focus_watch' THEN i.alert END) AS focus_watch,
            max(CASE i.model WHEN 'range' THEN i.alert END) AS range,
            max(CASE i.model WHEN 'range_watch' THEN i.alert END) AS range_watch,
            max(CASE i.model WHEN 'pressure' THEN i.alert END) AS pressure,
            max(CASE i.model WHEN 'pressure_watch' THEN i.alert END) AS pressure_watch
        FROM initial a LEFT JOIN recheck b USING(origin,pair)
        JOIN shadow.issued i USING(origin,pair)
        JOIN shadow.signals s USING(origin,pair)
        LEFT JOIN shadow.outcomes o USING(origin,pair)
        GROUP BY a.origin,a.pair ORDER BY a.origin,a.pair""")
    fields = [c[0] for c in cursor.description]
    return [dict(zip(fields, row, strict=True)) for row in cursor]


def ratio(n, d):
    return n / d if d else None


def metrics(rows, date):
    result = []
    for pair in (*PAIRS, "all"):
        sample = rows if pair == "all" else [r for r in rows if r["pair"] == pair]
        settled = [r for r in sample if r["event"] is not None]
        checked = [r for r in settled if r["checked"] is not None]
        eligible = [r for r in checked if r["eligible"]]

        def add(model, policy, flag, subset, pending, pair=pair, checked=checked, eligible=eligible):
            n = len(subset)
            events = sum(r["event"] for r in subset)
            hits = sum(r[flag] * r["event"] for r in subset)
            alarms = sum(r[flag] for r in subset)
            false = alarms - hits
            lead = [r["origin"] + STEP - r["checked"] for r in subset if r["late"]]
            result.append(
                dict(
                    utc_date=date,
                    pair=pair,
                    model=model,
                    policy=policy,
                    settled=n,
                    pending=pending,
                    events=events,
                    alerts=alarms,
                    hits=hits,
                    missed=events - hits,
                    false_alarms=false,
                    accuracy=ratio(n - events + hits - false, n),
                    recall=ratio(hits, events),
                    precision=ratio(hits, alarms),
                    false_rate=ratio(false, n - events),
                    checks=len(checked),
                    eligible=len(eligible),
                    blocked=sum(r["late_proposed"] - r["late"] for r in eligible),
                    mean_warning_seconds=ratio(sum(lead), len(lead)) if flag == "late" else None,
                    flow_available=sum(r["usable"] for r in subset),
                )
            )

        pending = len(sample) - len(settled)
        for name in MODELS:
            add(name, "15m_standard", name, settled, pending)
            add(name, "15m_watch", name + "_watch", settled, pending)
        add(
            "sync",
            "14m_additional",
            "late",
            eligible,
            sum(1 for r in sample if r["eligible"] and r["event"] is None),
        )
        add("sync", "combined", "combined", settled, pending)
    return result


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def cells(row):
    return "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>"


def tables(metrics):
    def row(r):
        label = "Sync + recheck" if r["policy"] == "combined" else LABELS[r["model"]]
        return cells(
            [
                r["pair"].removesuffix("USDT").title() if r["pair"] == "all" else r["pair"][:3],
                label,
                r["settled"],
                pct(r["accuracy"]),
                r["events"],
                r["hits"],
                r["missed"],
                r["false_alarms"],
                pct(r["recall"]),
                pct(r["precision"]),
            ]
        )

    def table(*policies):
        return "".join(row(r) for r in metrics if r["policy"] in policies)

    extra = []
    for r in metrics:
        if r["policy"] != "14m_additional":
            continue
        lead = r["mean_warning_seconds"]
        extra.append(
            cells(
                [
                    r["pair"][:3].upper(),
                    r["checks"],
                    r["eligible"],
                    r["alerts"],
                    r["hits"],
                    r["false_alarms"],
                    r["missed"],
                    r["blocked"],
                    pct(r["accuracy"]),
                    "—" if lead is None else f"{lead:.1f}s",
                ]
            )
        )
    return dict(
        standard=table("15m_standard"), wide=table("15m_watch", "combined"), extra="".join(extra)
    )


def panels(info):
    template = Template(PAGE.with_name("sync_sections.html").read_text(encoding="utf8"))
    return template.substitute(start=escape(info["start"]), **tables(info["metrics"]))


def page_data(rows, date, start, finish, now):
    counted = metrics(rows, date)
    n = sum(r["event"] is not None for r in rows)
    due = max(0, min((finish - start) // STEP, int((now - start - DEADLINE) // STEP) + 1))
    missed = max(0, due * len(PAIRS) - sum(r["origin"] < start + due * STEP for r in rows))
    missed_checks = sum(r["checked"] is None and now > r["origin"] + 60 + DEADLINE for r in rows)
    state = "In progress" if now < finish else ("Awaiting outcomes" if n < len(rows) else "Closed")
    return dict(
        date=date,
        state=state,
        start=stamp(start),
        settled=n,
        pending=len(rows) - n,
        missing=missed,
        missed_checks=missed_checks,
        events=sum(r["event"] or 0 for r in rows),
        checked=sum(r["checked"] is not None for r in rows),
        warnings=sum(r["late"] or 0 for r in rows),
        metrics=counted,
    )


def warning_log(rows):
    return [
        dict(
            origin_utc=stamp(r["origin"]),
            pair=r["pair"],
            issued_utc=stamp(r["checked"]),
            target_utc=stamp(r["origin"] + STEP),
            lead_seconds=round(r["origin"] + STEP - r["checked"], 3),
            outcome="Pending" if r["event"] is None else "Caught" if r["event"] else "False alarm",
        )
        for r in reversed(rows)
        if r["late"]
    ]


def render(template, info, rows, links, base, csv, now):
    latest = []
    for r in rows[-3:]:
        check = (
            ("Missing" if now > r["origin"] + 60 + DEADLINE else "Pending")
            if r["checked"] is None
            else (
                "14m warning"
                if r["late"]
                else "Blocked"
                if r["late_proposed"]
                else "Already alerted"
                if r["sync_watch"]
                else "Already touched"
                if not r["eligible"]
                else "No warning"
            )
        )
        latest.append(
            cells(
                [
                    stamp(r["origin"])[11:16],
                    r["pair"][:3],
                    pct(r["score"]),
                    pct(r["level"]),
                    r["balance"],
                    "Alert" if r["sync_watch"] else "Quiet",
                    check,
                    "—" if r["checked"] is None else f"{r['checked'] - r['origin'] - 60:.2f}s",
                ]
            )
        )
    return template.substitute(
        **info,
        panels=panels(info),
        links=links,
        base=base,
        csv=csv,
        latest="".join(latest) or '<tr><td colspan="8">Waiting for the next common origin.</td></tr>',
        warning_rows="".join(cells(w.values()) for w in warning_log(rows))
        or '<tr><td colspan="6">No additional warnings issued.</td></tr>',
        refresh='<meta http-equiv="refresh" content="30">' if info["state"] != "Closed" else "",
    )


def changed(path, text):
    if not path.is_file() or path.read_text(encoding="utf8") != text:
        write(path, text)


def publish(db, out, now, detail):
    start, finish, version = db.execute("SELECT start,finish,version FROM registration").fetchone()
    folder = out / "daily"
    folder.mkdir(exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("Redirected report storage")
    rows = decisions(db)
    info = page_data(rows, "All dates", start, finish, now)
    done = info["state"] == "Closed"
    status = dict(info)
    del status["metrics"]
    status.update(
        pid=os.getpid(),
        version=version,
        heartbeat=now,
        updated=stamp(now),
        issued=len(rows),
        end=stamp(finish),
        detail=detail,
        status="Complete" if done else "Stopped" if detail == "Stopped" else "Monitoring",
    )
    write(out / "status.json", json.dumps(status, indent=2))
    template = Template(PAGE.read_text(encoding="utf8"))
    by_date = defaultdict(list)
    for r in rows:
        by_date[r["origin"] // DAY].append(r)
    dates = {
        d: datetime.fromtimestamp(d * DAY, UTC).date().isoformat()
        for d in range(start // DAY, min(max(start, int(now)), finish - 1) // DAY + 1)
    }
    links = "".join(f'<a href="{d}.html">{d}</a>' for d in reversed(list(dates.values())))
    for key, date in dates.items():
        subset = by_date[key]
        summary = page_data(subset, date, max(start, key * DAY), min(finish, (key + 1) * DAY), now)
        body = render(
            template, summary, subset, links if key == max(dates) else "", "../", date + ".csv", now
        )
        changed(folder / f"{date}.html", body)
        changed(folder / f"{date}.csv", csv_text(summary["metrics"]))
        changed(folder / f"{date}.json", json.dumps(summary, allow_nan=False))
        if key == max(dates):
            changed(folder / "index.html", body)
    changed(
        out / "index.html",
        render(template, info, rows, links.replace('href="', 'href="daily/'), "", "metrics.csv", now),
    )
    changed(out / "metrics.csv", csv_text(info["metrics"]))
    changed(out / "decisions.csv", csv_text(rows) if rows else "origin,pair\n")
    warnings = warning_log(rows)
    changed(
        out / "warnings.csv",
        csv_text(warnings)
        if warnings
        else "origin_utc,pair,issued_utc,target_utc,lead_seconds,outcome\n",
    )
    return done
