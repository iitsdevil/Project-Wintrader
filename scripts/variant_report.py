"""Matched seven-detector reports, with each coin counted once per quarter."""

import json
import os
from collections import defaultdict
from html import escape
from pathlib import Path
from string import Template

from focus15_daily import DAY, csv_text
from focus15_report import stamp, write
from sync_report import cells, changed, pct, ratio
from variant_trial import LIMIT, MODELS, REFS, STEP, TIMES

from wintrader.surge import PAIRS

PAGE = Path(__file__).with_suffix(".html")
LABEL = dict(
    zip(
        REFS + MODELS,
        (
            "Focus",
            "Range",
            "Pressure",
            "Synchronized",
            "Adaptive threshold",
            "Unanimous alert",
            "Early checks",
        ),
        strict=True,
    )
)


def rows(db):
    # Fast has an entry for every stage, even when it already warned.
    cursor = db.execute("""WITH stages AS (
        SELECT origin,pair,
        sum(CASE delay WHEN 0 THEN 1 WHEN 15 THEN 2 WHEN 30 THEN 4 WHEN 60 THEN 8
             WHEN 120 THEN 16 ELSE 32 END) AS mask
        FROM calls WHERE model='adaptive_fast' GROUP BY origin,pair)
        SELECT i.origin,i.pair,i.issued,i.price,o.price AS close,o.event,
        CASE WHEN i.refs&1 THEN 0 END AS focus,CASE WHEN i.refs&2 THEN 0 END AS range,
        CASE WHEN i.refs&4 THEN 0 END AS pressure,
        CASE WHEN i.refs&8 THEN 0 WHEN r.alert THEN 60 END AS sync,
        CASE WHEN r.alert THEN r.issued END AS sync_time,
        a.delay AS adaptive,a.issued AS adaptive_time,
        u.delay AS adaptive_shared,u.issued AS adaptive_shared_time,
        f.delay AS adaptive_fast,f.issued AS adaptive_fast_time,stages.mask
        FROM calls i JOIN stages USING(origin,pair)
        LEFT JOIN shadow.outcomes o USING(origin,pair)
        LEFT JOIN synced.recheck r USING(origin,pair)
        LEFT JOIN calls a ON a.origin=i.origin AND a.pair=i.pair AND a.model='adaptive' AND a.alert=1
        LEFT JOIN calls u ON u.origin=i.origin AND u.pair=i.pair
          AND u.model='adaptive_shared' AND u.alert=1
        LEFT JOIN calls f ON f.origin=i.origin AND f.pair=i.pair
          AND f.model='adaptive_fast' AND f.alert=1
        WHERE i.model='adaptive' AND i.delay=0 ORDER BY i.origin,i.pair""")
    keys = [x[0] for x in cursor.description]
    return [dict(zip(keys, x, strict=True)) for x in cursor]


def warning_rows(records):
    log = []
    for r in records:
        for name in ("sync", *MODELS):
            if not r[name]:
                continue
            issued = r[name + "_time"]
            log.append(
                dict(
                    origin=stamp(r["origin"]),
                    pair=r["pair"],
                    model=name,
                    seconds=r[name],
                    issued=stamp(issued),
                    lead=round(r["origin"] + STEP - issued, 2),
                    outcome="Pending"
                    if r["event"] is None
                    else "Caught"
                    if r["event"]
                    else "False alarm",
                )
            )
    return log


def summary(records, date, start, end, now):
    settled = [r for r in records if r["event"] is not None]
    metrics = []
    for pair in ("all", *PAIRS):
        subset = settled if pair == "all" else [r for r in settled if r["pair"] == pair]
        n = len(subset)
        events = sum(r["event"] for r in subset)
        for name in LABEL:
            alerts = [r for r in subset if r[name] is not None]
            hits = sum(r["event"] for r in alerts)
            false = len(alerts) - hits
            counts = {}
            for sec in TIMES:
                group = [r for r in alerts if r[name] == sec]
                caught = sum(r["event"] for r in group)
                counts[f"caught_{sec}"] = caught
                counts[f"false_{sec}"] = len(group) - caught
            metrics.append(
                dict(
                    utc_date=date,
                    pair=pair,
                    model=name,
                    settled=n,
                    events=events,
                    caught=hits,
                    missed=events - hits,
                    false_alarms=false,
                    alerts=len(alerts),
                    accuracy=ratio(n - events + hits - false, n),
                    recall=ratio(hits, events),
                    precision=ratio(hits, len(alerts)),
                    **counts,
                )
            )
    due = max(0, min((end - start) // STEP, int((now - start - LIMIT) // STEP) + 1))
    missing = due * 3 - sum(r["origin"] < start + due * STEP for r in records)
    missed = sum(
        now > r["origin"] + sec + LIMIT and not (r["mask"] & (1 << i))
        for r in records
        for i, sec in enumerate(TIMES)
        if sec
    )
    pending = len(records) - len(settled)
    return dict(
        date=date,
        start=stamp(start),
        end=stamp(end),
        issued=len(records),
        settled=len(settled),
        pending=pending,
        missing=missing,
        missed_checks=missed,
        checks=sum(r["mask"].bit_count() - 1 for r in records),
        warnings=sum(bool(r[name]) for r in records for name in MODELS),
        events=metrics[0]["events"],
        state="Monitoring" if now < end else "Awaiting outcomes" if pending else "Complete",
        metrics=metrics,
    )


def table(name, heads, body):
    header = "".join(f"<th>{h}</th>" for h in heads)
    body = "".join(body) or f'<tr><td colspan="{len(heads)}">No records yet.</td></tr>'
    return (
        f'<div class="scroll"><table id="{name}"><thead><tr>{header}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def panels(info):
    main = []
    timing = []
    for r in info["metrics"]:
        coin = r["pair"][:3].upper()
        name = LABEL[r["model"]]
        main.append(
            cells(
                [
                    coin,
                    name,
                    r["settled"],
                    pct(r["accuracy"]),
                    r["events"],
                    r["caught"],
                    r["missed"],
                    r["false_alarms"],
                    pct(r["recall"]),
                    pct(r["precision"]),
                ]
            )
        )
        if r["model"] in ("sync", *MODELS):
            timing.append(
                cells([coin, name, *[f"{r[f'caught_{s}']} / {r[f'false_{s}']}" for s in TIMES]])
            )
    return (
        f"<section><h2>Seven detectors · matched forecasts</h2><p>From {escape(info['start'])}. "
        f"{int(info['pending'])} pending · {int(info['missing'])} missing initial forecasts · "
        f"{int(info['missed_checks'])} missed rechecks.</p>"
        "<p>Watches and later warnings count once, at the first alert. "
        "Accuracy includes quiet intervals. A dash means the rate is unavailable.</p>"
        + table(
            "seven",
            [
                "Coin",
                "Detector",
                "Settled",
                "Accuracy",
                "Moves",
                "Caught",
                "Missed",
                "False alarms",
                "Recall",
                "Precision",
            ],
            main,
        )
        + "</section>"
        "<section><h2>When the first warning arrived</h2>"
        "<p>Each cell shows caught moves / false alarms. The 15s and 30s columns apply only "
        "to Early checks. Only the three new variants use minutes two and three.</p>"
        + table(
            "timing", ["Coin", "Detector", "Initial", "+15s", "+30s", "+1m", "+2m", "+3m"], timing
        )
        + "</section>"
    )


def render(template, info, records, base, csv, dates):
    recent = []
    for r in records[-3:]:
        checks = " · ".join(str(t) for i, t in enumerate(TIMES) if r["mask"] & (1 << i))
        recent.append(
            cells(
                [
                    stamp(r["origin"])[11:16],
                    r["pair"][:3],
                    checks,
                    *["Quiet" if r[m] is None else f"+{r[m]}s" for m in MODELS],
                ]
            )
        )
    warn = [
        cells(
            [
                r["origin"],
                r["pair"][:3],
                LABEL[r["model"]],
                r["seconds"],
                r["issued"],
                r["lead"],
                r["outcome"],
            ]
        )
        for r in reversed(warning_rows(records))
    ][:30]
    return template.substitute(
        **info,
        base=base,
        csv=csv,
        refresh="" if info["state"] == "Complete" else '<meta http-equiv="refresh" content="30">',
        dates="".join(f'<a href="{base}daily/{day}.html">{day}</a>' for day in dates),
        panels=panels(info),
        recent=table(
            "recent", ["UTC", "Coin", "Checks (s)", "Adaptive", "Unanimous", "Early"], recent
        ),
        warnings_table=table(
            "late", ["Start", "Coin", "Detector", "Stage (s)", "Issued", "Lead (s)", "Outcome"], warn
        ),
    )


def publish(db, out, now, detail):
    start, end, key = db.execute("SELECT start,finish,version FROM protocol").fetchone()
    folder = out / "daily"
    folder.mkdir(exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("Redirected report folder")
    records = rows(db)
    overall = summary(records, "All dates", start, end, now)
    template = Template(PAGE.read_text(encoding="utf8"))
    groups = defaultdict(list)
    for r in records:
        groups[r["origin"] // DAY].append(r)
    days = {
        k: stamp(k * DAY)[:10]
        for k in range(start // DAY, min(max(start, int(now)), end - 1) // DAY + 1)
    }
    dates = list(reversed(list(days.values())))
    for k, date in days.items():
        group = groups[k]
        info = summary(group, date, max(k * DAY, start), min((k + 1) * DAY, end), now)
        html = render(
            template, info, group, "../", date + ".csv", dates if date == dates[0] else [date]
        )
        changed(folder / f"{date}.csv", csv_text(info["metrics"]))
        changed(folder / f"{date}.json", json.dumps(info, allow_nan=False))
        changed(folder / f"{date}.html", html)
        if date == dates[0]:
            changed(folder / "index.html", html)
    changed(out / "index.html", render(template, overall, records, "", "metrics.csv", dates))
    changed(out / "metrics.csv", csv_text(overall["metrics"]))
    changed(out / "decisions.csv", csv_text(records) if records else "origin,pair\n")
    log = warning_rows(records)
    changed(
        out / "warnings.csv",
        csv_text(log) if log else "origin,pair,model,seconds,issued,lead,outcome\n",
    )
    status = dict(overall)
    del status["metrics"]
    status.update(
        updated=stamp(now),
        heartbeat=now,
        version=key,
        pid=os.getpid(),
        detail=detail,
        status="Stopped" if detail == "Stopped" else overall["state"],
    )
    write(out / "status.json", json.dumps(status, indent=2))
    return overall["state"] == "Complete"
