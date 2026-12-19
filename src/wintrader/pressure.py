"""Matched, timestamp-safe comparison of displayed depth and executed flow."""

import sqlite3
from typing import Any

from wintrader import pulse


def observations(con: sqlite3.Connection, pair: str, now: int) -> list[dict[str, Any]]:
    start = now - 28 * 86400
    books = {}
    for seen, imb in con.execute(
        "SELECT seen,imbalance FROM depth WHERE pair=? AND seen BETWEEN ? AND ? ORDER BY seen",
        (pair, start - 30, now),
    ):
        t = int(seen) // 60 * 60 + 60
        if t - seen <= 30:
            books[t] = (seen, imb)
    rows = []
    raw = con.execute("SELECT 1 FROM sqlite_master WHERE name='minute_flow'").fetchone()
    extra = "UNION ALL SELECT pair,origin,issued,imbalance FROM minute_flow" if raw else ""
    for t, issued, flow, reference, price, outcome in con.execute(
        f"""
        WITH samples AS (
          SELECT pair,origin,issued,imbalance FROM shadow WHERE horizon='1m'
          {extra}
        )
        SELECT s.origin,min(s.issued),s.imbalance,c.p,c.price,c.outcome
        FROM samples s JOIN calls c ON c.pair=s.pair AND c.horizon='1m' AND c.origin=s.origin
        WHERE s.pair=? AND c.version=? AND s.origin BETWEEN ? AND ?
        AND s.issued-s.origin BETWEEN 0 AND 10 AND c.issued-c.origin BETWEEN 0 AND 10
        AND c.target=s.origin+60 AND c.outcome IS NOT NULL AND c.resolved<=?
        GROUP BY s.origin ORDER BY s.origin""",
        (pair, pulse.VERSION, start, now - 60, now),
    ):
        if t not in books:
            continue
        seen, book = books[t]
        rows.append(
            dict(
                pair=pair,
                origin=t,
                seen=seen,
                issued=issued,
                book=book,
                flow=flow,
                reference=reference,
                price=price,
                outcome=outcome,
            )
        )
    return rows


def report(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for label, subset in [
        ("All matched", rows),
        ("Same side", [r for r in rows if r["flow"] * r["book"] > 0]),
        ("Opposite sides", [r for r in rows if r["flow"] * r["book"] < 0]),
    ]:
        scored = [
            r for r in subset if r["outcome"] != r["price"] and r["book"] != 0 and r["flow"] != 0
        ]
        result = dict(
            label=label,
            total=len(rows),
            calls=len(subset),
            n=len(scored),
            flat=sum(r["outcome"] == r["price"] for r in subset),
        )
        for key in ["book", "flow", "reference"]:
            result[key] = sum(
                (r[key] > (0.5 if key == "reference" else 0)) == (r["outcome"] > r["price"])
                for r in scored
            )
        result["up"] = sum(r["outcome"] > r["price"] for r in scored)
        results.append(result)
    return results


def largest(levels: list[list[str]]) -> tuple[float, float]:
    price, size = max(((float(p), float(q)) for p, q in levels), key=lambda item: item[1])
    return price, size / sum(float(q) for _, q in levels)


def levels(con: sqlite3.Connection, pair: str, now: float) -> dict[str, Any] | None:
    rows = con.execute(
        "SELECT seen,bid,bs,ask,asize FROM walls WHERE pair=? AND seen BETWEEN ? AND ? "
        "ORDER BY seen DESC LIMIT 3",
        (pair, now - 110, now),
    ).fetchall()
    if not rows or now - rows[0][0] > 45:
        return None
    seen, bid, bs, ask, asize = rows[0]
    return dict(
        seen=seen,
        bid=bid,
        bs=bs,
        ask=ask,
        asize=asize,
        n=len(rows),
        bcount=sum(r[1] == bid for r in rows),
        acount=sum(r[3] == ask for r in rows),
    )
