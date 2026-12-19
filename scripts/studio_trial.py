"""One prespecified evaluation after the full prospective observation window."""

import json
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from wintrader import pulse, range_trial, studio

START = int(datetime(2027, 1, 4, tzinfo=UTC).timestamp())
WEEK = 7 * 86400
END = START + 12 * WEEK
PAIRS = ("BTCUSDT", "SOLUSDT", "JUPUSDT")


def judge(con, h, now):
    if now < END:
        return {"status": "collecting", "end": "2027-03-29 UTC"}
    totals = np.zeros((12, 2))
    checks = {}
    for pair in PAIRS:
        old, new = [], []
        for row in con.execute(
            """
            SELECT c.origin,c.price,c.outcome,r.low lo,r.high hi,x.body
            FROM calls c JOIN ranges r USING(pair,horizon,origin)
            JOIN experiments x USING(pair,horizon,origin)
            WHERE c.version=? AND r.version=? AND x.version=? AND pair=? AND horizon=?
            AND origin>=? AND c.target<=? AND c.target=origin+? AND c.outcome IS NOT NULL
            AND c.issued-origin BETWEEN 0 AND 10 AND r.issued-origin BETWEEN 0 AND 10
            AND x.issued-origin BETWEEN 0 AND 10""",
            (pulse.VERSION, range_trial.VERSION, studio.VERSION, pair, h, START, END, pulse.STEPS[h]),
        ):
            r = dict(row)
            body = json.loads(r.pop("body"))
            if body["samples"] < 60:
                continue
            challenger = dict(r, lo=body["v2"][0], hi=body["v2"][1])
            old.append(r)
            new.append(challenger)
            totals[(r["origin"] - START) // WEEK] += [
                studio.interval([v])["loss"] for v in (r, challenger)
            ]
        a, b = studio.interval(old), studio.interval(new)
        ok = (
            len(new) >= 0.75 * (END - START) / pulse.STEPS[h]
            and 0.75 <= b["inside"] <= 0.85
            and all(b[k] <= a[k] + 0.02 for k in ("below", "above"))
        )
        checks[pair] = dict(published=a, challenger=b, passed=ok)
    if not all(x["passed"] for x in checks.values()) or min(totals[:, 0]) <= 0:
        return dict(status="retain", checks=checks)
    draws = np.random.default_rng(7).integers(12, size=(10000, 12))
    boot = totals[draws].sum(axis=1)
    gain = 1 - totals[:, 1].sum() / totals[:, 0].sum()
    lower = np.quantile(1 - boot[:, 1] / boot[:, 0], 0.01)
    return dict(
        status="review" if gain >= 0.02 and lower > 0 else "retain",
        gain=gain,
        lower=lower,
        checks=checks,
    )


if __name__ == "__main__":
    db = Path("data/pulse.sqlite").resolve()
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        print(json.dumps({h: judge(con, h, time.time()) for h in range_trial.FRAMES}, indent=2))
