"""Export matched observations, without touching the database."""

import csv
import sqlite3
import time

from wintrader import pressure, surge

with sqlite3.connect("file:data/pulse.sqlite?mode=ro", uri=True) as con:
    now = int(time.time())
    samples = []
    for pair in surge.PAIRS:
        rows = pressure.observations(con, pair, now)
        print(pair, pressure.report(rows))
        samples.extend(rows)
    if samples:
        with open("reports/pressure.csv", "w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(samples[0]))
            writer.writeheader()
            writer.writerows(samples)
