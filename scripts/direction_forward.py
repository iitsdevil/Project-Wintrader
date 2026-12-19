"""Sealed, read-only assessment of WinTrader's existing transition-1 direction.

This is not the adaptive interval study and does not test the replay-only ridge.
There is no collector, trading, fit, deployment, or live database write.

Register one manifest BEFORE the future window:
    python scripts/direction_forward.py register --manifest reports/direction-forward-1.json
After the seal, score the existing local site's immutable calls (read-only):
    python scripts/direction_forward.py score --manifest reports/direction-forward-1.json

Requires the existing transition-1 collector to keep running under the frozen
source version. Registration cannot certify collection or record provenance.
If it is offline, the gap counts against coverage; do not backfill predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELL = tuple(
    (pair, h, step)
    for pair in ("BTCUSDT", "SOLUSDT", "JUPUSDT")
    for h, step in (("5m", 300), ("15m", 900), ("1h", 3600))
)
DAY = 86_400
WARMUP = 14 * DAY
DAYS = 112
SEAL_DELAY = 2 * DAY
LOCK_END = int(datetime(2026, 11, 15, tzinfo=UTC).timestamp())
HISTORY = 144
MIN_HISTORY = 120
VERSION = "transition-1"
PROTOCOL = "direction-forward-1"
TIMELY = 10
MIN_USABLE = 0.80
MIN_COVERAGE = 0.05
MIN_CALLS = 200
MIN_CALL_DAYS = 24
ACCURACY = 0.80
PROB_GAIN = 0.01
METRICS = (
    "usable", "calls", "right", "base_right", "up_calls", "down_calls", "up_misses",
    "down_misses", "flat_calls", "brier", "brier_base", "logloss", "logloss_base",
)


@dataclass(frozen=True)
class Record:
    origin: int
    issued: int
    resolved: int
    price: float
    p: float
    outcome: float


def fingerprint() -> str:
    sha = hashlib.sha256()
    for relative in (
        "scripts/direction_forward.py", "src/wintrader/pulse.py", "src/wintrader/collector.py",
        "src/wintrader/web/__init__.py", "src/wintrader/web/summary.py", "configs/default.yaml",
    ):
        sha.update(hashlib.sha256((ROOT / relative).read_bytes()).digest())
    sha.update(np.__version__.encode())
    return sha.hexdigest()


def manifest(registered: int, proof: str) -> dict:
    warm_start = max(
        (registered // DAY + 1) * DAY,
        math.ceil((LOCK_END + 722 * max(cell[2] for cell in CELL)) / DAY) * DAY,
    )
    start = warm_start + WARMUP
    end = start + DAYS * DAY
    return dict(
        protocol=PROTOCOL, registered=registered, warm_start=warm_start,
        start=start, end=end, seal=end + SEAL_DELAY, fingerprint=proof,
    )


def validate_manifest(run: dict, now: float, proof: str) -> None:
    registered = run.get("registered")
    if type(registered) is not int or registered > now or run != manifest(registered, proof):
        raise ValueError("Not the frozen protocol or the source version changed")
    if now < run["seal"]:
        stamp = datetime.fromtimestamp(run["seal"], UTC).isoformat()
        raise ValueError(f"Study is sealed until {stamp}; no database was opened")


def read_cell(
    con: sqlite3.Connection, cell: tuple[str, str, int], run: dict
) -> dict[int, Record]:
    pair, h, step = cell
    rows = con.execute(
        """
        SELECT origin, issued, resolved, price, p, outcome FROM calls
        WHERE version=? AND pair=? AND horizon=? AND origin>=? AND origin<?
          AND target=origin+? AND issued-origin BETWEEN 0 AND ?
          AND resolved>=target AND resolved<=target+? AND resolved<=?
          AND origin%?=0 AND outcome IS NOT NULL
        ORDER BY origin
        """,
        (
            VERSION, pair, h, run["warm_start"], run["end"], step, TIMELY,
            2 * step, run["seal"], step,
        ),
    )
    records = {}
    for row in rows:
        r = Record(*row)
        if not (
            all(map(math.isfinite, (r.price, r.p, r.outcome)))
            and r.price > 0 and r.outcome > 0 and 0 < r.p < 1
        ):
            raise ValueError("Invalid recorded probability or price")
        if r.origin in records:
            raise ValueError("Duplicate forecast origin")
        records[r.origin] = r
    return records


def base_probability(rec: Record, records: dict[int, Record], step: int) -> float | None:
    """Smoothed rate over the previous 144 opportunities, only already resolved labels."""
    past = [
        o for t in range(rec.origin - HISTORY * step, rec.origin, step)
        if (o := records.get(t)) is not None and o.resolved < rec.issued
    ]
    if len(past) < MIN_HISTORY:
        return None
    return (sum(o.outcome > o.price for o in past) + 0.5) / (len(past) + 1)


def direction(p: float) -> int:
    return 1 if p >= ACCURACY else -1 if p <= 0.20 else 0


def observations(records: dict[int, Record], step: int, start: int, end: int) -> np.ndarray:
    days = np.zeros((DAYS, len(METRICS)), dtype=float)
    for r in records.values():
        if not start <= r.origin < end:
            continue
        base = base_probability(r, records, step)
        if base is None:
            continue
        d = (r.origin - start) // DAY
        y = int(r.outcome > r.price)
        actual = y - int(r.outcome < r.price)
        selected = direction(r.p)
        correct = selected != 0 and selected == actual
        b = 1 if base > 0.5 else -1
        days[d] += (
            1, selected != 0, correct, selected != 0 and b == actual, selected == 1,
            selected == -1, selected == 1 and not correct, selected == -1 and not correct,
            selected != 0 and actual == 0, (r.p - y) ** 2, (base - y) ** 2,
            -math.log(r.p if y else 1 - r.p), -math.log(base if y else 1 - base),
        )
    return days


def assess(observed: np.ndarray) -> dict:
    """Cells are equally weighted. Whole UTC blocks shared across all cells."""
    expected = np.array([DAYS * DAY // step for _, _, step in CELL])
    raw = observed.sum(axis=0)
    cells = [f"{pair}/{h}" for pair, h, _ in CELL]
    seen, selected, right, baseline_right = raw[:, :4].T
    cell_info = {}
    for i, name in enumerate(cells):
        n = int(selected[i])
        cell_info[name] = {
            "scheduled": int(expected[i]), "usable": int(seen[i]),
            "usable_coverage": float(seen[i] / expected[i]),
            "calls": n, "coverage": float(n / expected[i]),
            "accuracy": float(right[i] / n) if n else None,
            "baseline_accuracy_on_same_calls": float(baseline_right[i] / n) if n else None,
            "up_calls": int(raw[i, 4]), "down_calls": int(raw[i, 5]),
            "up_misses": int(raw[i, 6]), "down_misses": int(raw[i, 7]),
            "flat_calls_missed": int(raw[i, 8]),
        }
    result = dict(cells=cell_info, result="insufficient_coverage", live_decision="Wait")
    if (seen > 0).all():
        brier, base_brier, logloss, base_logloss = (raw[:, 9:].T / seen).mean(axis=1)
        result.update(
            macro_brier=float(brier), macro_baseline_brier=float(base_brier),
            macro_logloss=float(logloss), macro_baseline_logloss=float(base_logloss),
        )
    if not (
        (seen >= MIN_USABLE * expected).all()
        and (selected >= MIN_COVERAGE * expected).all()
        and (selected >= MIN_CALLS).all()
        and ((observed[:, :, 1] > 0).sum(axis=0) >= MIN_CALL_DAYS).all()
    ):
        return result

    accuracy = right / selected
    starts = np.random.default_rng(164).integers(0, DAYS - 7 + 1, size=(4000, DAYS // 7))
    blocks = np.stack([observed[i:i + 7].sum(axis=0) for i in range(DAYS - 6)])
    boot = blocks[starts].sum(axis=1)
    if (boot[:, :, 1] == 0).any():
        result["result"] = "insufficient_block_support"
        return result
    macro_accuracy = (boot[:, :, 2] / boot[:, :, 1]).mean(axis=1)
    macro_gain = ((boot[:, :, 2] - boot[:, :, 3]) / boot[:, :, 1]).mean(axis=1)
    low, high = np.quantile(macro_accuracy, [0.025, 0.975])
    gain_low, gain_high = np.quantile(macro_gain, [0.025, 0.975])
    # Unlike accuracy, this is the source probability's literal up vs non-up target;
    # flats are non-up here. A selected DOWN on a flat is nevertheless an accuracy miss.
    gates = {
        "every_cell_accuracy_at_least_80_percent": bool((accuracy >= ACCURACY).all()),
        "macro_accuracy_95_lower_at_least_80_percent": bool(low >= ACCURACY),
        "same_calls_accuracy_gain_95_lower_positive": bool(gain_low > 0),
        "brier_1_percent_better_than_base_and_coinflip": bool(
            brier <= (1 - PROB_GAIN) * min(base_brier, 0.25)
        ),
        "logloss_no_worse_than_base_and_coinflip": bool(logloss <= min(base_logloss, math.log(2))),
    }
    result.update(
        result="validated_direction_only" if all(gates.values()) else "direction_not_validated",
        macro_accuracy=float(accuracy.mean()),
        macro_accuracy_95=[float(low), float(high)],
        macro_accuracy_gain_95=[float(gain_low), float(gain_high)],
        gates=gates,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "score"))
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    proof = fingerprint()
    if args.manifest.name != f"{PROTOCOL}.json" or args.manifest.is_symlink():
        raise ValueError("Use a new, unlinked direction-forward-1.json manifest")
    if args.command == "register":
        with args.manifest.open("x", encoding="utf-8") as file:
            json.dump(manifest(int(time.time()), proof), file, indent=2)
        print(f"Registered sealed study in {args.manifest}")
        return
    run = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_manifest(run, time.time(), proof)
    path = (ROOT / "data" / "pulse.sqlite").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as con:
        con.execute("PRAGMA query_only=ON")
        observed = np.stack(
            [
                observations(read_cell(con, cell, run), cell[2], run["start"], run["end"])
                for cell in CELL
            ],
            axis=1,
        )
    print(json.dumps(assess(observed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
