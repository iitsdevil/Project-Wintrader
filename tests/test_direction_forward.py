"""Synthetic checks for the prospective direction protocol; no market-data reads."""

import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/direction_forward.py"
SPEC = importlib.util.spec_from_file_location("direction_forward", SOURCE)
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


def test_manifest_has_wholly_postlock_warmup_and_refuses_early_score():
    run = audit.manifest(audit.LOCK_END, "frozen")
    assert run["warm_start"] - 722 * max(c[2] for c in audit.CELL) >= audit.LOCK_END
    assert run["start"] - run["warm_start"] == audit.WARMUP
    assert run["end"] - run["start"] == audit.DAYS * audit.DAY
    with pytest.raises(ValueError, match="sealed"):
        audit.validate_manifest(run, run["seal"] - 1, "frozen")
    with pytest.raises(ValueError, match="frozen"):
        audit.validate_manifest(run, run["seal"], "changed")
    audit.validate_manifest(run, run["seal"], "frozen")


def test_postseal_query_rejects_wrong_version_target_late_and_old_rows():
    step = 300
    cell = audit.CELL[0]
    run = audit.manifest(audit.LOCK_END, "frozen")
    start = run["start"]
    with sqlite3.connect(":memory:") as con:
        con.execute(
            "CREATE TABLE calls(version, pair, horizon, origin, target, "
            "issued, resolved, price, p, outcome)"
        )
        for i, ver, span, issue, settle in (
            (0, audit.VERSION, step, 2, step + 4),
            (1, "older", step, 2, step + 4),
            (2, audit.VERSION, step * 2, 2, step * 2 + 4),
            (3, audit.VERSION, step, 11, step + 4),
            (4, audit.VERSION, step, 2, step * 4),
            (5, audit.VERSION, step, 2, step - 1),
            (-5000, audit.VERSION, step, 2, step + 4),
        ):
            t = start + i * step
            con.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ver, *cell[:2], t, t + span, t + issue, t + settle, 100, 0.88, 102),
            )
        assert list(audit.read_cell(con, cell, run)) == [start]


def test_future_resolved_outcomes_do_not_enter_base_and_flats_are_misses():
    audit_start, step = 100000, 300
    rows = {
        audit_start - i * step: audit.Record(
            audit_start - i * step, audit_start - i * step + 1,
            audit_start - (i - 1) * step + 1, 100, 0.49, 101,
        )
        for i in range(1, audit.HISTORY + 1)
    }
    rows[audit_start - step] = audit.Record(
        audit_start - step, audit_start - step + 1, audit_start + 10, 100, 0.49, 90
    )
    current = audit.Record(audit_start, audit_start + 1, audit_start + step, 100, 0.15, 100)
    rows[audit_start] = current
    assert audit.base_probability(current, rows, step) == pytest.approx(143.5 / 144)
    day = audit.observations(rows, step, audit_start, audit_start + audit.DAY)[0]
    assert day[:9].tolist() == [1, 1, 0, 0, 0, 1, 0, 1, 1]
    assert day[9] == pytest.approx(0.15**2)
    assert [audit.direction(p) for p in [0.20, 0.201, 0.799, 0.80]] == [-1, 0, 0, 1]


def test_minimal_coverage_accuracy_and_paired_advantage_gates():
    observed = np.zeros((audit.DAYS, len(audit.CELL), len(audit.METRICS)))
    for ix, (_, _, step) in enumerate(audit.CELL):
        observed[:, ix, :4] = [audit.DAY // step, 10, 9, 5]
        observed[:, ix, 9:] = np.array([0.20, 0.25, 0.60, 0.69]) * (audit.DAY // step)
    assert audit.assess(observed)["result"] == "insufficient_coverage"  # 5m: <5%
    observed[:, :, 1:4] = [20, 18, 10]
    assert audit.assess(observed)["result"] == "validated_direction_only"
    observed[:, 0, 2] = 15  # Even a macro win cannot hide one poor market cell.
    assert audit.assess(observed)["result"] == "direction_not_validated"
    observed[:, 0, 2] = 18
    observed[:, :, 3] = 18
    assert audit.assess(observed)["result"] == "direction_not_validated"
