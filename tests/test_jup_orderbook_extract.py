"""Synthetic checks for the pre-lock OKX 400-level spot replay."""

import hashlib
import io
import json
import tarfile
from datetime import date

import pytest

from scripts import jup_orderbook_extract as book

DAY = date(2025, 12, 1)
PAIR = "JUP-USDT"
T0, _ = book.clock_bounds(PAIR, DAY)


def snap(rel=40_000, *, bid_qty="1", ask_qty="1"):
    return row(
        rel, "snapshot",
        [[str(p), bid_qty, "1"] for p in (99, 98, 97, 96, 95)],
        [[str(p), ask_qty, "1"] for p in (101, 102, 103, 104, 105)],
    )


def row(rel, action, bids, asks, pair=PAIR):
    return (json.dumps({"action": action, "bids": bids, "asks": asks, "instId": pair,
                        "ts": str(T0 + rel)}) + "\n").encode()


def test_delay_inclusive_same_timestamp_source_order_and_stale_mask():
    timely = row(55_000, "update", [["99", "2", "1"]], [])
    same = row(55_000, "update", [["99", "4", "1"]], [])
    future = row(55_001, "update", [["99", "999", "1"]], [])
    rows, counts = book.replay([snap(), timely, same, future], PAIR, DAY)
    assert len(rows) == 1 and counts["same_timestamp"] == 1
    assert rows[0][:8] == [
        PAIR, book.iso(T0 + 60_000), book.iso(T0 + 55_000), book.iso(T0 + 60_000),
        "99", "101", "8", "5",
    ]
    assert float(rows[0][8]) == pytest.approx(3 / 13)
    assert counts["stale"] > 0
    assert counts["uninitialized"] == 1
    assert counts["minutes"] == 1440


@pytest.mark.parametrize(("offset", "expected"), [(29_999, 0), (30_000, 1), (30_001, 1)])
def test_max_age_is_30_seconds_inclusive(offset, expected):
    rows, counts = book.replay([snap(offset)], PAIR, DAY)
    assert len(rows) == counts["emitted"] == expected


def test_cross_and_malformed_updates_require_a_new_full_snapshot():
    cross = row(50_000, "update", [["102", "1", "1"]], [])
    ignored = row(109_000, "update", [["102", "0", "0"]], [])
    no_recovery = row(110_000, "update", [["99", "6", "1"]], [])
    malformed = row(230_000, "update", [["99", "NaN", "1"]], [])
    rows, counts = book.replay(
        [snap(), cross, ignored, no_recovery, snap(160_000), malformed], PAIR, DAY)
    assert counts["damaged"] == 2
    assert counts["ignored_until_snapshot"] == 2
    assert len(rows) == 1 and rows[0][1] == book.iso(T0 + 180_000)


def test_real_format_trailing_padding_is_not_an_order():
    first = json.loads(snap())
    first["bids"].extend([["0.0000", "0.000", "0"] for _ in range(395)])
    rows, counts = book.replay([(json.dumps(first) + "\n").encode()], PAIR, DAY)
    assert counts["damaged"] == 0 and rows[0][4:8] == ["99", "101", "5", "5"]


@pytest.mark.parametrize("fake", [["0", "0", "1"], ["99", "0", "0"], ["1", "1", "1"]])
def test_invalid_padding_or_following_quote_remains_fail_closed(fake):
    first = json.loads(snap())
    first["bids"].extend([["0", "0", "0"], fake])
    rows, counts = book.replay([(json.dumps(first) + "\n").encode()], PAIR, DAY)
    assert not rows and counts["damaged"] == 1


def test_empty_updates_do_not_freshen_last_quote():
    rows, counts = book.replay([snap(25_000), row(50_000, "update", [], [])], PAIR, DAY)
    assert not rows and counts["damaged"] == 1


def test_thin_ladders_emit_no_fabricated_top_five():
    delete = row(52_000, "update", [["95", "0", "0"]], [])
    rows, counts = book.replay([snap(), delete], PAIR, DAY)
    assert not rows and counts["thin"] == 1


@pytest.mark.parametrize(("bad", "match"), [
    (snap(38_000), "timestamp regressed"),
    (snap(86_400_000), "outside named UTC day"),
    (row(40_001, "update", [], [], pair="SOL-USDT"), "unexpected instrument"),
    (b'{"broken"\n', "unreadable JSON"),
    (b'{"ts":"1764547240000","ts":"1764547240001"}\n', "unreadable JSON"),
    (row(40_001, "fake", [], []), "unknown order-book action"),
])
def test_fatal_errors_do_not_produce_replay(bad, match):
    with pytest.raises(book.OrderBookError, match=match):
        book.replay([snap(), bad], PAIR, DAY)


def ofile(path, entries):
    with tarfile.open(path, mode="w:gz") as archive:
        for name, data in entries:
            member = tarfile.TarInfo(name=name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def test_archive_export_and_manifest(tmp_path):
    basename = f"{PAIR}-L2orderbook-400lv-{DAY}"
    path = tmp_path / f"{basename}.tar.gz"
    ofile(path, [(f"{basename}.data", snap())])
    out, audit = book.extract(path)
    assert out.decode().splitlines()[0] == ",".join(book.COLUMNS)
    assert len(out.decode().splitlines()) == 2
    assert audit["schema_version"] == 1 and audit["counts"]["emitted"] == 1
    assert audit["estimated_lag_ms"] == 5_000 and audit["max_quote_age_ms"] == 30_000
    assert not audit["receipt_time_observed"]
    assert not audit["sequence_verified"] and not audit["checksum_verified"]
    assert audit["archive_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert audit["csv_sha256"] == hashlib.sha256(out).hexdigest()


def test_unapproved_date_is_refused_before_the_file_is_read(tmp_path):
    with pytest.raises(book.OrderBookError, match="Jul-Dec 2025"):
        book.extract(tmp_path / "JUP-USDT-L2orderbook-400lv-2026-02-14.tar.gz")


def test_second_tar_member_cannot_be_hidden_in_the_archive(tmp_path):
    basename = f"{PAIR}-L2orderbook-400lv-{DAY}"
    path = tmp_path / f"{basename}.tar.gz"
    ofile(path, [(f"{basename}.data", snap()), ("unexpected.data", snap())])
    with pytest.raises(book.OrderBookError, match="Unexpected second"):
        book.extract(path)


@pytest.mark.parametrize("corrupt", [False, True])
def test_truncated_or_bad_gzip_trailer_cannot_yield_verified_rows(tmp_path, corrupt):
    basename = f"{PAIR}-L2orderbook-400lv-{DAY}"
    path = tmp_path / f"{basename}.tar.gz"
    ofile(path, [(f"{basename}.data", snap())])
    complete = path.read_bytes()
    assert book.extract(path)[1]["gzip_integrity_verified"]
    if corrupt:
        raw = complete[:-8] + bytes([complete[-8] ^ 1]) + complete[-7:]
    else:
        raw = complete[:-8]
    path.write_bytes(raw)
    with pytest.raises(book.OrderBookError, match="gzip integrity trailer"):
        book.extract(path)


def test_long_gap_is_reported_without_changing_replay_age_rule():
    changes = [snap(40_000), row(114_000, "update", [["99", "2", "1"]], [])]
    rows, audit = book.replay(changes, PAIR, DAY)
    assert audit["max_inter_event_gap_ms"] == 74_000
    assert audit["event_gaps_over_quote_age"] == 1
    assert [r[1] for r in rows] == [book.iso(T0 + 60_000), book.iso(T0 + 120_000)]
