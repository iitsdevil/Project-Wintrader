"""Extract delayed minute quote features from one pre-lock OKX 400-level spot day."""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import BinaryIO

DAY_MS = 86_400_000
MINUTE_MS = 60_000
LAG_MS = 5_000
MAX_AGE_MS = 30_000
SIDE_LIMIT = 400
TOP = 5
MIB = 1_048_576
MAX_LINE = 512 * 1024
MAX_MEMBER = 4 * 1024 * MIB
TAR_OVERHEAD = MIB
START = date(2025, 7, 1)
STOP = date(2026, 1, 1)
INSTRUMENTS = {"BTC-USDT", "SOL-USDT", "JUP-USDT"}
ARCHIVE = re.compile(r"((?:BTC|SOL|JUP)-USDT)-L2orderbook-400lv-(\d{4}-\d{2}-\d{2})\.tar\.gz")
INTEGER = re.compile(r"[0-9]{13}")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
COLUMNS = (
    "instrument", "decision_time", "event_time", "available_time", "best_bid",
    "best_ask", "bid_qty_top5", "ask_qty_top5", "imbalance_top5",
)


class OrderBookError(ValueError):
    """The file cannot establish a safe, chronological single-venue replay."""


def clock_bounds(instrument: str, day: date) -> tuple[int, int]:
    if instrument not in INSTRUMENTS or not START <= day < STOP:
        raise OrderBookError("Require selected OKX spot instrument and Jul-Dec 2025 UTC date")
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * 1000
    return start, start + DAY_MS


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat(timespec="milliseconds")[:-6] + "Z"


def decimal_value(value: object) -> Decimal:
    # Archive levels are conventional decimal quantities, not exponent notation.
    if type(value) not in (str, int, float):
        raise OrderBookError("Unexpected price/quantity type")
    text = str(value)
    if len(text) > 64 or not NUMBER.fullmatch(text):
        raise OrderBookError("Invalid price/quantity")
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise OrderBookError("Invalid decimal") from exc


def deltas(raw: object, *, reverse: bool, snapshot: bool) -> list[tuple[Decimal, Decimal]]:
    if not isinstance(raw, list) or len(raw) > SIDE_LIMIT:
        raise OrderBookError("Invalid price-level array")
    levels: list[tuple[Decimal, Decimal]] = []
    seen = set()
    prev, padding_price = None, None
    for entry in raw:
        if not isinstance(entry, list) or len(entry) != 3:
            raise OrderBookError("Expected three fields per archived level")
        # The provider's third field is not used to infer orders or sequencing.
        price, qty = decimal_value(entry[0]), decimal_value(entry[1])
        if snapshot and qty == 0:
            # OKX can pad a thin 400-slot snapshot with trailing identical
            # zero-qty/zero-count slots. They are not prices on the book.
            if (entry[2] not in ("0", 0) or price in seen
                    or (padding_price is not None and price != padding_price)):
                raise OrderBookError("Invalid empty snapshot padding")
            padding_price = price
            continue
        if price <= 0 or price in seen or padding_price is not None:
            raise OrderBookError("Bad price, duplicate price, or quote after empty padding")
        if snapshot and prev is not None and (prev < price if reverse else prev > price):
            raise OrderBookError("Snapshot levels not ordered best-to-worst")
        prev = price
        seen.add(price)
        levels.append((price, qty))
    return levels


@dataclass
class Side:
    descending: bool
    qty: dict[Decimal, Decimal] = field(default_factory=dict)
    prices: list[Decimal] = field(default_factory=list)

    def update(self, entries: list[tuple[Decimal, Decimal]]) -> None:
        for price, size in entries:
            if size == 0:
                if price in self.qty:
                    del self.qty[price]
                    self.prices.pop(bisect.bisect_left(self.prices, price))
            else:
                if price not in self.qty:
                    bisect.insort(self.prices, price)
                self.qty[price] = size
        excess = len(self.prices) - SIDE_LIMIT
        if excess > 0:
            tail = self.prices[:excess] if self.descending else self.prices[SIDE_LIMIT:]
            for price in tail:
                del self.qty[price]
            if self.descending:
                del self.prices[:excess]
            else:
                del self.prices[SIDE_LIMIT:]

    @property
    def best(self) -> Decimal | None:
        return self.prices[-1 if self.descending else 0] if self.prices else None

    def top_qty(self) -> Decimal:
        keys = self.prices[-TOP:] if self.descending else self.prices[:TOP]
        return sum((self.qty[p] for p in keys), start=Decimal(0))


@dataclass
class Book:
    bids: Side = field(default_factory=lambda: Side(True))
    asks: Side = field(default_factory=lambda: Side(False))

    def apply(self, event: dict, *, snapshot: bool) -> None:
        bids = deltas(event.get("bids"), reverse=True, snapshot=snapshot)
        asks = deltas(event.get("asks"), reverse=False, snapshot=snapshot)
        if not snapshot and not (bids or asks):
            raise OrderBookError("Empty update cannot freshen quotes")
        self.bids.update(bids)
        self.asks.update(asks)
        bid, ask = self.bids.best, self.asks.best
        if bid is None or ask is None or bid >= ask:
            raise OrderBookError("One-sided, locked, or crossed reconstructed book")


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values: dict[str, object] = {}
    for key, value in pairs:
        if key in values:
            raise OrderBookError("Duplicate object key")
        values[key] = value
    return values


def parse_row(raw: bytes, instrument: str, start: int, end: int, i: int) -> tuple[dict, int]:
    if len(raw) > MAX_LINE:
        raise OrderBookError(f"Record {i}: exceeds line-size bound")
    try:
        event = json.loads(raw, object_pairs_hook=unique_object)
    except (UnicodeDecodeError, ValueError) as exc:
        raise OrderBookError(f"Record {i}: unreadable JSON") from exc
    if not isinstance(event, dict) or event.get("instId") != instrument:
        raise OrderBookError(f"Record {i}: unexpected instrument or object")
    ts = event.get("ts")
    if type(ts) not in (str, int) or not INTEGER.fullmatch(str(ts)):
        raise OrderBookError(f"Record {i}: invalid exchange millisecond timestamp")
    t = int(ts)
    if not start <= t < end:
        raise OrderBookError(f"Record {i}: event outside named UTC day")
    if event.get("action") not in ("snapshot", "update"):
        raise OrderBookError(f"Record {i}: unknown order-book action")
    return event, t


def replay(lines: Iterable[bytes], instrument: str, day: date) -> tuple[list[list[str]], dict]:
    start, end = clock_bounds(instrument, day)
    counts = dict(records=0, snapshots=0, updates=0, damaged=0, ignored_until_snapshot=0,
                  same_timestamp=0, minutes=0, uninitialized=0, stale=0, thin=0,
                  first_event_time=None, last_event_time=None,
                  max_inter_event_gap_ms=0, event_gaps_over_quote_age=0)
    cursor, last = start, None
    book: Book | None = None
    rows: list[list[str]] = []

    def emit(until: int) -> None:
        nonlocal cursor
        # An event timestamped t becomes eligible at t+5000 inclusive.
        while cursor < min(end, until):
            if book is None or last is None:
                counts["uninitialized"] += 1
            elif cursor - last > MAX_AGE_MS:
                counts["stale"] += 1
            elif min(len(book.bids.prices), len(book.asks.prices)) < TOP:
                counts["thin"] += 1
            else:
                assert LAG_MS <= cursor - last
                nq, aq = book.bids.top_qty(), book.asks.top_qty()
                rows.append([
                    instrument, iso(cursor), iso(last), iso(last + LAG_MS), str(book.bids.best),
                    str(book.asks.best), str(nq), str(aq), str((nq - aq) / (nq + aq)),
                ])
            counts["minutes"] += 1
            cursor += MINUTE_MS

    for i, raw in enumerate(lines, 1):
        event, t = parse_row(raw, instrument, start, end, i)
        if last is not None and t < last:
            raise OrderBookError(f"Record {i}: timestamp regressed; replay not published")
        emit(t + LAG_MS)
        if last is not None:
            gap = t - last
            counts["max_inter_event_gap_ms"] = max(counts["max_inter_event_gap_ms"], gap)
            counts["event_gaps_over_quote_age"] += int(gap > MAX_AGE_MS)
        if last == t:
            counts["same_timestamp"] += 1
        last = t
        if counts["first_event_time"] is None:
            counts["first_event_time"] = iso(t)
        counts["records"] += 1
        snapshot = event["action"] == "snapshot"
        if snapshot:
            counts["snapshots"] += 1
            book = Book()
        else:
            counts["updates"] += 1
        if book is None:
            counts["ignored_until_snapshot"] += 1
            continue
        try:
            book.apply(event, snapshot=snapshot)
        except OrderBookError:
            counts["damaged"] += 1
            book = None  # new trustworthy snapshot required; never reuse old quotes

    if last is None or not counts["snapshots"]:
        raise OrderBookError("Archive has no snapshot")
    emit(end)
    counts["last_event_time"] = iso(last)
    counts["emitted"] = len(rows)
    return rows, counts


def lines_in(member: BinaryIO) -> Iterator[bytes]:
    first = member.readline(MAX_LINE + 1)
    # Tar member size bounds this stream. Lines are never treated as snapshots by default.
    if not first:
        raise OrderBookError("Empty archive member")
    yield first
    while line := member.readline(MAX_LINE + 1):
        yield line


class BoundedGzip:
    """File-like decoded stream with an absolute and per-member output ceiling."""

    def __init__(self, stream: gzip.GzipFile):
        self.stream = stream
        self.count = 0
        self.limit = MAX_MEMBER + TAR_OVERHEAD

    def read(self, size: int) -> bytes:
        data = self.stream.read(min(size, self.limit - self.count + 1))
        self.count += len(data)
        if self.count > self.limit:
            raise OrderBookError("Uncompressed archive exceeds member or trailer bounds")
        return data


def read_verified_tar(
    raw: BinaryIO, member_name: str, instrument: str, day: date,
) -> tuple[list[list[str]], dict]:
    try:
        with gzip.GzipFile(fileobj=raw, mode="rb") as stream:
            bounded = BoundedGzip(stream)
            with tarfile.open(fileobj=bounded, mode="r|") as tar:
                member = tar.next()
                if (member is None or not member.isfile() or member.name != member_name
                        or not 0 < member.size <= MAX_MEMBER
                        or not 512 <= member.offset_data <= TAR_OVERHEAD):
                    raise OrderBookError("Unexpected tar member or uncompressed size")
                # Allow tar block padding/header ahead of the end-of-stream marker only
                # within this small overhead budget; never drain decompressed data unbounded.
                bounded.limit = min(bounded.limit, member.offset_data + member.size + TAR_OVERHEAD)
                body = tar.extractfile(member)
                if body is None:
                    raise OrderBookError("Archive data member unavailable")
                with body:
                    rows, counts = replay(lines_in(body), instrument, day)
                if tar.next() is not None:
                    raise OrderBookError("Unexpected second tar member")
            # tarfile can stop at the TAR end marker before GzipFile verifies
            # the CRC32/ISIZE trailer. A bounded drain all the way to EOF is required.
            while tail := bounded.read(MIB):
                if tail.strip(b"\x00"):
                    raise OrderBookError("Unexpected data after TAR end marker")
    except (EOFError, gzip.BadGzipFile) as exc:
        raise OrderBookError("Missing or corrupt gzip integrity trailer") from exc
    return rows, counts


def extract(path: Path, max_compressed_mib: int = 192) -> tuple[bytes, dict]:
    match = ARCHIVE.fullmatch(path.name)
    if not match or not 1 <= max_compressed_mib <= 512:
        raise OrderBookError("Require an official 400-level spot daily filename and a valid cap")
    instrument, day_text = match.groups()
    day = date.fromisoformat(day_text)
    clock_bounds(instrument, day)  # refuse out-of-window files before opening them
    with path.open("rb") as raw:
        before = os.fstat(raw.fileno())
        if not 0 < before.st_size <= max_compressed_mib * MIB:
            raise OrderBookError("Compressed archive exceeds approved size bound")
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
        raw.seek(0)
        rows, counts = read_verified_tar(raw, path.name[:-7] + ".data", instrument, day)
        after = os.fstat(raw.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OrderBookError("Archive changed during extraction")
    text = io.StringIO(newline="")
    out = csv.writer(text, lineterminator="\n")
    out.writerow(COLUMNS)
    out.writerows(rows)
    data = text.getvalue().encode("ascii")
    audit = {
        "schema_version": 1, "instrument": instrument, "utc_day": day_text,
        "archive_filename": path.name, "archive_sha256": digest,
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "time_basis": "exchange_event_plus_fixed_historical_lag",
        "estimated_lag_ms": LAG_MS, "max_quote_age_ms": MAX_AGE_MS,
        "sequence_verified": False, "checksum_verified": False,
        "gzip_integrity_verified": True, "receipt_time_observed": False, "counts": counts,
    }
    return data, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local, licensed OKX daily TAR.GZ archive")
    parser.add_argument("--output", type=Path, required=True, help="New normalized minute CSV")
    parser.add_argument("--max-compressed-mib", type=int, default=192)
    args = parser.parse_args()
    output = args.output
    manifest = output.with_suffix(".manifest.json")
    if output.suffix != ".csv" or output.exists() or manifest.exists():
        parser.error("Specify a new CSV and matching unused manifest path")
    try:
        data, audit = extract(args.archive, args.max_compressed_mib)
        # No output is opened if parsing, archive bounds or chronology checks fail.
        with output.open("xb") as f:
            f.write(data)
        with manifest.open("x", encoding="ascii") as f:
            json.dump(audit, f, sort_keys=True, indent=2)
            f.write("\n")
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Could not extract pre-lock archive: {exc}\n")
    print(f"Extracted {audit['counts']['emitted']} timely minutes to {output.name}")


if __name__ == "__main__":
    main()
