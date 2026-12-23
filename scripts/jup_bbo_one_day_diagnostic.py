"""Predeclared one-day diagnostic, not a fit or a market-accuracy claim.

Usage from checkout: python -B scripts/jup_bbo_one_day_diagnostic.py --input-root <dir>
Reads only the already-held, audited OKX JUP spot 2025-12-01 raw order-book
archive and corresponding immutable native normalized candle/book files.
No network, explicit <=25 MiB raw bound, no writes, no fit, no trading.

At each fixed UTC five-minute origin, require a valid BBO tuple with an actual
best price/size change 5-30 seconds before the decision under the assumed
historical 5-second availability lag. The sign of best bid quantity minus
best ask quantity calls strictly up/down at the following five-minute close;
ties abstain. Compare causal reversal of the close(t-1min) vs close(t-6min)
move; a flat prior move is a comparator abstention. Also compare always
non-up, all on the SAME candidate-called rows. Coverage is calls divided
by 280 scheduled origins. Report non-flat directional hits and strict all-call
hits counting flat outcomes as misses; additionally report binary descriptive
hits treating up vs non-up (actual flat is non-up). No tuning or CI: this
is one historical day, not independent trials or promotion evidence.

Result: 277/280 calls, 121/250 non-flat correct vs 108/250 reversal and
133/250 always non-up. Counting target flats as misses: 121/277, 108/277,
133/277 respectively. Binary descriptive hits: 131/277, 118/277, 160/277.
The fixed size-imbalance rule loses to always non-up. Zero traded trials.
"""

import argparse
import io
import json
import runpy
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd


def main(root: Path) -> None:
    day = pd.Timestamp("2025-12-01", tz="UTC")
    end = day + pd.Timedelta(days=1)
    pair = "JUP-USDT"
    name = f"{pair}-{day:%Y-%m-%d}.csv"
    native = root / "native"
    audited_book = native / "books" / name
    audited_candles = native / "candles" / name
    raw = root / "raw" / "JUP-USDT-L2orderbook-400lv-2025-12-01.tar.gz"
    book_audit = json.loads(audited_book.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    if raw.stat().st_size != 25_094_798 or not book_audit["gzip_integrity_verified"]:
        raise ValueError("Not the exact preflight-verified source")

    ext = runpy.run_path("scripts/jup_orderbook_extract.py")
    scope = ext["replay"].__globals__
    scope["TOP"] = 1  # Private in-memory output only, no change to the frozen extractor.
    apply = scope["Book"].apply
    as_qty = scope["Side"].top_qty
    previous = changed_at = None
    changes = []

    def track(self, event, *, snapshot):
        nonlocal previous, changed_at
        apply(self, event, snapshot=snapshot)
        bid, ask = self.bids.best, self.asks.best
        quote = (bid, ask, self.bids.qty[bid], self.asks.qty[ask])
        if quote != previous:
            previous = quote
            changed_at = int(event["ts"])

    def measure(self):
        if self.descending:
            changes.append(changed_at)
        return as_qty(self)

    scope["Book"].apply = track
    scope["Side"].top_qty = measure
    raw_csv, audit = ext["extract"](raw, max_compressed_mib=25)
    if (audit["archive_sha256"] != book_audit["archive_sha256"]
        or not audit["gzip_integrity_verified"] or audit["counts"]["damaged"] != 0):
        raise ValueError("Unverified raw archive or damaged reconstruction")
    generated = pd.read_csv(io.BytesIO(raw_csv), dtype=str)
    keys = ["instrument", "decision_time", "event_time", "available_time", "best_bid", "best_ask"]
    oracle = pd.read_csv(audited_book, usecols=keys, dtype=str)
    pd.testing.assert_frame_equal(generated[keys], oracle[keys])

    replay = runpy.run_path("scripts/jup_orderbook_replay.py")
    book = replay["read_daily"](audited_book, pair, day, "books").iloc[:, 0]
    candles = replay["read_daily"](audited_candles, pair, day, "candles").iloc[:, 0]
    grid, paired = replay["pair_rows"](candles, book, day, end)
    if len(grid) != 280 or len(grid) != len(paired):
        raise ValueError("Missing expected complete candle/book clock support")
    t = pd.DatetimeIndex(pd.to_datetime(generated.decision_time, utc=True))
    event = pd.DatetimeIndex(pd.to_datetime(generated.event_time, utc=True))
    earliest = pd.DatetimeIndex(pd.to_datetime(generated.available_time, utc=True))
    changed = pd.DatetimeIndex(pd.to_datetime(changes, unit="ms", utc=True))
    min_age = pd.Timedelta(seconds=5)
    max_age = pd.Timedelta(seconds=30)
    if (not (changed <= event).all() or not (earliest <= t).all()
        or not ((earliest - event) == min_age).all()):
        raise ValueError("Availability-clock violation")
    valid_quote = ((t - changed) >= min_age) & ((t - changed) <= max_age)
    eligible = pd.Series(valid_quote, index=t).reindex(grid, fill_value=False)
    # Header inherited from extractor, but this isolated TOP=1 re-read is top-one.
    sign = pd.Series([
        int(Decimal(bid) > Decimal(ask)) - int(Decimal(bid) < Decimal(ask))
        for bid, ask in zip(generated.bid_qty_top5, generated.ask_qty_top5, strict=True)
    ], index=t).reindex(grid)
    called = eligible & sign.notna() & sign.ne(0)
    if not called.any():
        print(f"Scheduled {len(grid)}; clock-eligible {int(eligible.sum())}; no candidate calls.")
        return
    origins = grid[called.to_numpy()]
    step = pd.Timedelta(minutes=5)
    minute = pd.Timedelta(minutes=1)
    ended = candles.copy()
    ended.index += minute
    difference = ended.reindex(origins + step).to_numpy() - ended.reindex(origins).to_numpy()
    reversal_input = (ended.reindex(origins - minute).to_numpy()
                      - ended.reindex(origins - minute - step).to_numpy())
    if not (np.isfinite(difference).all() and np.isfinite(reversal_input).all()):
        raise ValueError("Missing exact realized or prior completed close")
    actual = np.sign(difference).astype(int)
    candidate = sign.loc[origins].to_numpy(dtype=int)
    reversal = -np.sign(reversal_input).astype(int)
    other = np.full(len(origins), -1)
    nonflat = actual != 0
    print(f"Scheduled={len(grid)} BBO clock-eligible={int(eligible.sum())} "
          f"equal-size abstentions={int((eligible & sign.eq(0)).sum())} "
          f"calls={len(origins)} coverage={len(origins)/len(grid):.4%}")
    print(f"Calls: up={int((candidate>0).sum())} down={int((candidate<0).sum())}; outcomes: "
          f"up={int((actual>0).sum())} down={int((actual<0).sum())} flat={int((actual==0).sum())}")
    for label, pred in [("best-quote size imbalance", candidate),
                        ("causal prior reversal", reversal), ("always non-up", other)]:
        correct = (pred == actual) & nonflat
        binary = (pred != 0) & ((pred > 0) == (actual > 0))
        n_valid = int(nonflat.sum())
        a, b = int(correct.sum()), int(binary.sum())
        a_rate = f"{a/n_valid:.4%}" if n_valid else "n/a"
        print(f"{label}: non-flat {a}/{n_valid} {a_rate}; "
              f"strict flat=miss {a}/{len(actual)} {a/len(actual):.4%}; "
              f"binary up vs non-up {b}/{len(actual)} {b/len(actual):.4%}; "
              f"comparator abstentions {int((pred==0).sum())}")
    print("One predeclared day, descriptions only. No fit, timing guarantee, or live/financial inference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    main(parser.parse_args().input_root)
