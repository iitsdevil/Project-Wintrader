"""Offline tests: no Binance calls or real exchange outcomes."""

import sqlite3
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import adaptive_forward as af  # noqa: E402


class ForwardProtocolTests(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(":memory:")
        self.addCleanup(self.con.close)
        registered = datetime(2027, 4, 1, 12, tzinfo=UTC).timestamp()
        self.window = af.initialize_db(self.con, registered, "test-fingerprint")

    def test_sealed_schedule_and_fingerprint(self):
        start, end = self.window
        self.assertEqual(af.load_protocol(self.con, "test-fingerprint"), self.window)
        self.assertEqual(start % af.DAY, 0)
        self.assertEqual((end - start) // af.DAY, 56)
        with self.assertRaisesRegex(ValueError, "Frozen"):
            af.load_protocol(self.con, "different")
        with self.assertRaisesRegex(ValueError, "sealed"):
            af.assess(self.con, self.window, end + 10)
        self.assertEqual(af.assess(self.con, self.window, end + 11)["decision"], "insufficient_data")

    def test_warmup_can_defer_only_long_horizon(self):
        dec = int(datetime(2026, 12, 17, tzinfo=UTC).timestamp())
        eligible = af.eligible_cells(dec)
        self.assertEqual(len(eligible), 12)
        self.assertNotIn(("BTCUSDT", "4h"), eligible)
        with patch.object(af, "urlopen", side_effect=AssertionError("network used")):
            with self.assertRaisesRegex(ValueError, "post-lock"):
                af.fetch("BTCUSDT", "4h", dec)

    def test_candle_and_exact_target(self):
        start, _ = self.window
        step = 60

        def candle(close, px):
            return [(close - step) * 1000, px, px + 3, px - 3, px, 100, close * 1000 - 1]

        raw = [candle(t, 100.0 + (t // step) % 11)
               for t in range(start - 721 * step, start + 1, step)]
        unfinished = candle(start + step, 900.0)
        bars = af.closed_candles(raw + [unfinished], step, start + 2)
        self.assertEqual(bars.index.tolist()[-1], start)
        self.assertEqual(len(bars), 722)
        cell = ("BTCUSDT", "1m")
        issue = af.store_observation
        self.assertFalse(issue(self.con, cell, self.window, start, start + 11, bars))
        self.assertFalse(issue(
            self.con, cell, self.window, start, start + 2,
            bars.drop(start - 20 * step), clock=lambda: start + 3,
        ))
        self.assertTrue(issue(
            self.con, cell, self.window, start, start + 2, bars, clock=lambda: start + 3,
        ))
        record = self.con.execute("SELECT * FROM issued").fetchone()
        self.assertEqual(record[3], start + step)
        self.assertAlmostEqual(record[6], af.projection.predict(bars)["lower"])
        self.assertAlmostEqual(record[9], af.adaptive_range(bars.close)[1])
        with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable"):
            self.con.execute("UPDATE issued SET old_lo=0.5")
        bars = pd.DataFrame({"close": [107.0]}, index=[start + step])
        self.assertFalse(issue(
            self.con, cell, self.window, start + step, start + step + 11, bars,
        ))
        self.assertIsNone(self.con.execute("SELECT price FROM resolved").fetchone())
        self.assertFalse(issue(
            self.con, cell, self.window, start + step, start + step + 5, bars,
        ))
        self.assertEqual(self.con.execute("SELECT target,price FROM resolved").fetchall(),
                         [(start + step, 107.0)])

    def test_fixed_gate_pass_and_fail(self):
        start, end = self.window
        h = "4h"
        step = af.pulse.STEPS[h]
        cell = ("BTCUSDT", h)
        good, bad = sqlite3.connect(":memory:"), self.con
        self.addCleanup(good.close)
        af.initialize_db(good, start - 3600, "test")
        for i, origin in enumerate(range(start, end, step)):
            y = 103 if i % 5 == 0 else 100
            new_lo, new_hi = 99, 101
            for db, lo, hi in ((good, new_lo, new_hi), (bad, 98, 104)):
                db.execute("INSERT INTO issued VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (*cell, origin, origin + step, origin + 1, 100, 91, 109, lo, hi))
                db.execute("INSERT INTO resolved VALUES (?,?,?,?,?)",
                           (*cell, origin + step, origin + step + 1, y))
        with patch.object(af, "CELLS", (cell,)):
            result = af.assess(good, self.window, end + 11)
            self.assertEqual(result["decision"], "candidate_for_independent_review")
            self.assertGreater(result["paired_7_day_block_bootstrap_95"][0], 0)
            result = af.assess(bad, self.window, end + 11)
            self.assertEqual(result["decision"], "not_validated")
            self.assertFalse(result["gates"]["coverage_75_to_85_percent_in_every_cell"])


if __name__ == "__main__":
    unittest.main()
