"""Synthetic checks: no native market data, held-out labels, or live ledger."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/direction_audit.py"
spec = importlib.util.spec_from_file_location("direction_audit", SOURCE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def replay():
    idx = pd.to_datetime(
        [
            "2022-01-01 01:00", "2022-01-01 01:00", "2022-01-02 01:00",
            "2022-12-31 23:00", "2023-01-01 01:00", "2023-01-01 02:00",
            "2023-01-01 03:00",
        ],
        utc=True,
    )
    return pd.DataFrame(
        dict(
            score=[0.2, 0.2, -0.2, 0.2, 0.2, -0.1, 0.2],
            ret=[0.01, 0, -0.02, -0.02, 0.01, 0.01, 0],
            watch=[2, 0, 0, 2, 2, 2, 0],
            pair=["BTC", "SOL", "SOL", "BTC", "BTC", "SOL", "BTC"],
            h="1h",
            target=idx + pd.Timedelta(hours=1),
        ),
        index=idx,
    )


def test_only_past_resolved_nonflat_labels_enter_rates():
    data = replay()
    f = audit.calibrate(data)
    assert f.strong.tolist() == [True, False, True]
    assert f.agree.tolist() == [True, False, False]
    np.testing.assert_allclose(f.base, 0.5)
    # Flat and boundary-crossing labels excluded. Unseen down-low falls back to base.
    np.testing.assert_allclose(f.prob, [0.75, 0.5, 0.75])
    data.loc[data.index >= audit.FIRST_TEST, "ret"] *= -1
    np.testing.assert_allclose(audit.calibrate(data).prob, f.prob)


def test_denominators_asymmetry_and_paired_scores():
    f = audit.calibrate(replay())
    s = audit.summary(f, 10)
    assert (s["selected"], s["coverage"], s["nonflat"], s["correct"]) == (3, 0.3, 2, 1)
    assert s["brier"] == pytest.approx((0.25**2 + 0.5**2) / 2)
    assert s["delta_base"] == pytest.approx(s["brier"] - 0.25)
    assert s["logloss"] == pytest.approx(-np.log(0.75 * 0.5) / 2)
    assert s["missed_up"] == 0.5 and np.isnan(s["false_up"])
    assert s["micro"] == s["macro"] == 0.5
    assert np.isnan(s["lo95"])
    assert np.isnan(audit.summary(f[f.ret == 0], 10)["micro"])


def test_shared_market_weeks_are_not_independent_samples():
    idx = pd.date_range("2024-01-01", periods=40, freq="7D", tz="UTC")
    delta = pd.Series(np.tile([0.01, -0.01], 20), index=idx)
    interval = audit.clustered(delta)
    assert interval[1] < 0 < interval[2]
    np.testing.assert_allclose(audit.clustered(pd.concat([delta, delta])), interval, atol=1e-12)


def buffer(origin, stats=True):
    f = replay().iloc[:1].copy()
    f.index = pd.DatetimeIndex([origin], name="origin")
    f["target"] = f.index + pd.Timedelta(hours=1)
    stream = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(f), stream, write_statistics=stats)
    return pa.BufferReader(stream.getvalue())


def test_guard_checks_target_and_rejects_missing_timestamp_stats():
    cfg = SimpleNamespace(evaluation=SimpleNamespace(holdout_start="2026-02-14"))
    origin = audit.LOCK - pd.Timedelta(hours=2)
    assert len(audit.checked_rows(buffer(origin), "1h", cfg)) == 1
    with pytest.raises(ValueError, match="locked"):
        audit.checked_rows(buffer(origin + pd.Timedelta(hours=1)), "1h", cfg)
    with pytest.raises(ValueError, match="locked"):
        audit.checked_rows(buffer(origin, stats=False), "1h", cfg)
    with pytest.raises(ValueError, match="Invalid replay"):
        audit.checked_rows(buffer(origin), "4h", cfg)
