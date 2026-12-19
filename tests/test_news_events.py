"""News event study: spike detection and price timing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wintrader.research.news_events import (
    BUCKET,
    GDELT_DELAY,
    Event,
    detect_spike,
    event_rows,
    price_at,
)

T0 = pd.Timestamp("2025-03-02 15:24", tz="UTC")


def _counts(spike_at: pd.Timestamp | None, base: float = 10.0) -> pd.Series:
    idx = pd.date_range((T0 - pd.Timedelta(hours=30)).floor("15min"), T0 + pd.Timedelta(hours=30),
                        freq="15min")  # GDELT buckets sit on the 15-minute grid
    s = pd.Series(base, index=idx)
    if spike_at is not None:
        s[s.index >= spike_at] = 6 * base
    return s


def test_spike_is_the_first_bucket_well_above_the_day_before():
    assert detect_spike(_counts(pd.Timestamp("2025-03-02 15:45", tz="UTC")), T0) == pd.Timestamp(
        "2025-03-02 15:45", tz="UTC")
    assert detect_spike(_counts(None), T0) is None
    # a spike that started long before the report (old news) is ignored as baseline
    early = _counts(pd.Timestamp("2025-03-01 10:00", tz="UTC"))
    assert detect_spike(early, T0) is None
    quiet = _counts(T0 + pd.Timedelta(minutes=30), base=0.0)  # 0 -> 0: floor applies
    assert detect_spike(quiet, T0) is None


def test_price_at_only_uses_closed_candles():
    idx = pd.date_range("2025-03-02 15:00", periods=4, freq="15min", tz="UTC")
    close = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    assert price_at(close, pd.Timestamp("2025-03-02 15:30", tz="UTC")) == 2.0  # 15:15 bar closed
    assert price_at(close, pd.Timestamp("2025-03-02 15:29", tz="UTC")) == 1.0
    assert np.isnan(price_at(close, pd.Timestamp("2025-03-02 15:10", tz="UTC")))


def test_event_rows_measure_the_move_already_done_when_gdelt_could_see_it():
    idx = pd.date_range((T0 - pd.Timedelta(hours=8)).floor("15min"), T0 + pd.Timedelta(hours=26),
                        freq="15min")
    # flat at 100, jumps to 120 right after the report, then drifts to 124 over the day
    price = np.where(idx < T0, 100.0, 120.0) + np.clip((idx - T0) / pd.Timedelta(hours=24), 0, 1) * 4
    close = pd.Series(price, index=idx)
    spike = pd.Timestamp("2025-03-02 16:00", tz="UTC")
    ev = Event("x", "test", T0, "unit test", "q", (("q",),))
    (row,) = event_rows(ev, {"SOL/USDT": close}, pd.DataFrame({"articles": _counts(spike)}),
                        pd.DataFrame({"articles": _counts(None)}))
    assert row["gdelt_spike_bucket"] == spike
    assert row["gdelt_readable_at"] == spike + BUCKET + GDELT_DELAY
    assert row["gdelt_delay_min"] == pytest.approx(66)  # 16:30 readable vs 15:24 report
    assert row["move_6h_before"] == pytest.approx(0.0)
    assert row["move_24h"] == pytest.approx(0.24, abs=0.002)
    assert row["share_of_24h_move_done_by_gdelt"] > 0.8  # most of it was already priced in
    assert row["hourly_feed_readable_at"] == pd.Timestamp("2025-03-02 17:30", tz="UTC")
    assert row["crypto_news_spike_bucket"] is None


def _gkg_zip(rows: list[list[str]]) -> bytes:
    import io
    import zipfile

    line = lambda r: "\t".join(r)  # noqa: E731
    text = "\n".join(line(r) for r in rows).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("20221108161500.gkg.csv", text)
    return buf.getvalue()


def _row(url: str, orgs: str = "", tone: str = "0,1,1", names: str = "") -> list[str]:
    r = [""] * 27
    r[4], r[13], r[15], r[23] = url, orgs, tone, names
    return r


def test_raw_files_are_counted_with_and_of_or_terms():
    from wintrader.research.news_events import count_file

    raw = _gkg_zip([
        _row("https://news.example/ftx-collapse-binance", tone="-5.0,1,6"),
        _row("https://news.example/markets", orgs="Securities And Exchange Commission",
             names="Bitcoin", tone="2.0,3,1"),
        _row("https://news.example/bitcoin-etf-approved", tone="4.0,5,1"),
        _row("https://news.example/weather-today"),
    ])
    out = count_file(raw, {"ftx": (("ftx",),),
                           "etf": (("bitcoin",), ("etf", "securities and exchange commission")),
                           "crypto": (("bitcoin", "crypto"),)})
    assert out["all"] == 4
    assert out["ftx"] == 1 and out["ftx_tone"] == -5.0
    assert out["etf"] == 2 and out["etf_tone"] == pytest.approx(3.0)  # url slug + org match
    assert out["crypto"] == 2
