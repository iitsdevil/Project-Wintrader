"""Ingestion: retry, rate limiting, incremental updates, availability stamping.
All offline - exchanges and HTTP payloads are faked."""

from __future__ import annotations

import pandas as pd
import pytest

from wintrader.ingest import build_jobs
from wintrader.ingest.base import RateLimiter, RetryableError, retry
from wintrader.ingest.daily import (
    parse_blockchain_chart,
    parse_daily_closes,
    parse_fear_greed,
    parse_stablecoin_supply,
)
from wintrader.ingest.exchange import FundingRateJob, OhlcvJob, OpenInterestJob, TakerFlowJob
from wintrader.ingest.runner import run_job, run_jobs
from wintrader.store import ParquetStore, stamp

H_MS = 3_600_000
T0 = pd.Timestamp("2024-01-01", tz="UTC")
D = pd.Timedelta(days=1)


def ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


# --- retry / rate limit ---------------------------------------------------------------
def _flaky(failures: int, exc: Exception):
    calls = {"n": 0}

    def fn() -> str:
        calls["n"] += 1
        if calls["n"] <= failures:
            raise exc
        return "ok"

    return fn, calls


def _retry(fn, sleeps, max_retries=5):
    return retry(fn, max_retries=max_retries, backoff_base_s=1.0, backoff_max_s=5.0,
                 retry_on=(RetryableError,), sleep=sleeps.append, jitter=lambda: 0.0)


def test_retry_backs_off_exponentially_then_succeeds():
    fn, calls = _flaky(4, RetryableError("boom"))
    sleeps: list[float] = []
    assert _retry(fn, sleeps) == "ok"
    assert calls["n"] == 5 and sleeps == [1.0, 2.0, 4.0, 5.0]  # capped at backoff_max_s


def test_retry_gives_up_and_honours_retry_after():
    fn, calls = _flaky(99, RetryableError("429", retry_after=30.0))
    sleeps: list[float] = []
    with pytest.raises(RetryableError):
        _retry(fn, sleeps, max_retries=2)
    assert calls["n"] == 3 and sleeps == [30.0, 30.0]


def test_non_retryable_errors_are_not_retried():
    fn, calls = _flaky(99, ValueError("bad request"))
    with pytest.raises(ValueError):
        _retry(fn, [])
    assert calls["n"] == 1


def test_rate_limiter_enforces_minimum_spacing():
    t = {"now": 0.0}
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        t["now"] += s

    limiter = RateLimiter(1.0, clock=lambda: t["now"], sleep=sleep)
    limiter.wait()            # first call: no wait
    t["now"] += 0.3
    limiter.wait()            # 0.3s later: must wait the remaining 0.7s
    t["now"] += 5.0
    limiter.wait()            # long after: no wait
    assert slept == [pytest.approx(0.7)]


# --- fake exchange --------------------------------------------------------------------
class FakeExchange:
    """Serves hourly bars from T0 up to and including the bar that is still forming."""

    def __init__(self, now: pd.Timestamp, missing: set[int] = frozenset(), fail_first: int = 0):
        self.now, self.missing, self.fail = now, missing, fail_first
        self.since_seen: list[int] = []

    def _stamps(self, since: int, limit: int, step: int = H_MS) -> list[int]:
        first = max(since, ms(T0))
        first += (-first) % step
        out = [t for t in range(first, ms(self.now) + 1, step) if t not in self.missing]
        return out[:limit]

    def fetch_ohlcv(self, symbol, timeframe, since, limit):
        self.since_seen.append(since)
        if self.fail > 0:
            self.fail -= 1
            raise ConnectionError("temporary network failure")
        return [[t, 1.0, 2.0, 0.5, 1.5, 10.0] for t in self._stamps(since, limit)]

    def load_markets(self):
        return {}

    def market(self, symbol):
        return {"id": symbol.replace("/", "")}

    def publicGetKlines(self, params):  # noqa: N802 - ccxt's name for the raw endpoint
        assert params["symbol"] == "BTCUSDT" and params["interval"] == "1h"
        self.since_seen.append(params["startTime"])
        # raw klines arrive as strings: 10 traded, 6 of it bought by takers
        return [[t, "1.0", "2.0", "0.5", "1.5", "10.0", t + H_MS - 1, "15.0", 40, "6.0", "9.0",
                 "0"] for t in self._stamps(params["startTime"], params["limit"])]

    def fetch_funding_rate_history(self, symbol, since, limit):
        # settlement stamps carry a few ms of jitter, like the real exchange
        return [{"timestamp": t + 3, "fundingRate": 1e-4}
                for t in self._stamps(since, limit, 8 * H_MS)]

    def fetch_open_interest_history(self, symbol, period, since, limit):
        self.since_seen.append(since)
        return [{"timestamp": t, "openInterestAmount": 5.0, "openInterestValue": 9.0}
                for t in self._stamps(since, limit)]


def _job(cls, cfg, ex, now, **kw):
    return cls("fake", "BTC/USDT", "BTC/USDT", T0, cfg.ingest.http, pd.Timedelta(hours=3),
               exchange=ex, now=lambda: now, **kw)


@pytest.fixture()
def fast_cfg(cfg):
    http = cfg.ingest.http.model_copy(update={"backoff_base_s": 1e-4, "backoff_max_s": 1e-3})
    return cfg.model_copy(update={"ingest": cfg.ingest.model_copy(update={"http": http})})


def test_ohlcv_paginates_stamps_close_time_and_never_stores_the_forming_bar(fast_cfg, tmp_path):
    now = T0 + pd.Timedelta(hours=30, minutes=20)  # the 30:00 bar is still forming
    ex = FakeExchange(now, fail_first=2)  # also exercises retry on network errors
    job = _job(OhlcvJob, fast_cfg, ex, now, timeframe="1h", limit=7)
    store = ParquetStore(tmp_path)
    res = run_job(job, store, now)
    bars = store.read(job.dataset)
    assert res.added == 30 and res.not_yet_available == 1
    assert bars.index[-1] == T0 + pd.Timedelta(hours=29)
    assert (bars["available_time"] - bars.index == pd.Timedelta(hours=1)).all()
    assert (bars["available_time"] <= now).all()
    assert len(ex.since_seen) > 5  # 31 bars at 7 per page, plus the failed attempts


def test_second_run_is_incremental_and_idempotent(fast_cfg, tmp_path):
    store = ParquetStore(tmp_path)
    now1 = T0 + pd.Timedelta(hours=10, minutes=5)
    job = _job(OhlcvJob, fast_cfg, FakeExchange(now1), now1, timeframe="1h")
    assert run_job(job, store, now1).added == 10

    now2 = now1 + pd.Timedelta(hours=5)
    ex2 = FakeExchange(now2)
    job2 = _job(OhlcvJob, fast_cfg, ex2, now2, timeframe="1h")
    assert run_job(job2, store, now2).added == 5
    assert ex2.since_seen[0] == ms(T0 + pd.Timedelta(hours=10))  # resumed, no re-download
    assert run_job(job2, store, now2).added == 0  # nothing new: no-op
    bars = store.read(job.dataset)
    assert len(bars) == 15 and bars.index.is_unique and bars.index.is_monotonic_increasing


def test_funding_and_open_interest_availability(fast_cfg, tmp_path):
    now = T0 + pd.Timedelta(days=40, minutes=1)
    ex = FakeExchange(now)
    funding = _job(FundingRateJob, fast_cfg, ex, now).fetch(None)
    assert (funding.index.minute == 0).all() and (funding.index.second == 0).all()  # jitter gone
    assert (funding["available_time"] == funding.index).all()  # known at settlement

    oi_job = _job(OpenInterestJob, fast_cfg, ex, now, period="1h")
    oi = oi_job.fetch(None)
    assert (oi["available_time"] - oi.index == pd.Timedelta(hours=1)).all()
    # the exchange only serves ~30 days: the first request must stay inside that window
    assert ex.since_seen[0] >= ms(now - pd.Timedelta(days=30))


def test_taker_flow_is_stored_at_bar_close_and_never_for_the_forming_bar(fast_cfg, tmp_path):
    now = T0 + pd.Timedelta(hours=30, minutes=20)  # the 30:00 bar is still forming
    ex = FakeExchange(now)
    job = _job(TakerFlowJob, fast_cfg, ex, now, timeframe="1h", limit=7)
    store = ParquetStore(tmp_path)
    res = run_job(job, store, now)
    flow = store.read(job.dataset)
    assert job.dataset == "series/fake/BTC-USDT/taker_flow"
    assert res.added == 30 and res.not_yet_available == 1
    assert flow.index[-1] == T0 + pd.Timedelta(hours=29)
    assert (flow["available_time"] - flow.index == pd.Timedelta(hours=1)).all()
    assert flow.iloc[0][["volume", "quote_volume", "trades", "taker_buy_base",
                         "taker_buy_quote"]].tolist() == [10.0, 15.0, 40.0, 6.0, 9.0]
    later = now + pd.Timedelta(hours=3)
    ex2 = FakeExchange(later)
    assert run_job(_job(TakerFlowJob, fast_cfg, ex2, later, timeframe="1h"), store, later).added == 3
    assert ex2.since_seen[0] == ms(T0 + pd.Timedelta(hours=30))  # resumed, no re-download


def test_one_failing_feed_does_not_stop_the_others(fast_cfg, tmp_path):
    now = T0 + pd.Timedelta(hours=5, minutes=1)
    good = _job(OhlcvJob, fast_cfg, FakeExchange(now), now, timeframe="1h")

    class Broken:
        dataset, group, frequency = "series/x/GLOBAL/broken", "macro", None
        stale_after = D

        def fetch(self, since):
            raise RuntimeError("provider changed its API")

    results = run_jobs([Broken(), good], ParquetStore(tmp_path), now)
    assert results[0].error.startswith("RuntimeError") and results[1].added == 5


def test_provisional_rows_are_not_frozen_into_history(tmp_path):
    """Today's daily value is still changing; it must wait until it is final."""
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")

    class Daily:
        dataset, group, frequency, stale_after = "series/x/GLOBAL/d", "onchain", D, D

        def fetch(self, since):
            return stamp(pd.DataFrame({"v": [1.0, 2.0, 3.0]}, index=idx), idx + D, "x")

    store = ParquetStore(tmp_path)
    res = run_job(Daily(), store, now=pd.Timestamp("2024-01-03 12:00", tz="UTC"))
    assert res.added == 2 and res.not_yet_available == 1
    assert store.read(Daily.dataset)["v"].tolist() == [1.0, 2.0]


# --- payload parsers: timestamp alignment ---------------------------------------------
def test_blockchain_chart_alignment():
    payload = {"values": [{"x": 1704067200, "y": 5.0}, {"x": 1704153600, "y": 6.0}]}
    out = parse_blockchain_chart(payload, "active_addresses", pd.Timedelta(hours=60))
    assert out.index[0] == T0 and out["active_addresses"].tolist() == [5.0, 6.0]
    assert out["available_time"].iloc[0] == pd.Timestamp("2024-01-03 12:00", tz="UTC")


def test_stablecoin_supply_alignment_skips_malformed_rows():
    payload = [
        {"date": "1704067200", "totalCirculatingUSD": {"peggedUSD": 100.0, "peggedEUR": 3.0}},
        {"date": "1704153600", "totalCirculatingUSD": {}},
    ]
    out = parse_stablecoin_supply(payload, D)
    assert len(out) == 1 and out["stablecoin_supply_usd"].iloc[0] == 100.0
    assert out["available_time"].iloc[0] == T0 + D


def test_fear_greed_arrives_newest_first_and_is_sorted():
    payload = {"data": [{"value": "13", "timestamp": "1704153600"},
                        {"value": "20", "timestamp": "1704067200"}]}
    out = parse_fear_greed(payload, pd.Timedelta(hours=2))
    assert out.index.is_monotonic_increasing and out["fear_greed"].tolist() == [20.0, 13.0]
    assert out["available_time"].iloc[0] == T0 + pd.Timedelta(hours=2)


def test_macro_session_date_is_kept_across_timezones():
    """yfinance labels a session with local midnight (e.g. 2024-01-02 00:00-05:00).
    Converting that instant to UTC would be fine, but localising naively could shift the
    DATE; the Jan 2 session must stay Jan 2 and be usable only from Jan 3 00:00 UTC."""
    local = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], tz="America/New_York")
    history = pd.DataFrame({"Close": [4700.0, float("nan")]}, index=local)
    out = parse_daily_closes(history, "sp500", D)
    assert len(out) == 1  # NaN close dropped
    assert out.index[0] == pd.Timestamp("2024-01-02", tz="UTC")
    assert out["available_time"].iloc[0] == pd.Timestamp("2024-01-03", tz="UTC")
    # 21:00 UTC on Jan 2 is the actual US close; availability must not precede it
    assert out["available_time"].iloc[0] >= pd.Timestamp("2024-01-02 21:00", tz="UTC")


def test_default_config_builds_every_feed_group(cfg):
    jobs = build_jobs(cfg)
    assert {j.group for j in jobs} == {"ohlcv", "derivatives", "orderflow", "onchain",
                                       "sentiment", "macro"}
    names = [j.dataset for j in jobs]
    assert len(names) == len(set(names))
    assert "ohlcv/binance/BTC-USDT/15m" in names and "ohlcv/binance/JUP-USDT/1w" in names
    assert "series/binanceusdm/SOL-USDT/funding_rate" in names
    assert "series/yfinance/GLOBAL/us10y" in names
    assert "series/binance/BTC-USDT/taker_flow" in names
    flow = {j.dataset: j for j in jobs if j.group == "orderflow"}
    assert len(flow) == 6  # spot and perpetual for each of the three assets
    perp = flow["series/binanceusdm/JUP-USDT/taker_flow"]
    assert (perp.symbol, perp.endpoint) == ("JUP/USDT:USDT", "fapiPublicGetKlines")
    assert flow["series/binance/JUP-USDT/taker_flow"].endpoint == "publicGetKlines"
