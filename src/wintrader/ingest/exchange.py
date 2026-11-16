"""Exchange feeds via ccxt public endpoints (no API key): OHLCV and derivatives.

Availability rules
- OHLCV bar:            event = bar open,           available = open + timeframe (bar close)
- Funding rate:         event = settlement time,    available = same instant
- Open interest / L-S:  event = period start,       available = start + period
  (Binance already shows the row stamped T shortly after T. Whether that row is final
  or still aggregating over T..T+period is not documented, so it is treated as usable
  only from T + period: at worst one period late, never early.)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, partial
from typing import Any

import pandas as pd

from wintrader.config import HttpConfig
from wintrader.data.ohlcv import OHLCV_COLUMNS, timeframe_to_timedelta
from wintrader.ingest.base import with_retry
from wintrader.store.base import dataset_id, stamp


@cache
def get_exchange(exchange_id: str) -> Any:
    import ccxt  # lazy: everything else works offline

    return getattr(ccxt, exchange_id)({"enableRateLimit": True})  # ccxt throttles per exchange


def _retryable() -> tuple[type[BaseException], ...]:
    import ccxt

    return (ccxt.NetworkError,)  # includes timeouts, rate-limit and DDoS-protection errors


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


def _to_index(ms: pd.Series, floor: str | None = None) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True))
    return index.floor(floor) if floor else index


@dataclass
class _ExchangeJob:
    exchange_id: str
    symbol: str
    entity: str
    start: pd.Timestamp
    http: HttpConfig
    stale_after: pd.Timedelta
    exchange: Any = None  # injectable for tests
    now: Callable[[], pd.Timestamp] = field(default=lambda: pd.Timestamp.now(tz="UTC"))

    def _ex(self) -> Any:
        return self.exchange if self.exchange is not None else get_exchange(self.exchange_id)

    def _call(self, fn: Callable[[], list]) -> list:
        retry_on = _retryable() if self.exchange is None else (ConnectionError,)
        return with_retry(fn, self.http, retry_on)

    def _paginate(self, page: Callable[[int], list], since_ms: int, step_ms: int) -> list:
        """Walk forward from ``since_ms`` until the exchange returns nothing new."""
        rows: list = []
        end_ms = _ms(self.now())
        while since_ms < end_ms:
            batch = self._call(partial(page, since_ms))
            if not batch:
                break
            rows.extend(batch)
            last = batch[-1][0] if isinstance(batch[-1], list) else batch[-1]["timestamp"]
            if last + step_ms <= since_ms:
                break
            since_ms = last + step_ms
        return rows


@dataclass
class OhlcvJob(_ExchangeJob):
    timeframe: str = "1h"
    limit: int = 1000
    group: str = "ohlcv"

    def __post_init__(self) -> None:
        self.frequency: pd.Timedelta | None = timeframe_to_timedelta(self.timeframe)
        self.dataset = dataset_id("ohlcv", self.exchange_id, self.timeframe, self.entity)

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        tf = self.frequency
        assert tf is not None
        first = self.start if since is None else since + tf
        rows = self._paginate(
            lambda s: self._ex().fetch_ohlcv(self.symbol, self.timeframe, since=s, limit=self.limit),
            _ms(first), int(tf.total_seconds() * 1000),
        )
        frame = pd.DataFrame(rows, columns=["ts", *OHLCV_COLUMNS]).astype(float)
        frame.index = _to_index(frame.pop("ts"))
        return stamp(frame, frame.index + tf, self.exchange_id)


@dataclass
class TakerFlowJob(_ExchangeJob):
    """Buyer- and seller-initiated volume per bar, from the exchange's raw klines.

    A raw Binance kline is [open time, open, high, low, close, volume, close time,
    quote volume, trades, taker buy base volume, taker buy quote volume, unused]. The
    full history is served, like price bars. Event = bar open, available = bar close."""

    timeframe: str = "1h"
    endpoint: str = "publicGetKlines"  # ccxt name of the raw kline call
    limit: int = 1000
    group: str = "orderflow"
    COLUMNS = {"volume": 5, "quote_volume": 7, "trades": 8, "taker_buy_base": 9,
               "taker_buy_quote": 10}

    def __post_init__(self) -> None:
        self.frequency: pd.Timedelta | None = timeframe_to_timedelta(self.timeframe)
        self.dataset = dataset_id("series", self.exchange_id, "taker_flow", self.entity)

    def _page(self, market_id: str, since_ms: int) -> list:
        raw = getattr(self._ex(), self.endpoint)({
            "symbol": market_id, "interval": self.timeframe, "startTime": since_ms,
            "limit": self.limit})
        return [[int(r[0]), *r[1:]] for r in raw]

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        tf = self.frequency
        assert tf is not None
        self._call(lambda: self._ex().load_markets() or [])
        market_id = self._ex().market(self.symbol)["id"]
        first = self.start if since is None else since + tf
        rows = self._paginate(lambda s: self._page(market_id, s), _ms(first),
                              int(tf.total_seconds() * 1000))
        frame = pd.DataFrame(
            {name: [float(r[i]) for r in rows] for name, i in self.COLUMNS.items()},
            index=_to_index(pd.Series([r[0] for r in rows], dtype="int64")),
        )
        return stamp(frame, frame.index + tf, self.exchange_id)


@dataclass
class FundingRateJob(_ExchangeJob):
    interval: str = "8h"
    limit: int = 1000
    group: str = "derivatives"

    def __post_init__(self) -> None:
        # Some contracts settle more often than the nominal interval; the gap check
        # only flags spacings LONGER than expected, so that is harmless.
        self.frequency: pd.Timedelta | None = timeframe_to_timedelta(self.interval)
        self.dataset = dataset_id("series", self.exchange_id, "funding_rate", self.entity)

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        first = self.start if since is None else since + pd.Timedelta(minutes=1)
        rows = self._paginate(
            lambda s: self._ex().fetch_funding_rate_history(self.symbol, since=s, limit=self.limit),
            _ms(first), 60_000,
        )
        frame = pd.DataFrame(
            {"funding_rate": [float(r["fundingRate"]) for r in rows]},
            index=_to_index(pd.Series([r["timestamp"] for r in rows], dtype="int64"), "min"),
        )
        return stamp(frame, frame.index, self.exchange_id)


@dataclass
class _PeriodStatJob(_ExchangeJob):
    """Statistics the exchange only serves for a recent window (Binance: 30 days), so
    history accumulates from the first run onward - run ingestion at least that often."""

    period: str = "1h"
    max_lookback: pd.Timedelta = pd.Timedelta(days=29)
    limit: int = 500
    group: str = "derivatives"
    series: str = ""

    def __post_init__(self) -> None:
        self.frequency: pd.Timedelta | None = timeframe_to_timedelta(self.period)
        self.dataset = dataset_id("series", self.exchange_id, self.series, self.entity)

    def _page(self, since_ms: int) -> list:
        raise NotImplementedError

    def _columns(self, row: dict) -> dict[str, float]:
        raise NotImplementedError

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        period = self.frequency
        assert period is not None
        earliest = self.now() - self.max_lookback
        first = earliest if since is None else max(since + period, earliest)
        rows = self._paginate(self._page, _ms(first), int(period.total_seconds() * 1000))
        frame = pd.DataFrame(
            [self._columns(r) for r in rows],
            index=_to_index(pd.Series([r["timestamp"] for r in rows], dtype="int64")),
        )
        return stamp(frame, frame.index + period, self.exchange_id)


@dataclass
class OpenInterestJob(_PeriodStatJob):
    series: str = "open_interest"

    def _page(self, since_ms: int) -> list:
        return self._ex().fetch_open_interest_history(
            self.symbol, self.period, since=since_ms, limit=self.limit
        )

    def _columns(self, row: dict) -> dict[str, float]:
        return {
            "oi_contracts": float(row["openInterestAmount"]),
            "oi_value_usd": float(row["openInterestValue"]),
        }


@dataclass
class LongShortRatioJob(_PeriodStatJob):
    series: str = "long_short_ratio"

    def _page(self, since_ms: int) -> list:
        return self._ex().fetch_long_short_ratio_history(
            self.symbol, self.period, since=since_ms, limit=self.limit
        )

    def _columns(self, row: dict) -> dict[str, float]:
        return {"long_short_ratio": float(row["longShortRatio"])}
