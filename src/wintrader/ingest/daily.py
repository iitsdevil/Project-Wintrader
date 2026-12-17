"""Daily keyless feeds: on-chain (blockchain.info, DefiLlama), sentiment (alternative.me),
macro (Yahoo Finance via yfinance).

Each provider stamps a daily value at 00:00 UTC of its day. That stamp is NOT when the
number became known, so every job adds a configurable ``availability_lag``. Lags are
set conservatively (later than reality); being late costs a little freshness, being
early is look-ahead bias.

Parsing is kept in pure functions (payload -> frame) so alignment is unit-testable
without network access. Each provider's full history is small, so jobs refetch it and
the runner keeps only rows newer than what is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from wintrader.ingest.base import HttpClient
from wintrader.store.base import dataset_id, stamp

DAY = pd.Timedelta(days=1)


def _daily_frame(
    seconds: list[int], values: dict[str, list[Any]], lag: pd.Timedelta, source: str
) -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(seconds, dtype="int64"), unit="s", utc=True))
    frame = pd.DataFrame(values, index=index.floor("D"))
    return stamp(frame, frame.index + lag, source)


# --- pure parsers -------------------------------------------------------------------
def parse_blockchain_chart(payload: dict, column: str, lag: pd.Timedelta) -> pd.DataFrame:
    points = payload["values"]
    return _daily_frame(
        [p["x"] for p in points], {column: [float(p["y"]) for p in points]}, lag, "blockchain_info"
    )


def parse_stablecoin_supply(payload: list[dict], lag: pd.Timedelta) -> pd.DataFrame:
    rows = [r for r in payload if "peggedUSD" in r.get("totalCirculatingUSD", {})]
    return _daily_frame(
        [int(r["date"]) for r in rows],
        {"stablecoin_supply_usd": [float(r["totalCirculatingUSD"]["peggedUSD"]) for r in rows]},
        lag, "defillama",
    )


def parse_fear_greed(payload: dict, lag: pd.Timedelta) -> pd.DataFrame:
    rows = payload["data"]
    return _daily_frame(
        [int(r["timestamp"]) for r in rows], {"fear_greed": [float(r["value"]) for r in rows]},
        lag, "alternative_me",
    ).sort_index()


def parse_daily_closes(history: pd.DataFrame, column: str, lag: pd.Timedelta) -> pd.DataFrame:
    """``history``: daily bars indexed by exchange-local session date (yfinance layout).
    The session DATE is kept and re-labelled as 00:00 UTC of that date."""
    closes = history["Close"].dropna()
    days = pd.DatetimeIndex(closes.index).tz_localize(None).normalize().tz_localize("UTC")
    frame = pd.DataFrame({column: closes.to_numpy(dtype=float)}, index=days)
    return stamp(frame, frame.index + lag, "yfinance")


# --- jobs ---------------------------------------------------------------------------
@dataclass
class _DailyJob:
    name: str
    availability_lag: pd.Timedelta
    stale_after: pd.Timedelta
    client: HttpClient | None = None
    frequency: pd.Timedelta | None = DAY


@dataclass
class BlockchainChartJob(_DailyJob):
    chart: str = ""
    group: str = "onchain"

    def __post_init__(self) -> None:
        self.dataset = dataset_id("series", "blockchain_info", self.name, "BTC")

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        assert self.client is not None
        payload = self.client.get_json(
            f"https://api.blockchain.info/charts/{self.chart}",
            {"timespan": "all", "format": "json", "sampled": "false"},
        )
        return parse_blockchain_chart(payload, self.name, self.availability_lag)


@dataclass
class StablecoinSupplyJob(_DailyJob):
    group: str = "onchain"

    def __post_init__(self) -> None:
        self.dataset = dataset_id("series", "defillama", self.name)

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        assert self.client is not None
        payload = self.client.get_json("https://stablecoins.llama.fi/stablecoincharts/all")
        return parse_stablecoin_supply(payload, self.availability_lag)


@dataclass
class FearGreedJob(_DailyJob):
    group: str = "sentiment"

    def __post_init__(self) -> None:
        self.dataset = dataset_id("series", "alternative_me", self.name)

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        assert self.client is not None
        payload = self.client.get_json(
            "https://api.alternative.me/fng/", {"limit": 0, "format": "json"}
        )
        return parse_fear_greed(payload, self.availability_lag)


@dataclass
class MacroJob(_DailyJob):
    ticker: str = ""
    start: str = "2015-01-01"
    group: str = "macro"

    def __post_init__(self) -> None:
        self.frequency = None  # markets close on weekends/holidays: irregular by design
        self.dataset = dataset_id("series", "yfinance", self.name)

    def fetch(self, since: pd.Timestamp | None) -> pd.DataFrame:
        import yfinance as yf  # lazy, optional dependency

        start = self.start if since is None else (since - 5 * DAY).strftime("%Y-%m-%d")
        history = yf.Ticker(self.ticker).history(start=start, interval="1d", auto_adjust=False)
        return parse_daily_closes(history, self.name, self.availability_lag)
