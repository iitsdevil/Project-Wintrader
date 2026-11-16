"""Ingestion: build the job list from config and run it against a store."""

from __future__ import annotations

import logging

import pandas as pd

from wintrader.config import AppConfig
from wintrader.data.ohlcv import timeframe_to_timedelta
from wintrader.ingest.base import HttpClient, Job
from wintrader.ingest.daily import BlockchainChartJob, FearGreedJob, MacroJob, StablecoinSupplyJob
from wintrader.ingest.exchange import (
    FundingRateJob,
    LongShortRatioJob,
    OhlcvJob,
    OpenInterestJob,
    TakerFlowJob,
)
from wintrader.ingest.runner import JobResult, run_job, run_jobs

log = logging.getLogger(__name__)

__all__ = ["Job", "JobResult", "build_jobs", "run_job", "run_jobs"]


def build_jobs(cfg: AppConfig, symbols: list[str] | None = None) -> list[Job]:
    """Every configured feed as a flat list of jobs.

    To add a source (Reddit/news sentiment, a paid on-chain API, ...): implement the
    ``Job`` protocol and append an instance here. Nothing else needs to change.
    """
    ing, http = cfg.ingest, cfg.ingest.http
    start = pd.Timestamp(cfg.data.start, tz="UTC")
    wanted = list(symbols or cfg.data.symbols)
    if cfg.data.reference_symbol and cfg.data.reference_symbol not in wanted:
        wanted.append(cfg.data.reference_symbol)
    client = HttpClient(http)
    td = timeframe_to_timedelta  # durations use the same "<n><m|h|d|w>" syntax as timeframes
    jobs: list[Job] = []

    price_only = [s for s in cfg.data.cross_symbols if s not in wanted]
    for exchange_id in ing.ohlcv.exchanges:
        for symbol in wanted + price_only:
            for tf in ing.ohlcv.timeframes:
                jobs.append(OhlcvJob(
                    exchange_id, symbol, symbol, start, http,
                    stale_after=timeframe_to_timedelta(tf) * ing.ohlcv.stale_after_bars,
                    timeframe=tf,
                ))

    d = ing.derivatives
    if d.enabled:
        for symbol in wanted:
            perp = d.symbol_template.format(symbol=symbol)
            common = (d.exchange, perp, symbol, start, http)
            for tf in d.perp_ohlcv_timeframes:
                jobs.append(OhlcvJob(
                    *common, stale_after=timeframe_to_timedelta(tf) * ing.ohlcv.stale_after_bars,
                    timeframe=tf,
                ))
            jobs.append(FundingRateJob(*common, stale_after=td(d.stale_after),
                                       interval=d.funding_interval))
            jobs.append(OpenInterestJob(*common, stale_after=td(d.stale_after), period=d.period))
            jobs.append(LongShortRatioJob(*common, stale_after=td(d.stale_after), period=d.period))

    tk = ing.taker_flow
    if tk.enabled:
        stale = timeframe_to_timedelta(tk.timeframe) * ing.ohlcv.stale_after_bars
        for symbol in wanted:
            for exchange_id, endpoint in tk.endpoints.items():
                on_perp = exchange_id == d.exchange
                if on_perp and not d.enabled:
                    continue
                market = d.symbol_template.format(symbol=symbol) if on_perp else symbol
                jobs.append(TakerFlowJob(exchange_id, market, symbol, start, http, stale,
                                         timeframe=tk.timeframe, endpoint=endpoint))

    o = ing.onchain
    for name, chart in o.blockchain_info_charts.items():
        jobs.append(BlockchainChartJob(
            name, td(o.blockchain_info_lag), td(o.stale_after), client, chart=chart,
        ))
    if o.stablecoin_supply:
        jobs.append(StablecoinSupplyJob(
            "stablecoin_supply_usd", td(o.stablecoin_lag), td(o.stale_after), client,
        ))

    s = ing.sentiment
    if s.fear_greed:
        jobs.append(FearGreedJob("fear_greed", td(s.fear_greed_lag), td(s.stale_after), client))

    m = ing.macro
    for name, ticker in m.tickers.items():
        jobs.append(MacroJob(name, td(m.availability_lag), td(m.stale_after), ticker=ticker,
                             start=m.start))
    return jobs
