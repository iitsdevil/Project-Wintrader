-- TimescaleDB schema mirroring the storage contract in src/wintrader/store/base.py.
-- Not yet wired in: the Parquet backend is used until a PostgreSQL instance exists.
-- All timestamps are UTC (timestamptz).

CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS ohlcv (
    event_time      timestamptz NOT NULL,   -- bar open
    available_time  timestamptz NOT NULL,   -- bar close; join on THIS
    exchange        text        NOT NULL,
    symbol          text        NOT NULL,
    timeframe       text        NOT NULL,
    open            double precision NOT NULL,
    high            double precision NOT NULL,
    low             double precision NOT NULL,
    close           double precision NOT NULL,
    volume          double precision NOT NULL,
    source          text        NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (exchange, symbol, timeframe, event_time),
    CHECK (available_time >= event_time)
);
SELECT create_hypertable('ohlcv', 'event_time', if_not_exists => TRUE);

-- Everything that is not a price bar, in long format.
CREATE TABLE IF NOT EXISTS series (
    event_time      timestamptz NOT NULL,
    available_time  timestamptz NOT NULL,
    source          text        NOT NULL,   -- binanceusdm, blockchain_info, yfinance, ...
    entity          text        NOT NULL,   -- BTC-USDT, BTC, GLOBAL
    name            text        NOT NULL,   -- funding_rate, oi_value_usd, fear_greed, ...
    value           double precision NOT NULL,
    ingested_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source, entity, name, event_time),
    CHECK (available_time >= event_time)
);
SELECT create_hypertable('series', 'event_time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS series_available_idx ON series (source, entity, name, available_time);

-- Immutable history: inserts must use
--   INSERT ... ON CONFLICT DO NOTHING
-- so that a provider's later revision never rewrites a past row.
