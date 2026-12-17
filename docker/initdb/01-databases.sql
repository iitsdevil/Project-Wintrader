-- Runs once, when the database volume is first created.
-- "wintrader" (the default database) is reserved for the TimescaleDB market-data
-- backend (sql/timescale_schema.sql, not wired in yet). MLflow gets its own database.
CREATE DATABASE mlflow;
