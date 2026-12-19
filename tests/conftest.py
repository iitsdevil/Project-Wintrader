from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wintrader.config import AppConfig, load_config
from wintrader.features.inputs import FeatureInputs
from wintrader.store import stamp

ROOT = Path(__file__).resolve().parents[1]
H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)


def make_ohlcv(n: int, seed: int = 0, start: str = "2022-01-01") -> pd.DataFrame:
    """Synthetic 1h random-walk bars: by construction there is NOTHING to predict."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    index = pd.date_range(start, periods=n, freq="h", tz="UTC", name="open_time")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": rng.lognormal(5, 1, n)},
        index=index,
    )


def _stored(index: pd.DatetimeIndex, columns: dict[str, np.ndarray], lag: pd.Timedelta):
    return stamp(pd.DataFrame(columns, index=index), index + lag, "synthetic")


def make_inputs(n: int = 4500, seed: int = 0) -> FeatureInputs:
    """Bars plus every auxiliary dataset the feature groups can read, all pure noise."""
    rng = np.random.default_rng(seed + 100)
    ohlcv = make_ohlcv(n, seed)
    start, end = ohlcv.index[0], ohlcv.index[-1]
    perp = ohlcv.copy()
    perp[["open", "high", "low", "close"]] *= 1 + rng.normal(0, 5e-4, (n, 1))

    def walk(size: int, scale: float, base: float) -> np.ndarray:
        return base * np.exp(np.cumsum(rng.normal(0, scale, size)))

    eight_h = pd.date_range(start, end, freq="8h")
    days = pd.date_range(start.normalize(), end, freq="D")
    sessions = days[days.day_of_week < 5]  # macro markets are closed at weekends
    series = {
        "funding_rate": _stored(eight_h, {"funding_rate": rng.normal(1e-4, 1e-4, len(eight_h))},
                                pd.Timedelta(0)),
        "open_interest": _stored(ohlcv.index, {"oi_contracts": walk(n, 0.01, 1e5),
                                               "oi_value_usd": walk(n, 0.01, 1e9)}, H),
        "long_short_ratio": _stored(ohlcv.index, {"long_short_ratio": walk(n, 0.01, 2.0)}, H),
        "fear_greed": _stored(days, {"fear_greed": rng.uniform(5, 95, len(days))},
                              pd.Timedelta(hours=2)),
        "stablecoin_supply_usd": _stored(
            days, {"stablecoin_supply_usd": walk(len(days), 0.002, 1e11)}, D),
        "active_addresses": _stored(days, {"active_addresses": walk(len(days), 0.05, 5e5)},
                                    pd.Timedelta(hours=60)),
        "hash_rate": _stored(days, {"hash_rate": walk(len(days), 0.03, 8e8)},
                             pd.Timedelta(hours=60)),
    }
    for key, bars in (("taker_flow", ohlcv), ("perp_taker_flow", perp)):
        volume = bars["volume"].to_numpy()
        series[key] = _stored(ohlcv.index, {
            "volume": volume, "quote_volume": volume * bars["close"].to_numpy(),
            "trades": np.round(rng.lognormal(7, 0.5, n)) + 1,
            "taker_buy_base": volume * rng.uniform(0.3, 0.7, n),
            "taker_buy_quote": volume * bars["close"].to_numpy() * 0.5}, H)
    news_share = rng.uniform(0.005, 0.03, len(days))
    series["crypto_news_sample"] = _stored(
        days + pd.Timedelta(hours=15, minutes=45),
        {"news_all": np.full(len(days), 2000.0), "news_crypto": news_share * 2000,
         "news_crypto_tone": rng.normal(-1, 1, len(days)), "news_crypto_share": news_share},
        pd.Timedelta(minutes=30))
    for name in ("sp500", "nasdaq", "dxy", "gold", "us10y", "vix"):
        series[name] = _stored(sessions, {name: walk(len(sessions), 0.01, 100.0)}, D)
    return FeatureInputs(
        ohlcv=ohlcv, base_tf="1h", reference=make_ohlcv(n, seed + 7), perp=perp,
        cross={"BTC/USDT": make_ohlcv(n, seed + 7), "ETH/USDT": make_ohlcv(n, seed + 8)},
        series=series,
    )


@pytest.fixture(scope="session")
def cfg(tmp_path_factory) -> AppConfig:
    base = load_config(ROOT / "configs" / "default.yaml")
    # Run status, alert state and backups of the test run never touch the real ones.
    scratch = tmp_path_factory.mktemp("ops")
    ops = base.ops.model_copy(update={
        "status": scratch / "status.json",
        "backup": base.ops.backup.model_copy(update={"dir": scratch / "backups"})})
    monitoring = base.monitoring.model_copy(update={
        "report": scratch / "monitoring.json",
        "alerts": base.monitoring.alerts.model_copy(update={"state": scratch / "alerts.json"})})
    # Exercise the open-interest and order-flow code paths in tests even where they
    # are off by default, so the leakage tests cover them.
    deriv = base.features.derivatives.model_copy(update={"use_open_interest": True})
    groups = list(dict.fromkeys([*base.features.groups, "orderflow", "news"]))
    return base.model_copy(update={
        "features": base.features.model_copy(update={"derivatives": deriv, "groups": groups}),
        "ops": ops, "monitoring": monitoring,
        "news": base.news.model_copy(update={"store": scratch / "headlines.parquet"}),
        # the audit log of the test run is not the project's audit log
        "evaluation": base.evaluation.model_copy(
            update={"holdout_log": scratch / "holdout_access.log"}),
        # the archived studies are still tested; production keeps them blocked
        "research": base.research.model_copy(
            update={"allow_single_asset_direction_tuning": True}),
        # tests never write to the real experiment store
        "tracking": base.tracking.model_copy(update={"enabled": False}),
    })


@pytest.fixture(scope="session")
def small_cfg(cfg: AppConfig) -> AppConfig:
    """Same pipeline, shrunk so the end-to-end tests run in seconds."""
    return cfg.model_copy(update={
        "targets": cfg.targets.model_copy(update={"horizons": {"1h": 1, "4h": 4}}),
        "cv": cfg.cv.model_copy(update={
            "warmup_bars": 400, "min_train_bars": 1500, "test_bars": 700,
            "max_train_bars": None, "embargo_bars": 4,
        }),
        "model": cfg.model.model_copy(update={
            "lgbm": {**cfg.model.lgbm, "n_estimators": 40, "min_child_samples": 50, "n_jobs": 1},
        }),
        "regime": cfg.regime.model_copy(update={"vol_rank_window": 400}),
    })


@pytest.fixture(scope="session")
def ohlcv() -> pd.DataFrame:
    return make_ohlcv(4500)


@pytest.fixture(scope="session")
def inputs() -> FeatureInputs:
    return make_inputs(4500)
