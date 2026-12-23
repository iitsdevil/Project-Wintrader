"""Weekly live report: metrics from the ledger, backtest band, flags, delivery."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_ohlcv
from wintrader import ledger
from wintrader.evaluation.engine import naive_vol
from wintrader.monitor import alerts, live_report
from wintrader.monitor.live import prediction_dataset
from wintrader.store import ParquetStore
from wintrader.store.base import dataset_id, stamp

SYMBOL, H1 = "RND/USDT", pd.Timedelta(hours=1)
VALIDATION = {"brier": 0.2400, "coverage": 0.80, "vol_rmse": 0.004, "vol_rmse_naive": 0.005}


def _forecasts(bars: pd.DataFrame, rows: slice, skill: float, width: float = 0.013,
               vol_scale: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Forecast rows for the given bars. ``skill`` > 0 leans P(up) towards what happens
    next (an oracle, only to build a test fixture); ``width`` is the half-width of the
    q10-q90 band; ``vol_scale`` distorts the volatility forecast."""
    rng = np.random.default_rng(seed)
    log_c = np.log(bars["close"])
    nxt = (log_c.shift(-1) - log_c).iloc[rows]
    idx = nxt.index
    p = 0.5 + skill * np.sign(nxt.fillna(0.0)) + rng.normal(0, 0.02, len(idx))
    return pd.DataFrame({
        "p_up": np.clip(p, 0.01, 0.99), "q10": -width, "q50": 0.0, "q90": width,
        "vol": 0.01 * vol_scale, "base_p_up": 0.5, "regime": "mid_vol/range",
        "confidence": "low", "model_version": 3, "approved": True, "inputs_hash": "h",
        "top_features": "[]"}, index=idx)


@pytest.fixture()
def world(cfg, tmp_path, monkeypatch):
    c = cfg.model_copy(update={
        "data": cfg.data.model_copy(update={"symbols": [SYMBOL], "data_dir": tmp_path / "data"}),
        "production": cfg.production.model_copy(update={"horizons": ["1h"]}),
        "evaluation": cfg.evaluation.model_copy(update={
            "holdout_start": "2022-02-01", "holdout_end": "2022-02-10",
            "holdout_log": tmp_path / "holdout.log"}),
        "monitoring": cfg.monitoring.model_copy(update={
            "live_report": cfg.monitoring.live_report.model_copy(update={"dir": tmp_path / "live"}),
            "alerts": cfg.monitoring.alerts.model_copy(update={"state": tmp_path / "al.json"})}),
    })
    bars = make_ohlcv(2400)  # 2022-01-01 .. 2022-04-10; live from bar 960 (2022-02-10)
    store = ParquetStore(c.data.data_dir)
    store.upsert(dataset_id("ohlcv", c.data.exchange, "1h", SYMBOL),
                 stamp(bars, bars.index + H1, c.data.exchange))
    bundle = SimpleNamespace(h=1, version=3, validation=VALIDATION)
    monkeypatch.setattr(live_report.registry, "load", lambda cfg, s, h, role: bundle)
    backtest = _forecasts(bars, slice(0, 740), skill=0.10, seed=1)  # before the holdout
    log_c = np.log(bars["close"])
    backtest = backtest.assign(
        y_ret=(log_c.shift(-1) - log_c).reindex(backtest.index),
        y_vol=(log_c.diff().abs().shift(-1)).reindex(backtest.index),
        naive_vol=naive_vol(bars["close"], 1, c).reindex(backtest.index))
    backtest["y_up"] = (backtest["y_ret"] > 0).astype(float)
    monkeypatch.setattr(live_report, "backtest_frame", lambda cfg, s, h, close: backtest)
    sent: list[str] = []
    monkeypatch.setattr(alerts, "_deliver", lambda text, timeout: sent.append(text) or [])

    def go_live(rows: slice, **kw) -> pd.Timestamp:
        frame = _forecasts(bars, rows, **kw)
        store.upsert(prediction_dataset(SYMBOL, "1h", "champion"),
                     stamp(frame, frame.index + H1, "champion"))
        ledger.record_outcomes(c, store, SYMBOL, bars["close"])
        return bars.index[-1] + H1

    return SimpleNamespace(cfg=c, store=store, bars=bars, go_live=go_live, sent=sent)


def test_window_band_is_the_spread_of_the_metric_over_same_length_windows():
    frame = pd.DataFrame({"v": np.r_[np.zeros(500), np.ones(500)]})

    def mean(f):
        return float(f["v"].mean())

    lo, hi = live_report.window_band(frame, 100, mean, (0.025, 0.975), 20)
    assert lo == 0.0 and hi == 1.0  # windows wholly inside either half exist
    wide = live_report.window_band(frame, 200, mean, (0.25, 0.75), 20)
    assert 0.0 <= wide[0] < 0.5 < wide[1] <= 1.0
    # a live sample longer than a fifth of the backtest gets no band: the windows
    # would nearly all overlap and look far more certain than they are
    assert live_report.window_band(frame, 250, mean, (0.025, 0.975), 20) is None
    assert live_report.window_band(frame, 250, mean, (0.025, 0.975), 20, min_multiple=4)
    assert live_report.window_band(frame, 100, mean, (0.025, 0.975), 2000) is None
    assert live_report.window_band(frame.iloc[:50], 100, mean, (0.025, 0.975), 20) is None


def test_a_model_that_behaves_like_its_backtest_is_not_flagged(world):
    now = world.go_live(slice(1000, 1140), skill=0.10, seed=2)
    report = live_report.build(world.cfg, world.store, now)
    (m,) = report["models"]
    assert (m["forecasts"], m["resolved"], m["enough"]) == (140, 140, True)
    assert set(m["band"]) == {"brier", "coverage", "vol_ratio"}
    assert m["band"]["brier"][0] <= m["live"]["brier"] <= m["band"]["brier"][1]
    assert m["flags"] == [] and report["flagged"] == []
    assert len(m["reliability"]) == world.cfg.monitoring.live_report.bins
    assert m["live"]["brier"] < m["live"]["brier_base"]  # the fixture's forecasts have skill


def test_a_model_that_breaks_live_is_flagged_on_every_metric(world):
    now = world.go_live(slice(1000, 1140), skill=-0.25, width=0.001, vol_scale=6.0, seed=3)
    report = live_report.build(world.cfg, world.store, now)
    (m,) = report["models"]
    flags = " | ".join(m["flags"])
    assert "Brier" in flags and "coverage" in flags and "volatility error" in flags
    assert report["flagged"] == [f"{SYMBOL} 1h"]
    lines = live_report.summary_lines(report)
    assert "FLAGGED" in lines[0] and sum(line.startswith("  FLAG:") for line in lines) == 3


def test_a_small_sample_is_never_flagged_however_bad_it_looks(world):
    now = world.go_live(slice(1000, 1020), skill=-0.4, width=0.0001, vol_scale=9.0)
    report = live_report.build(world.cfg, world.store, now)
    (m,) = report["models"]
    assert m["resolved"] == 20 and not m["enough"]
    assert m["flags"] == [] and m["band"] == {} and m["reliability"] == []
    assert "too few to judge" in live_report.summary_lines(report)[0]


def test_only_forecasts_with_a_recorded_outcome_count(world):
    world.go_live(slice(2300, 2400), skill=0.1)  # the newest bar has no outcome yet
    report = live_report.build(world.cfg, world.store, world.bars.index[-1] + H1)
    (m,) = report["models"]
    assert m["forecasts"] == 100 and m["resolved"] == 99 and m["forecasts_7d"] == 100


def test_the_report_is_saved_and_sent(world, monkeypatch):
    now = world.go_live(slice(1000, 1140), skill=-0.25, width=0.001, vol_scale=6.0)
    monkeypatch.setenv("WINTRADER_TELEGRAM_TOKEN", "SECRET-TOKEN")
    monkeypatch.setenv("WINTRADER_TELEGRAM_CHAT_ID", "42")
    monkeypatch.delenv("WINTRADER_DISCORD_WEBHOOK", raising=False)
    posted = []

    class Ok:
        def raise_for_status(self):
            return None

    def post(url, data=None, files=None, timeout=None, json=None):
        posted.append({"url": url, "data": data, "files": files})
        return Ok()

    monkeypatch.setattr(alerts.requests, "post", post)
    report = live_report.run(world.cfg, world.store, now)
    out = world.cfg.monitoring.live_report.dir
    page = (out / "latest.html").read_text(encoding="utf-8")
    assert (out / f"live_report_{now:%Y-%m-%d}.html").read_text(encoding="utf-8") == page
    assert (out / "latest.json").exists() and report["path"].endswith(".html")
    for text in ("Wintrader live report", "1 model(s) flagged", "Backtest band", 'id="chart-data"',
                 "live calibration", "not advice", "final-test holdout"):
        assert text in page, text
    # the summary went out as an alert and the HTML file as a document
    assert any("weekly live report: 1 model(s) FLAGGED" in t for t in world.sent)
    (doc,) = posted
    assert doc["url"].endswith("/sendDocument") and doc["data"]["chat_id"] == "42"
    name, payload, mime = doc["files"]["document"]
    assert name.endswith(".html") and payload == page.encode("utf-8") and mime == "text/html"

    def down(url, **kw):
        raise alerts.requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(alerts.requests, "post", down)
    assert alerts.send_document(world.cfg.monitoring.alerts, out / "latest.html", "x") == []
