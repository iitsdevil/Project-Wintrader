"""Dashboard: data frames, figures, and a headless run of the Streamlit page."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from tests.conftest import make_ohlcv
from wintrader import registry
from wintrader.dashboard import charts, data
from wintrader.models.gbm import HorizonModel
from wintrader.monitor.drift import build_reference
from wintrader.monitor.live import log_prediction
from wintrader.store import ParquetStore, stamp
from wintrader.store.base import dataset_id

SYMBOL = "RND/USDT"
H1 = pd.Timedelta(hours=1)
APP = Path(data.__file__).with_name("app.py")
VALIDATION = {"acc": 0.51, "brier": 0.2499, "ece": 0.01, "coverage": 0.8,
              "coverage_nominal": 0.8, "strategy_sharpe": 0.3}


def _tiny_bundle(cfg, horizon: str, failures: list[str]) -> registry.ModelBundle:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(600, 3)), columns=["f1", "f2", "f3"])
    ret = pd.Series(rng.normal(0, 0.01, 600))
    y = pd.DataFrame({"ret": ret, "up": (ret > 0).astype(float), "vol": np.abs(ret) + 0.005})
    model_cfg = cfg.model.model_copy(update={
        "lgbm": {**cfg.model.lgbm, "n_estimators": 10, "min_child_samples": 20, "n_jobs": 1}})
    model = HorizonModel(model_cfg, cfg.targets.quantiles).fit(
        x.iloc[:400], y.iloc[:400], x.iloc[400:], y.iloc[400:])
    return registry.ModelBundle(
        symbol=SYMBOL, horizon=horizon, h=cfg.targets.horizons[horizon], model=model,
        features=list(x.columns), feature_set_hash="abc", data_version="v", trained_at="t",
        train_end="t", base_p_up=0.5,
        reference=build_reference(x, model.direction.predict(x.iloc[400:]), 5, 100, 0),
        validation=VALIDATION, gate_failures=failures)


@pytest.fixture(scope="module")
def deployed(cfg, tmp_path_factory):
    """Synthetic deployment: price bars, an approved 1h model, a rejected 4h model and
    their logged forecasts over a 'live' period."""
    out = tmp_path_factory.mktemp("dash")
    c = cfg.model_copy(update={
        "data": cfg.data.model_copy(update={"symbols": [SYMBOL], "data_dir": out / "data"}),
        "evaluation": cfg.evaluation.model_copy(update={
            "holdout_start": "2022-02-01", "holdout_end": "2022-03-01",
            "holdout_log": out / "holdout.log"}),
        "tracking": cfg.tracking.model_copy(update={
            "uri": f"sqlite:///{(out / 'mlflow.db').as_posix()}", "artifacts": out / "art"}),
        "research": cfg.research.model_copy(update={"results_dir": out / "results"}),
        "backtest": cfg.backtest.model_copy(update={"report": out / "results" / "report.html"}),
        "production": cfg.production.model_copy(update={"horizons": ["1h", "4h", "1d"]}),
        "monitoring": cfg.monitoring.model_copy(update={
            "report": out / "monitoring.json", "min_effective_samples": 20}),
    })
    store = ParquetStore(c.data.data_dir)
    ohlcv = make_ohlcv(2501)  # 2022-01-01 00:00 .. 2022-04-15 04:00
    store.upsert(dataset_id("ohlcv", c.data.exchange, "1h", SYMBOL),
                 stamp(ohlcv, ohlcv.index + H1, c.data.exchange))
    rng = np.random.default_rng(1)
    for horizon, failures in (("1h", []), ("4h", ["Brier is not better than the base rate"])):
        bundle = _tiny_bundle(c, horizon, failures)
        version = registry.register(c, bundle)
        role = registry.set_role(c, SYMBOL, horizon, version, bundle.approved)
        step = c.targets.horizons[horizon]
        for t in ohlcv.index[-600 + 599 % step::step]:  # ends on the newest bar
            log_prediction(store, SYMBOL, horizon, role, t, t + H1, {
                "p_up": float(rng.uniform(0.42, 0.58)), "q10": -0.02, "q50": 0.001, "q90": 0.03,
                "vol": 0.015, "base_p_up": 0.5, "regime": "mid_vol/range", "confidence": "low",
                "model_version": version, "approved": bundle.approved,
                "top_features": json.dumps([
                    {"feature": "f1", "contribution": 0.12, "value": 1.0},
                    {"feature": "f2", "contribution": -0.05, "value": -0.3}])})
    results = Path(c.research.results_dir)
    results.mkdir(parents=True)
    pd.DataFrame({"symbol": SYMBOL, "horizon": "1h", "feature": ["f1", "f2"],
                  "gain_share": [0.6, 0.4], "top_share": [1.0, 0.5]}).to_csv(
        results / "backtest_importance.csv", index=False)
    pd.DataFrame([{"symbol": SYMBOL, "horizon": "1h", "primary": True, "cagr": -0.1,
                   "sharpe": -0.4, "sortino": -0.5, "max_drawdown": -0.3, "win_rate": 0.45,
                   "sharpe_buy_hold": 0.6, "best_baseline_sharpe": 0.7, "dsr": 0.01,
                   "beats_buy_hold": False, "beats_all_baselines": False}]).to_csv(
        results / "backtest_strategies.csv", index=False)
    Path(c.backtest.report).write_text("<html><body>BACKTEST-REPORT-BODY</body></html>",
                                       encoding="utf-8")
    c.monitoring.report.write_text(json.dumps({
        "generated": "2022-04-15T05:00:00+00:00",
        "feeds": {"feeds": 3, "stale_or_failed": {"series/x": "stale: last value 80h old"}},
        "models": [{"symbol": SYMBOL, "horizon": "1h", "alerts": ["40% of features drifted"],
                    "feature_drift": {"drifted_share": 0.4, "median_psi": 0.2,
                                      "worst": [{"feature": "f1", "psi": 0.9, "ks": 0.4}]}}],
    }), encoding="utf-8")
    config_path = out / "config.yaml"
    config_path.write_text(yaml.safe_dump(c.model_dump(mode="json")), encoding="utf-8")
    return {"cfg": c, "store": store, "ohlcv": ohlcv, "config": config_path}


def test_higher_timeframe_bars_are_complete_bars_only(deployed):
    c, store, ohlcv = deployed["cfg"], deployed["store"], deployed["ohlcv"]
    four = data.load_bars(c, store, SYMBOL, "4h")
    last_close = ohlcv.index[-1] + H1  # 2022-04-15 05:00: the 04:00-08:00 bar is forming
    assert four.index[-1] + pd.Timedelta(hours=4) <= last_close
    assert four.index[-1] == pd.Timestamp("2022-04-15 00:00", tz="UTC")
    first = ohlcv.loc[four.index[0]: four.index[0] + pd.Timedelta(hours=3)]
    assert four["high"].iloc[0] == first["high"].max()
    assert four["close"].iloc[0] == first["close"].iloc[-1]
    assert data.DISPLAY_PURPOSE in c.evaluation.holdout_log.read_text(encoding="utf-8")


def test_current_forecasts_turn_quantiles_into_a_price_band(deployed):
    c, store, ohlcv = deployed["cfg"], deployed["store"], deployed["ohlcv"]
    now = ohlcv.index[-1] + H1 + pd.Timedelta(minutes=10)
    fc = data.current_forecasts(c, store, {SYMBOL: ohlcv["close"]}, now).set_index("horizon")
    one = fc.loc["1h"]
    assert one["status"] == "ok" and one["approved"] and not one["stale"]
    assert one["price"] == ohlcv["close"].iloc[-1]
    assert one["price_q10"] == pytest.approx(one["price"] * np.exp(-0.02))
    assert one["price_q10"] < one["price_q50"] < one["price_q90"]
    assert one["as_of"] == ohlcv.index[-1] + H1 and one["target_time"] == one["as_of"] + H1
    assert not fc.loc["4h", "approved"] and fc.loc["4h", "role"] == registry.CANDIDATE
    assert fc.loc["1d", "status"] == "no model registered"
    later = data.current_forecasts(c, store, {SYMBOL: ohlcv["close"]},
                                   now + pd.Timedelta(hours=3)).set_index("horizon")
    assert later.loc["1h", "stale"] and not later.loc["4h", "stale"]


def test_forecast_cone_only_points_forward(deployed):
    c, store, ohlcv = deployed["cfg"], deployed["store"], deployed["ohlcv"]
    now = ohlcv.index[-1] + H1 + pd.Timedelta(minutes=10)
    fc = data.current_forecasts(c, store, {SYMBOL: ohlcv["close"]}, now)
    cone = data.forecast_cone(fc, c, now)
    assert cone["horizon"].tolist() == ["now", "1h", "4h"]
    assert cone["time"].is_monotonic_increasing and (cone["time"].iloc[1:] > now).all()
    assert cone.iloc[0][["lo", "mid", "hi"]].nunique() == 1  # anchored at the last price
    assert (cone["lo"] <= cone["mid"]).all() and (cone["mid"] <= cone["hi"]).all()
    # two hours later the 1h target has passed: it must drop out of the cone
    assert data.forecast_cone(fc, c, now + pd.Timedelta(hours=2))["horizon"].tolist() == [
        "now", "4h"]
    assert data.forecast_cone(fc, c, now + pd.Timedelta(days=30)).empty
    fig = charts.candles_with_cone(ohlcv.tail(100), cone, H1, "t")
    assert [t.name for t in fig.data] == ["Price", "q90", "q10", "Median forecast (q50)"]


def test_indicator_panels_use_past_bars_only(deployed):
    c, ohlcv = deployed["cfg"], deployed["ohlcv"]
    full = data.indicator_panel(ohlcv, c)
    assert set(full.columns) == {"rsi", "macd_hist", "atr_pct", "ema_gap"}
    assert full["rsi"].dropna().between(0, 100).all()
    for k in (500, 1500):
        pd.testing.assert_frame_equal(data.indicator_panel(ohlcv.iloc[:k], c), full.iloc[:k])
    fig = charts.indicator_figure({"1h": full.tail(50), "4h": full.tail(50)},
                                  {"1h": H1, "4h": pd.Timedelta(hours=4)})
    assert len(fig.data) == 8


def test_regime_status_and_live_table(deployed):
    c, store, ohlcv = deployed["cfg"], deployed["store"], deployed["ohlcv"]
    regime = data.regime_status(c, ohlcv["close"])
    assert regime["market"] in {"bull", "bear", "sideways", "unknown"}
    assert regime["volatility"] in {"low", "mid", "high"} and 0 < regime["vol_rank"] <= 1
    w = c.backtest.market_regime.window
    assert regime["trailing_return"] == pytest.approx(
        ohlcv["close"].iloc[-1] / ohlcv["close"].iloc[-1 - w] - 1)
    live = data.live_vs_backtest(c, store, {SYMBOL: ohlcv["close"]}).set_index("horizon")
    assert live.loc["1h", "live_n"] == 599  # the newest forecast has no outcome yet
    assert live.loc["1h", "enough_live_data"] and live.loc["4h", "enough_live_data"]
    assert live.loc["1h", "backtest_brier"] == VALIDATION["brier"]
    assert 0.2 < live.loc["1h", "live_brier"] < 0.3 and "paper_return" in live.columns
    assert not live.loc["4h", "approved"]


def _texts(at: AppTest) -> str:
    parts = [e.value for group in (at.warning, at.error, at.info, at.success, at.caption,
                                   at.markdown, at.subheader) for e in group]
    return "\n".join(str(p) for p in parts)


def test_the_page_runs_and_labels_everything_as_forecasts_not_advice(deployed, monkeypatch):
    monkeypatch.setenv("WINTRADER_CONFIG", str(deployed["config"]))
    monkeypatch.delenv("WINTRADER_MLFLOW_URI", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    text = _texts(at)
    assert "Probabilistic forecasts, not advice." in at.warning[0].value
    assert text.count(data.DISCLAIMER) >= 2  # banner at the top and footer
    assert "passed the forecast-quality gates" in text, [e.value for e in at.error]
    assert "FAILED the forecast-quality gates" in text  # the rejected 4h model is marked
    assert "no model registered" in text  # 1d
    assert "0 of 1 primary configurations beat every baseline after costs" in text
    assert "1 data feed(s) stale or failing" in text and "40% of features drifted" in text
    assert [t.label for t in at.tabs] == ["Forecasts", "Chart", "Indicators & regime",
                                          "Live vs backtest", "Features", "Backtest report",
                                          "Risk sizing"]
    # the risk tab sizes from the approved 1h model and is labelled as an aid, not a signal
    assert "Suggested stop distance" in text and "account risk" in text
    assert any("not a trade signal" in i.value for i in at.info)
    assert at.sidebar.selectbox[0].options == [SYMBOL]


def test_the_page_survives_an_empty_deployment(deployed, tmp_path, monkeypatch):
    c = deployed["cfg"]
    empty = c.model_copy(update={
        "data": c.data.model_copy(update={"data_dir": tmp_path / "data"}),
        "tracking": c.tracking.model_copy(update={
            "uri": f"sqlite:///{(tmp_path / 'm.db').as_posix()}", "artifacts": tmp_path / "a"}),
        "research": c.research.model_copy(update={"results_dir": tmp_path / "results"}),
        "backtest": c.backtest.model_copy(update={"report": tmp_path / "r.html"}),
        "monitoring": c.monitoring.model_copy(update={"report": tmp_path / "mon.json"}),
    })
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(empty.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setenv("WINTRADER_CONFIG", str(path))
    monkeypatch.delenv("WINTRADER_MLFLOW_URI", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    text = _texts(at)
    assert "not advice" in at.warning[0].value
    assert "No backtest report yet" in text and "No monitoring report yet" in text


# ----------------------------------------------------------------------- new web site


def test_the_site_explains_every_timeframe_in_plain_words(deployed, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from wintrader.serve.api import create_app
    from wintrader.web import summary

    c, store, ohlcv = deployed["cfg"], deployed["store"], deployed["ohlcv"]
    # its own run-status file: no forecast cycle has run for this deployment
    c = c.model_copy(update={"ops": c.ops.model_copy(update={"status": tmp_path / "s.json"})})
    client = TestClient(create_app(c, store))
    page = client.get("/")
    assert page.status_code == 200 and "Will the price go up or down?" in page.text
    assert "not financial advice" in page.text
    for asset in ("/static/app.js", "/static/app.css"):
        assert client.get(asset).status_code == 200
    assert client.get("/api/coins").json() == [
        {"symbol": SYMBOL, "pair": "RNDUSDT", "name": "RND"}]

    from wintrader import ledger

    ledger.record_outcomes(c, store, SYMBOL, ohlcv["close"])  # as every cycle does
    body = client.get("/api/overview/RND-USDT").json()
    assert body["pair"] == "RNDUSDT" and body["disclaimer"] == data.DISCLAIMER
    assert body["forecasts_running"] is False  # no scheduler in this test
    cards = {h["horizon"]: h for h in body["horizons"]}
    assert set(cards) == {"1h", "4h", "1d"}
    one = cards["1h"]
    assert one["available"] and one["label"] == "Next 1 hour" and one["approved"]
    assert one["p_up"] + one["p_down"] == pytest.approx(1.0)
    assert one["direction"] in {"up", "down", "flat"} and one["headline"]
    assert one["range_low"] < one["range_mid"] < one["range_high"]
    assert one["price_at_forecast"] == ohlcv["close"].iloc[-1]
    assert [d["text"] for d in one["drivers"]] == ["f1", "f2"]  # unknown names read as-is
    assert [d["pushes"] for d in one["drivers"]] == ["up", "down"]
    track = one["track_record"]
    assert track["resolved"] > 0 and 0 <= track["right"] <= track["resolved"]
    four = cards["4h"]
    assert four["available"] and not four["approved"]  # shown, marked experimental
    assert cards["1d"]["available"] is False and cards["1d"]["reason"] == "no model registered"
    assert client.get("/api/overview/NOPE-USDT").status_code == 404

    calls = []

    class Reply:
        def raise_for_status(self):
            return None

        def json(self):
            return [[1700000000000, "1.0", "2.0", "0.5", "1.5", "10", 0, "0", 0, "0", "0", "0"]]

    def fake_get(url, params, timeout):
        calls.append(params)
        return Reply()

    monkeypatch.setattr(summary.requests, "get", fake_get)
    summary._cache.clear()
    got = client.get("/api/candles/RND-USDT?interval=15m&limit=50").json()
    assert got == [{"time": 1700000000, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5,
                    "volume": 10.0}]
    assert calls == [{"symbol": "RNDUSDT", "interval": "15m", "limit": 50}]
    client.get("/api/candles/RND-USDT?interval=15m&limit=50")
    assert len(calls) == 1  # served from the short cache
    assert client.get("/api/candles/RND-USDT?interval=7m").status_code == 422

    def down(url, params, timeout):
        raise summary.requests.ConnectionError("no route")

    monkeypatch.setattr(summary.requests, "get", down)
    summary._cache.clear()
    assert client.get("/api/candles/RND-USDT?interval=1h").status_code == 502
