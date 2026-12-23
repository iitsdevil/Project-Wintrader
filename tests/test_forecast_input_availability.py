"""Live missing-input guard. All candles, fits and stores here are synthetic."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_ohlcv
from wintrader import registry
from wintrader.dashboard import data
from wintrader.data.ohlcv import clean_ohlcv
from wintrader.features.inputs import FeatureInputs
from wintrader.features.registry import FeatureSpec
from wintrader.models.gbm import HorizonModel
from wintrader.monitor.live import read_predictions
from wintrader.serve import service
from wintrader.serve.api import create_app
from wintrader.store import ParquetStore
from wintrader.store.base import dataset_id, stamp

SYMBOL, HTF = "JUP/USDT", "htf4h_ret_1"


def _toy_bundle(cfg, names):
    # Distinct and strong missing branch; taking it would confidently say "up".
    rng = np.random.default_rng(44)
    x = pd.DataFrame({name: rng.normal(size=240) for name in names})
    x.iloc[:120, 0] = np.nan
    x.iloc[120:, 0] = rng.normal(size=120)
    y = pd.DataFrame({
        "up": np.r_[np.ones(116), np.zeros(4), np.ones(4), np.zeros(116)],
        "ret": rng.normal(0, .01, len(x)) + x.iloc[:, 0].isna() * .01,
        "vol": np.where(x.iloc[:, 0].isna(), .02, .01),
    })
    c = cfg.model.model_copy(update={"lgbm": {
        **cfg.model.lgbm, "n_estimators": 25, "n_jobs": 1, "verbosity": -1,
        "learning_rate": .3, "min_child_samples": 5,
    }})
    train = np.r_[0:90, 120:210]
    cal = np.r_[90:120, 210:240]
    model = HorizonModel(c, cfg.targets.quantiles).fit(
        x.iloc[train], y.iloc[train], x.iloc[cal], y.iloc[cal],
    )
    return registry.ModelBundle(
        symbol=SYMBOL, horizon="4h", h=4, model=model, features=names,
        feature_set_hash="fixture", data_version="synthetic", trained_at="fixture",
        train_end="fixture", base_p_up=.5, reference=None, validation={}, version=1,
    )


def _setup(cfg, monkeypatch, tmp_path, bundles):
    mtf = cfg.features.multi_timeframe.model_copy(update={
        "timeframes": ["4h"], "groups": ["returns"], "max_window": {"4h": 200},
    })
    cfg = cfg.model_copy(update={
        "features": cfg.features.model_copy(update={
            "groups": ["returns"], "multi_timeframe": mtf,
        }),
        "data": cfg.data.model_copy(update={"symbols": [SYMBOL]}),
        "production": cfg.production.model_copy(update={"horizons": ["1h", "4h"]}),
    })
    raw = make_ohlcv(30, start="2024-01-01")
    state = {"rows": 16, "gap": None, "now": 16}

    def inputs(*_):
        bars = raw.iloc[:state["rows"]]
        if state.get("missing"):
            raise FileNotFoundError("synthetic missing primary")
        if state["gap"] is not None:
            bars = bars.drop(raw.index[state["gap"]])
        return FeatureInputs(clean_ohlcv(bars, "1h"), "1h")

    def load(_cfg, _sym, horizon, role=registry.CHAMPION):
        return bundles.get((horizon, role))

    def versions(_cfg, _sym, horizon):
        return {role: 1 if (horizon, role) in bundles else None for role in service.ROLES}
    monkeypatch.setattr(service, "forecast_time", lambda: raw.index[state["now"]])
    monkeypatch.setattr(service, "load_feature_inputs", inputs)
    monkeypatch.setattr(registry, "load", load)
    monkeypatch.setattr(registry, "alias_versions", versions)
    monkeypatch.setattr(registry, "version_tags", lambda *args: {})
    return cfg, ParquetStore(tmp_path / "store"), raw, state


def test_real_missing_branch_is_blocked_before_scoring_while_other_bundles_continue(
    small_cfg, tmp_path, monkeypatch,
):
    affected = _toy_bundle(small_cfg, [HTF])
    healthy = _toy_bundle(small_cfg, ["ret_1"])
    missing = pd.DataFrame({HTF: [np.nan]})
    assert affected.model.used_input_mask().tolist() == [True]
    assert affected.predict(missing)["p_up"].iloc[0] > .8
    bundles = {
        ("4h", registry.CHAMPION): affected, ("4h", registry.PREVIOUS): healthy,
        ("1h", registry.CHAMPION): healthy,
    }
    cfg, store, raw, state = _setup(small_cfg, monkeypatch, tmp_path, bundles)
    assert len(service.predict_symbol(cfg, store, SYMBOL)) == 3
    assert service.latest_prediction(cfg, store, SYMBOL, "4h")[0] is not None

    calls = []
    real_predict = affected.predict

    def spy(*args):
        calls.append(True)
        return real_predict(*args)

    monkeypatch.setattr(affected, "predict", spy)
    state.update(rows=20, now=20, gap=17)
    out = service.predict_symbol(cfg, store, SYMBOL)
    assert {(row["horizon"], row["role"]) for row in out} == {
        ("4h", registry.PREVIOUS), ("1h", registry.CHAMPION),
    }
    assert calls == []
    previous = read_predictions(store, SYMBOL, "4h", registry.CHAMPION)
    assert len(previous) == 1 and previous.index[0] == raw.index[15]

    client = TestClient(create_app(cfg, store))
    no = client.get("/predict/JUPUSDT?horizon=4h")
    assert no.status_code == 503 and "4h candle is incomplete" in no.json()["detail"]["error"]
    assert client.get("/predict/JUPUSDT?horizon=1h").status_code == 200
    assert client.get("/risk/JUPUSDT?horizon=4h&account=100").status_code == 409
    display = data.current_forecasts(cfg, store, {SYMBOL: raw["close"]}, raw.index[20])
    rejected = display.loc[display["horizon"].eq("4h")].iloc[0]
    assert "4h candle is incomplete" in rejected["status"] and pd.isna(rejected["p_up"])
    stored = raw.iloc[:20].drop(raw.index[17])
    store.upsert(dataset_id("ohlcv", cfg.data.exchange, "1h", SYMBOL), stamp(
        stored, stored.index + pd.Timedelta(hours=1), cfg.data.exchange,
    ))
    overview = client.get("/api/overview/JUPUSDT").json()
    card = next(item for item in overview["horizons"] if item["horizon"] == "4h")
    assert card["available"] is False and "4h candle is incomplete" in card["reason"]
    assert "p_up" not in card

    state.update(rows=24, now=24)
    out = service.predict_symbol(cfg, store, SYMBOL)
    assert not any(r["horizon"] == "4h" and r["role"] == registry.CHAMPION for r in out)
    assert "invalid required inputs" in service.latest_prediction(cfg, store, SYMBOL, "4h")[1]
    assert calls == []

    state.update(rows=28, now=28)
    service.predict_symbol(cfg, store, SYMBOL)
    assert calls == [True]
    assert client.get("/predict/JUPUSDT?horizon=4h").status_code == 200


@pytest.mark.parametrize("problem, detail", [
    ("missing", "primary price data is missing"),
    ("empty", "no closed primary price candle"),
    ("stale", "stale, unclosed, or off grid"),
    ("unclosed", "stale, unclosed, or off grid"),
    ("column", "missing model inputs"),
    ("nonfinite", "invalid required inputs"),
])
def test_compute_on_request_refuses_with_503_and_no_prediction(
    small_cfg, tmp_path, monkeypatch, problem, detail,
):
    feature = ({"column": "absent", "nonfinite": HTF}).get(problem, "ret_1")
    bundle = _toy_bundle(small_cfg, [feature])
    cfg, store, _, state = _setup(
        small_cfg, monkeypatch, tmp_path, {("4h", registry.CHAMPION): bundle},
    )
    if problem == "missing":
        state["missing"] = True
    if problem == "empty":
        state["rows"] = 0
    if problem == "stale":
        state["now"] = 21
    if problem == "unclosed":
        state["now"] = 14
    if problem == "nonfinite":
        state.update(rows=8, now=8, gap=2)

    def unexpected(*_):
        pytest.fail("the blocked bundle entered scoring")

    monkeypatch.setattr(bundle, "predict", unexpected)
    client = TestClient(create_app(cfg, store))
    response = client.get("/predict/JUPUSDT?horizon=4h")
    assert response.status_code == 503 and detail in response.json()["detail"]["error"]
    assert store.datasets() == []  # not a forecast and not a scheduled refusal


def test_optional_publication_can_be_nan_but_its_explanation_is_strict_json(
    small_cfg, tmp_path, monkeypatch,
):
    bundle = _toy_bundle(small_cfg, ["news_attention"])
    cfg, store, _, state = _setup(
        small_cfg, monkeypatch, tmp_path, {("4h", registry.CHAMPION): bundle},
    )
    saved = service._feature_snapshot

    def with_news(*args):
        x, inputs, specs = saved(*args)
        specs.register(FeatureSpec("news_attention", "news", "1d", 1, "news"))
        return x.assign(news_attention=np.nan), inputs, specs

    monkeypatch.setattr(service, "_feature_snapshot", with_news)
    state.update(rows=20, now=20)
    res = TestClient(create_app(cfg, store)).get("/predict/JUPUSDT?horizon=4h")
    assert res.status_code == 200, res.text
    assert res.json()["top_features"][0]["value"] is None
    pred = read_predictions(store, SYMBOL, "4h", registry.CHAMPION)
    assert json.loads(pred.iloc[-1]["top_features"])[0]["value"] is None
    assert "NaN" not in pred.iloc[-1]["top_features"]


def test_finite_forward_fill_does_not_hide_an_incomplete_higher_bucket(
    small_cfg, tmp_path, monkeypatch,
):
    bundle = _toy_bundle(small_cfg, [HTF])
    cfg, store, _, state = _setup(
        small_cfg, monkeypatch, tmp_path, {("4h", registry.CHAMPION): bundle},
    )
    snapshot = service._feature_snapshot

    def accidentally_filled(*args):
        x, inputs, specs = snapshot(*args)
        return x.assign(**{HTF: x[HTF].ffill()}), inputs, specs

    monkeypatch.setattr(service, "_feature_snapshot", accidentally_filled)
    state.update(rows=20, now=20, gap=17)
    x, _, _ = accidentally_filled(cfg, store, SYMBOL)
    assert np.isfinite(x[HTF].iloc[-1])
    assert service.predict_symbol(cfg, store, SYMBOL) == []
    assert "4h candle is incomplete" in service.latest_prediction(cfg, store, SYMBOL, "4h")[1]


def test_used_but_unregistered_feature_fails_closed(small_cfg, tmp_path, monkeypatch):
    bundle = _toy_bundle(small_cfg, ["unknown"])
    cfg, store, _, _ = _setup(
        small_cfg, monkeypatch, tmp_path, {("4h", registry.CHAMPION): bundle},
    )
    snapshot = service._feature_snapshot

    def with_unregistered(*args):
        x, inputs, specs = snapshot(*args)
        return x.assign(unknown=0.0), inputs, specs

    monkeypatch.setattr(service, "_feature_snapshot", with_unregistered)
    response = TestClient(create_app(cfg, store)).get("/predict/JUPUSDT?horizon=4h")
    assert response.status_code == 503 and "unregistered" in response.json()["detail"]["error"]
    assert store.datasets() == []


def test_unused_schema_nan_does_not_suppress_bundle(small_cfg, tmp_path, monkeypatch):
    bundle = _toy_bundle(small_cfg, ["ret_1"])
    cfg, store, _, _ = _setup(
        small_cfg, monkeypatch, tmp_path, {("4h", registry.CHAMPION): bundle},
    )
    bundle.features.append(HTF)
    monkeypatch.setattr(bundle.model, "used_input_mask", lambda: np.array([True, False]))
    monkeypatch.setattr(bundle, "predict", lambda x: bundle.model.predict(x[["ret_1"]]))
    monkeypatch.setattr(
        bundle, "contributions", lambda *_: [{"feature": "ret_1", "contribution": .1, "value": 0.}],
    )
    assert service.predict_symbol(cfg, store, SYMBOL)[0]["logged"]
