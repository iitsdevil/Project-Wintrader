"""Production layer: gates, registry, serving, monitoring, alerts, scheduler."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_inputs
from wintrader import registry, scheduler, training
from wintrader.config import ForecastGateConfig, GateConfig, MarketRegimeConfig, TradingGateConfig
from wintrader.holdout import HoldoutAccessError, holdout_access, live_only
from wintrader.monitor import alerts
from wintrader.monitor import run as monitor_run
from wintrader.monitor.drift import (
    bin_edges,
    bin_shares,
    build_reference,
    feature_drift,
    prediction_drift,
    psi,
)
from wintrader.monitor.live import (
    live_metrics,
    log_prediction,
    paper_trading,
    read_predictions,
    resolve,
)
from wintrader.serve import service
from wintrader.serve.api import create_app
from wintrader.store import ParquetStore

SYMBOL, HORIZON = "RND/USDT", "4h"
LENIENT = GateConfig(
    forecast=ForecastGateConfig(
        min_effective_samples=1, max_brier_excess=1, max_pinball_excess=10,
        coverage_tolerance=0.5, max_ece=0.9, forbid_leakage_flag=False,
        require_vol_beats_naive=False),
    trading=TradingGateConfig(
        require_beats_buy_hold=False, require_beats_all_baselines=False, min_dsr=0))
PASSING = {
    "n_effective": 500.0, "brier": 0.248, "brier_prior": 0.25, "pinball": 0.0095,
    "pinball_base": 0.01, "coverage": 0.81, "coverage_nominal": 0.8, "ece": 0.01, "acc": 0.53,
    "suspected_leakage": False, "vol_beats_naive": True, "beats_buy_hold": True,
    "beats_all_baselines": True, "strategy_sharpe": 1.4, "strategy_total_return": 0.6,
    "best_baseline_sharpe": 0.9, "dsr": 0.97, "n_trials": 500,
}


# ------------------------------------------------------------------------------- drift


def test_psi_is_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    edges = bin_edges(ref, 10)
    shares = bin_shares(ref, edges)
    assert shares.sum() == pytest.approx(1) and len(shares) == 11  # 10 bins + missing
    assert psi(shares, bin_shares(rng.normal(0, 1, 5000), edges)) < 0.02
    assert psi(shares, bin_shares(rng.normal(1.0, 1, 5000), edges)) > 0.25
    half_missing = np.where(rng.random(5000) < 0.5, np.nan, rng.normal(0, 1, 5000))
    assert psi(shares, bin_shares(half_missing, edges)) > 0.25  # a dying feed is drift too


def test_feature_drift_flags_only_the_shifted_feature():
    rng = np.random.default_rng(1)
    train = pd.DataFrame(rng.normal(0, 1, (4000, 3)), columns=["a", "b", "c"])
    ref = build_reference(train, rng.uniform(0.4, 0.6, 800), 10, 500, seed=0)
    recent = pd.DataFrame(rng.normal(0, 1, (700, 3)), columns=["a", "b", "c"])
    recent["b"] += 1.5
    drift = feature_drift(ref, recent, psi_alert=0.25, ks_alert=0.2).set_index("feature")
    assert drift["drifted"].to_dict() == {"a": False, "b": True, "c": False}
    assert drift.index[0] == "b"  # most drifted first

    gone = feature_drift(ref, recent.drop(columns="c"), 0.25, 0.2).set_index("feature")
    assert gone.loc["c", "drifted"]  # a feature that disappeared counts as drifted
    assert prediction_drift(ref, rng.uniform(0.4, 0.6, 500)) < 0.1
    assert prediction_drift(ref, rng.uniform(0.55, 0.75, 500)) > 0.25


def test_slow_features_are_judged_against_their_own_normal_drift():
    """A weekly-style feature holds one value for 168 bars. A month of it never matches
    a year's distribution, yet nothing is wrong; only a move beyond anything seen
    between training windows counts as drift."""
    rng = np.random.default_rng(2)
    levels = np.cumsum(rng.normal(0, 1, 60))
    slow = np.repeat(levels, 168)[:8640]
    train = pd.DataFrame({"slow": slow, "fast": rng.normal(0, 1, 8640)})
    naive = build_reference(train, rng.uniform(0.4, 0.6, 500), 10, 500, seed=0)
    ref = build_reference(train, rng.uniform(0.4, 0.6, 500), 10, 500, seed=0, window=720)
    assert ref.baseline["slow"] > 1.0 > 0.25 > ref.baseline["fast"]
    usual = train.iloc[2160:2880]  # an ordinary month from the same history
    assert feature_drift(naive, usual, 0.25, 0.2).set_index("feature").loc["slow", "drifted"]
    judged = feature_drift(ref, usual, 0.25, 0.2, 1.5).set_index("feature")
    assert not judged["drifted"].any()
    broken = usual.assign(slow=usual["slow"] + 40, fast=usual["fast"] + 2)
    assert feature_drift(ref, broken, 0.25, 0.2, 1.5, 0.25)["drifted"].all()
    # the slow feature's PSI is saturated either way: it is caught by leaving the range
    assert not feature_drift(ref, broken, 0.25, 0.2, 1.5).set_index("feature").loc[
        "slow", "drifted"]


# ------------------------------------------------------------------------------- gates


def test_gates_pass_a_good_validation_and_name_every_failure(cfg):
    g = cfg.production.gates
    assert training.check_gates(PASSING, g) == ([], [])
    forecast_cases = {
        "effective": {"n_effective": 20.0},
        "base rate": {"brier": 0.2510},
        "pinball": {"pinball": 0.0101},
        "coverage": {"coverage": 0.70},
        "calibration": {"ece": 0.05},
        "leakage": {"suspected_leakage": True},
    }
    trading_cases = {
        "buy-and-hold": {"beats_buy_hold": False},
        "naive baseline": {"beats_all_baselines": False},
        "Deflated": {"dsr": 0.2},
    }
    for word, change in forecast_cases.items():
        fails, trading = training.check_gates({**PASSING, **change}, g)
        assert len(fails) == 1 and word in fails[0] and trading == [], (word, fails, trading)
    for word, change in trading_cases.items():  # a trading failure never blocks promotion
        fails, trading = training.check_gates({**PASSING, **change}, g)
        assert fails == [] and len(trading) == 1 and word in trading[0], (word, fails, trading)
    cases = {**forecast_cases, **trading_cases}
    fails, trading = training.check_gates(
        {**PASSING, **{k: v for c in cases.values() for k, v in c.items()}}, g)
    assert (len(fails), len(trading)) == (len(forecast_cases), len(trading_cases))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_forecast_gate_rejects_nonfinite_metrics(cfg, bad):
    for key in ("n_effective", "brier", "brier_prior", "pinball", "pinball_base",
                "coverage", "coverage_nominal", "ece", "acc"):
        fails, trading = training.check_gates({**PASSING, key: bad}, cfg.production.gates)
        assert fails == [f"missing or invalid forecast metrics: {key}"]
        assert trading == []


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_trading_evidence_does_not_pass_or_block_forecast(cfg, bad):
    for key in ("dsr", "n_trials", "strategy_sharpe", "strategy_total_return",
                "best_baseline_sharpe", "beats_buy_hold", "beats_all_baselines"):
        fails, trading = training.check_gates({**PASSING, key: bad}, cfg.production.gates)
        assert fails == []
        assert trading == [f"missing or invalid trading metrics: {key}"]


@pytest.mark.parametrize("base", [0.0, -0.001])
def test_pinball_gate_rejects_nonpositive_baseline_without_dividing(cfg, base):
    fails, trading = training.check_gates({**PASSING, "pinball_base": base}, cfg.production.gates)
    assert fails == ["quantile pinball baseline must be positive to compare relative loss"]
    assert trading == []


def test_required_flags_must_be_boolean_or_forecast_fails_closed(cfg):
    gates = cfg.production.gates
    assert training.check_gates({**PASSING, "suspected_leakage": np.bool_(False)}, gates) == ([], [])
    incomplete = {key: value for key, value in PASSING.items() if key != "suspected_leakage"}
    assert training.check_gates(incomplete, gates) == (
        ["missing or invalid forecast metrics: suspected_leakage"], [])
    forecast = gates.forecast.model_copy(update={"require_vol_beats_naive": True})
    assert training.check_gates(
        {**PASSING, "vol_beats_naive": np.nan}, gates.model_copy(update={"forecast": forecast})
    ) == (["missing or invalid forecast metrics: vol_beats_naive"], [])


# ----------------------------------------------------------------------------- holdout


def test_routine_production_access_is_logged_once_a_day(cfg, tmp_path):
    c = cfg.model_copy(update={"evaluation": cfg.evaluation.model_copy(
        update={"holdout_log": tmp_path / "access.log"})})
    for _ in range(3):
        with holdout_access(c, "live features", daily=True):
            pass
    with holdout_access(c, "something else", daily=True):
        pass
    with holdout_access(c, "an evaluation"), holdout_access(c, "an evaluation"):
        pass  # a deliberate evaluation is logged every single time
    purposes = [line.split("\t")[1] for line in
                (tmp_path / "access.log").read_text(encoding="utf-8").splitlines()]
    assert purposes == ["live features", "something else", "an evaluation", "an evaluation"]


def test_only_predictions_made_after_the_holdout_window_are_scored(cfg):
    idx = pd.date_range("2026-11-10", periods=240, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 240))), index=idx)
    preds = pd.DataFrame({"p_up": 0.55, "base_p_up": 0.5, "q10": -0.02, "q50": 0.0,
                          "q90": 0.02, "vol": 0.02}, index=idx)
    assert live_only(preds, cfg).index.min() == pd.Timestamp("2026-11-15", tz="UTC")
    scored = resolve(preds, close, 4, cfg)
    assert scored.index.min() >= pd.Timestamp(cfg.evaluation.holdout_end, tz="UTC")
    assert scored.index.max() == idx[-5]  # the last 4 bars have no outcome yet
    k = 150  # outcome = log return from this bar's close to the close 4 bars later
    assert scored["y_ret"].loc[idx[k]] == pytest.approx(np.log(close.iloc[k + 4] / close.iloc[k]))
    m = live_metrics(scored, 4, cfg)
    assert m["n"] == len(scored) and m["n_effective"] == len(scored) / 4
    assert 0 <= m["brier"] <= 1 and 0 <= m["coverage"] <= 1


# ------------------------------------------------------------------------------ alerts


def test_alerts_respect_the_cooldown_and_never_leak_or_raise(cfg, tmp_path, monkeypatch, caplog):
    a = cfg.monitoring.alerts.model_copy(update={"state": tmp_path / "state.json",
                                                 "cooldown_hours": 6})
    for var in ("WINTRADER_DISCORD_WEBHOOK", "WINTRADER_TELEGRAM_TOKEN",
                "WINTRADER_TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(var, raising=False)
    t0 = pd.Timestamp("2026-12-01", tz="UTC")
    assert alerts.channels() == []
    assert alerts.send(a, "feeds", "stale", ["x"], t0)  # no channel: logged only
    assert not alerts.send(a, "feeds", "stale", ["x"], t0 + pd.Timedelta(hours=5))
    assert alerts.send(a, "other", "different alert", ["y"], t0 + pd.Timedelta(hours=5))
    assert alerts.send(a, "feeds", "stale", ["x"], t0 + pd.Timedelta(hours=7))

    calls = []
    monkeypatch.setenv("WINTRADER_DISCORD_WEBHOOK", "https://discord.invalid/SECRET-HOOK")
    monkeypatch.setenv("WINTRADER_TELEGRAM_TOKEN", "SECRET-TOKEN")
    monkeypatch.setenv("WINTRADER_TELEGRAM_CHAT_ID", "42")

    class Ok:
        def raise_for_status(self):
            return None

    def post(url, json, timeout):
        calls.append((url, json))
        return Ok()

    monkeypatch.setattr(alerts.requests, "post", post)
    assert alerts.channels() == ["discord", "telegram"]
    assert alerts.send(a, "k2", "title", ["line"], t0)
    assert [c[0].split("/")[2] for c in calls] == ["discord.invalid", "api.telegram.org"]
    assert "title" in calls[0][1]["content"] and calls[1][1]["chat_id"] == "42"

    def boom(url, json, timeout):
        raise alerts.requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(alerts.requests, "post", boom)
    caplog.clear()
    assert alerts.send(a, "k3", "title", ["line"], t0)  # delivery failure is swallowed
    assert "SECRET" not in caplog.text


# --------------------------------------------------------------------------- scheduler


def test_horizons_fire_only_when_their_own_bar_closes():
    def due(ts):
        return [h for h in ("1h", "4h", "1d", "1w")
                if service.horizon_due(h, pd.Timestamp(ts, tz="UTC"))]

    assert due("2026-11-17 13:00") == ["1h"]
    assert due("2026-11-17 16:00") == ["1h", "4h"]
    assert due("2026-11-18 00:00") == ["1h", "4h", "1d"]  # a Wednesday
    assert due("2026-11-16 00:00") == ["1h", "4h", "1d", "1w"]  # a Monday


def test_scheduler_has_the_three_jobs_and_a_failing_job_alerts(cfg, tmp_path, monkeypatch):
    c = cfg.model_copy(update={"monitoring": cfg.monitoring.model_copy(update={
        "alerts": cfg.monitoring.alerts.model_copy(update={"state": tmp_path / "s.json"})})})
    sched = scheduler.build_scheduler(c, ParquetStore(tmp_path), blocking=False)
    jobs = {j.id: str(j.trigger) for j in sched.get_jobs()}
    assert set(jobs) == {"cycle", "monitor", "retrain", "heartbeat", "backup", "watchdog",
                         "live_report", "news"}
    assert "0:15:00" in jobs["watchdog"]
    assert "hour='*/1'" in jobs["cycle"] and "second='30'" in jobs["cycle"]
    assert "day_of_week='sun'" in jobs["retrain"]
    sent = []
    monkeypatch.setattr(alerts, "send", lambda *a, **k: sent.append(a[2]) or True)

    def broken():
        raise RuntimeError("exchange down")

    scheduler._guarded("cycle", c, broken)()  # must not raise
    assert sent == ["scheduled job 'cycle' failed"]


# ------------------------------------------------------------------ registry + serving


@pytest.fixture(scope="module")
def prod(small_cfg, tmp_path_factory):
    """A complete small deployment on synthetic noise: store, registry, two retrains."""
    out = tmp_path_factory.mktemp("prod")
    inputs = make_inputs(5200)  # 2022-01-01 .. 2022-08-05
    c = small_cfg.model_copy(update={
        "data": small_cfg.data.model_copy(update={"symbols": [SYMBOL], "data_dir": out / "data"}),
        "cv": small_cfg.cv.model_copy(update={"max_train_bars": 2000}),
        "evaluation": small_cfg.evaluation.model_copy(update={
            "holdout_start": "2022-06-10", "holdout_end": "2022-07-01",
            "holdout_log": out / "holdout.log"}),
        "tracking": small_cfg.tracking.model_copy(update={
            "uri": f"sqlite:///{(out / 'mlflow.db').as_posix()}", "artifacts": out / "artifacts"}),
        "research": small_cfg.research.model_copy(update={"results_dir": out / "results"}),
        "backtest": small_cfg.backtest.model_copy(update={
            "horizons": [HORIZON], "predictions_dir": out / "preds",
            "market_regime": MarketRegimeConfig(window=200, threshold=0.05)}),
        "production": small_cfg.production.model_copy(update={
            "horizons": [HORIZON], "gates": LENIENT, "reference_rows": 600,
            "reference_sample": 200}),
        "monitoring": small_cfg.monitoring.model_copy(update={
            "window_bars": 300, "report": out / "monitoring.json",
            "alerts": small_cfg.monitoring.alerts.model_copy(update={"state": out / "al.json"})}),
    })
    mp = pytest.MonkeyPatch()
    mp.delenv("WINTRADER_MLFLOW_URI", raising=False)
    def project_inputs(store, cfg, symbol, *, available_before=None):
        if available_before is None:
            return inputs
        from wintrader.holdout import development_inputs, holdout_start
        assert available_before == holdout_start(cfg)
        return development_inputs(inputs, cfg)

    mp.setattr(training, "load_feature_inputs", project_inputs)
    mp.setattr(service, "load_feature_inputs", lambda store, cfg, symbol: inputs)
    mp.setattr(service, "forecast_time", lambda: inputs.decision_times[-1])
    mp.setattr(monitor_run, "build_jobs", lambda cfg: [])
    store = ParquetStore(c.data.data_dir)
    first = training.retrain(c, store)
    yield {"cfg": c, "store": store, "inputs": inputs, "first": first, "out": out}
    mp.undo()


def test_retraining_validates_on_development_data_and_fits_on_everything(prod):
    c, r = prod["cfg"], prod["first"][0]
    assert (r["version"], r["role"], r["approved"]) == (1, registry.CHAMPION, True)
    bundle = registry.load(c, SYMBOL, HORIZON)
    assert bundle.version == 1 and bundle.alias == registry.CHAMPION
    # validated strictly before the holdout ...
    assert bundle.validation["n_oos"] > 500
    dev_bars = (prod["inputs"].ohlcv.index < pd.Timestamp("2022-06-10", tz="UTC")).sum()
    assert bundle.validation["n_oos"] < dev_bars
    # ... but fitted on rows up to the newest labelled bar, which is logged
    last_bar_close = prod["inputs"].ohlcv.index[-1] + pd.Timedelta(hours=1)
    assert pd.Timestamp(bundle.train_end) == last_bar_close - pd.Timedelta(hours=bundle.h)
    log_text = c.evaluation.holdout_log.read_text(encoding="utf-8")
    assert training.FIT_PURPOSE in log_text and "validation on ALL" not in log_text
    assert len(bundle.features) > 100 and bundle.feature_set_hash and bundle.data_version
    assert 0.3 < bundle.base_p_up < 0.7


def test_validation_on_all_data_must_be_asked_for_and_is_logged(prod):
    c = prod["cfg"]
    with pytest.raises(HoldoutAccessError):  # the guard still protects the validation
        training.validate_symbol(prod["inputs"], c, SYMBOL)


def test_prediction_is_logged_once_and_served_with_all_fields(prod):
    c, store = prod["cfg"], prod["store"]
    made = service.predict_symbol(c, store, SYMBOL, only_due=False)
    assert [(p["role"], p["logged"]) for p in made] == [(registry.CHAMPION, True)]
    again = service.predict_symbol(c, store, SYMBOL, only_due=False)
    assert not again[0]["logged"]  # same bar: the first forecast stands
    log = read_predictions(store, SYMBOL, HORIZON, registry.CHAMPION)
    assert len(log) == 1 and log.index[0] == prod["inputs"].ohlcv.index[-1]
    assert log["available_time"].iloc[0] == log.index[0] + pd.Timedelta(hours=1)

    client = TestClient(create_app(c, store))
    res = client.get(f"/predict/RND-USDT?horizon={HORIZON}")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["symbol"] == SYMBOL and body["horizon"] == HORIZON
    assert 0 <= body["p_up"] <= 1
    q = body["quantiles"]
    assert q["q10"] <= q["q50"] <= q["q90"] and body["vol"] > 0
    assert body["confidence"] in {"low", "medium", "high"} and "/" in body["regime"]
    assert len(body["top_features"]) == c.production.top_features
    contribs = [abs(f["contribution"]) for f in body["top_features"]]
    assert contribs == sorted(contribs, reverse=True)
    assert body["model"]["version"] == 1 and body["model"]["approved"]
    assert body["model"]["feature_set_hash"] and body["model"]["trained_at"]
    assert body["stale"]  # the synthetic bar is from 2022
    assert pd.Timestamp(body["as_of"]) == log["available_time"].iloc[0]
    assert client.get("/predict/rndusdt").json()["symbol"] == SYMBOL  # default horizon, any spelling
    assert client.get("/predict/DOGE-USDT").status_code == 404
    assert client.get("/predict/RND-USDT?horizon=7m").status_code == 404


def test_shap_contributions_add_up_to_the_models_log_odds(prod):
    c = prod["cfg"]
    bundle = registry.load(c, SYMBOL, HORIZON)
    x, _ = service.latest_features(c, prod["store"], SYMBOL)
    row = x[bundle.features].iloc[[-1]]
    clf = bundle.model.direction.clf
    full = clf.predict(row, pred_contrib=True)[0]
    assert full.sum() == pytest.approx(clf.predict(row, raw_score=True)[0], abs=1e-6)
    top = bundle.contributions(x, 3)
    assert abs(top[0]["contribution"]) == pytest.approx(np.abs(full[:-1]).max())
    with pytest.raises(ValueError, match="features missing"):
        bundle.predict(x.drop(columns=bundle.features[:2]))


def test_second_retrain_promotes_and_keeps_the_old_model_in_shadow(prod):
    c, store = prod["cfg"], prod["store"]
    second = training.retrain(c, store)[0]
    assert (second["version"], second["role"]) == (2, registry.CHAMPION)
    assert registry.alias_versions(c, SYMBOL, HORIZON) == {
        registry.CHAMPION: 2, registry.PREVIOUS: 1, registry.CANDIDATE: None}
    roles = {p["role"]: p for p in service.predict_symbol(c, store, SYMBOL, only_due=False)}
    assert set(roles) == {registry.CHAMPION, registry.PREVIOUS}
    assert roles[registry.PREVIOUS]["model_version"] == 1 and roles[registry.PREVIOUS]["logged"]
    listed = {m["version"]: m for m in registry.list_models(c)}
    assert listed[2]["role"] == registry.CHAMPION and listed[1]["role"] == registry.PREVIOUS
    assert listed[2]["promoted_at"] and listed[2]["approved"]


def test_a_model_that_fails_the_gates_is_registered_but_never_promoted(prod):
    c, store = prod["cfg"], prod["store"]
    strict = c.model_copy(update={"production": c.production.model_copy(update={
        "gates": c.production.gates.model_copy(update={"forecast": c.production.gates.forecast
                                               .model_copy(update={"max_brier_excess": -0.05})})})})
    third = training.retrain(strict, store)[0]
    assert third["version"] == 3 and not third["approved"] and third["gate_failures"]
    assert third["role"] == registry.CANDIDATE
    versions = registry.alias_versions(strict, SYMBOL, HORIZON)
    assert versions[registry.CHAMPION] == 2 and versions[registry.CANDIDATE] == 3
    body = TestClient(create_app(strict, store)).get(f"/predict/RND-USDT?horizon={HORIZON}").json()
    assert body["model"]["version"] != 3  # the champion keeps serving


def test_without_an_approved_model_the_api_refuses_unless_told_otherwise(prod, tmp_path):
    c = prod["cfg"]
    lonely = c.model_copy(update={
        "production": c.production.model_copy(update={"model_name": "gated-{symbol}-{horizon}"}),
        "data": c.data.model_copy(update={"data_dir": tmp_path / "data"})})
    store = ParquetStore(lonely.data.data_dir)
    bundle = registry.load(c, SYMBOL, HORIZON)
    bundle.gate_failures = ["Brier 0.2510 is not better than the base rate 0.2500"]
    version = registry.register(lonely, bundle)
    assert registry.set_role(lonely, SYMBOL, HORIZON, version, bundle.approved) == "candidate"

    client = TestClient(create_app(lonely, store))
    refused = client.get(f"/predict/RND-USDT?horizon={HORIZON}")
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert "gates" in detail["error"] and detail["gate_failures"] == bundle.gate_failures
    assert read_predictions(store, SYMBOL, HORIZON, registry.CANDIDATE) is None

    allowed = lonely.model_copy(update={"serving": lonely.serving.model_copy(
        update={"serve_unapproved": True})})
    ok = TestClient(create_app(allowed, store)).get(f"/predict/RND-USDT?horizon={HORIZON}")
    assert ok.status_code == 200
    body = ok.json()
    assert body["model"]["approved"] is False and body["model"]["role"] == "candidate"
    assert body["model"]["gate_failures"] == bundle.gate_failures
    assert any("FAILED the forecast-quality gates" in w for w in body["warnings"])


def test_a_forecast_without_a_trading_edge_is_served_and_says_so(prod, tmp_path):
    """Trading gates never block serving; they only decide the trading-edge label."""
    c = prod["cfg"]
    bundle = registry.load(c, SYMBOL, HORIZON)
    bundle.gate_failures = []
    for label, failures in (("noedge", ["strategy does not beat buy-and-hold after costs"]),
                            ("edge", []), ("legacy", None)):
        sub = c.model_copy(update={
            "production": c.production.model_copy(
                update={"model_name": label + "-{symbol}-{horizon}"}),
            "data": c.data.model_copy(update={"data_dir": tmp_path / label})})
        bundle.trading_failures = failures
        assert bundle.approved and bundle.trading_edge is (label == "edge")
        version = registry.register(sub, bundle)
        assert registry.set_role(sub, SYMBOL, HORIZON, version, bundle.approved) == "champion"
        client = TestClient(create_app(sub, ParquetStore(sub.data.data_dir)))
        ok = client.get(f"/predict/RND-USDT?horizon={HORIZON}")
        assert ok.status_code == 200
        body = ok.json()
        assert body["model"]["approved"] is True
        assert body["model"]["trading_edge"] is (label == "edge")
        assert body["model"]["trading_failures"] == (failures or [])
        warned = any("NO demonstrated trading edge" in w for w in body["warnings"])
        assert warned is (label != "edge")
        assert registry.list_models(sub)[0]["trading_edge"] is (label == "edge")


def test_model_cards_are_written_from_the_registry(prod, tmp_path):
    from wintrader.cards import INDEX, card_name, write_cards
    from wintrader.store.base import dataset_id, stamp

    c, store = prod["cfg"], prod["store"]
    bars = prod["inputs"].ohlcv
    store.upsert(dataset_id("ohlcv", c.data.exchange, "1h", SYMBOL),
                 stamp(bars, bars.index + pd.Timedelta(hours=1), c.data.exchange))
    files = write_cards(c, store, tmp_path, "v9.9")
    assert [f.name for f in files] == [card_name(SYMBOL, HORIZON), INDEX]
    bundle = registry.load(c, SYMBOL, HORIZON)
    card = files[0].read_text(encoding="utf-8")
    for fact in ("Release **v9.9**", f"`{bundle.feature_set_hash}`", f"| Version | {bundle.version} ",
                 bundle.trained_at, c.evaluation.holdout_start, "Deflated Sharpe Ratio",
                 "Forecast-quality gates", f"{len(bundle.features)} features"):
        assert fact in card, fact
    assert "FAIL" not in card.split("## Trading gates")[0]  # it is served: forecast gates pass
    index = files[1].read_text(encoding="utf-8")
    assert f"| {SYMBOL} | {HORIZON} | {bundle.version} |" in index and "Not served" in index


def test_risk_endpoint_sizes_from_the_served_forecast_and_is_labelled(prod, tmp_path):
    from wintrader.store.base import dataset_id, stamp

    c, store = prod["cfg"], prod["store"]
    bars = prod["inputs"].ohlcv
    store.upsert(dataset_id("ohlcv", c.data.exchange, "1h", SYMBOL),
                 stamp(bars, bars.index + pd.Timedelta(hours=1), c.data.exchange))
    service.predict_symbol(c, store, SYMBOL, only_due=False)  # make sure a forecast exists
    client = TestClient(create_app(c, store))
    res = client.get(f"/risk/RND-USDT?horizon={HORIZON}&account=10000&risk_pct=0.5")
    assert res.status_code == 200, res.text
    body = res.json()
    log = read_predictions(store, SYMBOL, HORIZON, registry.CHAMPION)
    assert body["price"] == pytest.approx(float(bars["close"].loc[log.index[-1]]))
    assert body["forecast_vol_horizon_pct"] == pytest.approx(100 * float(log["vol"].iloc[-1]))
    assert body["range_low"] < body["price"] < body["range_high"]
    assert body["risk_based"]["loss_if_stopped"] <= 50.0 + 1e-6
    assert 0 < body["vol_target"]["exposure"] <= c.risk.max_leverage
    assert "not a trade signal" in body["label"] and body["warnings"][0] == body["label"]
    assert "p_up" not in body and body["stale"]  # no direction; the synthetic bar is from 2022
    assert any("old" in w for w in body["warnings"])
    assert client.get(f"/risk/RND-USDT?horizon={HORIZON}").status_code == 422  # account needed
    too_much = client.get(f"/risk/RND-USDT?horizon={HORIZON}&account=1000&risk_pct=50")
    assert too_much.status_code == 422 and "risk_pct" in too_much.json()["detail"]["error"]
    assert client.get("/risk/RND-USDT?horizon=9h&account=1000").status_code == 404
    # an asset and horizon with no approved model is refused, not sized from a rejected one
    nothing = c.model_copy(update={"production": c.production.model_copy(
        update={"model_name": "none-{symbol}-{horizon}"})})
    refused = TestClient(create_app(nothing, store)).get(
        f"/risk/RND-USDT?horizon={HORIZON}&account=1000")
    assert refused.status_code == 409 and "no approved model" in refused.json()["detail"]["error"]


def test_registry_location_ignores_mlflows_own_environment_variable(prod, monkeypatch):
    """MLflow sets MLFLOW_TRACKING_URI itself; it must never redirect the registry."""
    from wintrader.tracking import tracking_uri

    c = prod["cfg"]
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///somewhere/else.db")
    assert tracking_uri(c) == c.tracking.uri
    assert registry.alias_versions(c, SYMBOL, HORIZON)[registry.CHAMPION] is not None
    monkeypatch.setenv("WINTRADER_MLFLOW_URI", "http://mlflow:5000")
    assert tracking_uri(c) == "http://mlflow:5000"


def test_health_and_models_endpoints(prod):
    c = prod["cfg"]
    client = TestClient(create_app(c, prod["store"]))
    health = client.get("/health").json()
    assert health["status"] == "degraded"  # no price bars in this store: honest, not "ok"
    assert health["registry"] and health["approved_models"] == 1
    assert health["data"][SYMBOL]["fresh"] is False
    # operations: when things last ran, per served model, and whether the scheduler is alive
    assert {"scheduler_ok", "last_cycle_age_min", "last_ingest", "last_forecast_run", "jobs",
            "missed_forecasts_24h", "disk_used_pct"} <= set(health)
    model = health["models"][f"{SYMBOL} {HORIZON}"]
    assert model["last_retrain"] and model["last_forecast"] and model["version"] >= 1
    models = client.get("/models").json()
    assert {m["version"] for m in models} >= {1, 2}
    assert {"name", "role", "approved", "trading_edge", "gate_failures", "trading_failures",
            "trained_at"} <= set(models[0])


# -------------------------------------------------------------------------- monitoring


def _fake_log(store, role, index, p_up, version):
    for t, p in zip(index, p_up, strict=True):
        log_prediction(store, SYMBOL, HORIZON, role, t, t + pd.Timedelta(hours=1), {
            "p_up": float(p), "q10": -0.03, "q50": 0.0, "q90": 0.03, "vol": 0.02,
            "base_p_up": 0.5, "regime": "mid_vol/range", "confidence": "low",
            "model_version": version, "approved": True, "top_features": "[]"})


def test_champion_is_rolled_back_when_worse_than_the_previous_model_live(prod, tmp_path):
    c, inputs = prod["cfg"], prod["inputs"]
    close = inputs.ohlcv["close"]
    live = close.index[close.index >= pd.Timestamp(c.evaluation.holdout_end, tz="UTC")][:600]
    up = (np.log(close).shift(-4) - np.log(close)).reindex(live) > 0
    good, bad = np.where(up, 0.6, 0.4), np.where(up, 0.4, 0.6)
    h = 4

    store = ParquetStore(tmp_path / "a")  # champion wrong, previous right
    _fake_log(store, registry.CHAMPION, live, bad, 2)
    _fake_log(store, registry.PREVIOUS, live, good, 1)
    reason = monitor_run._rollback_reason(c, store, SYMBOL, HORIZON, h, close, None)
    assert reason and "previous model" in reason

    store = ParquetStore(tmp_path / "b")  # champion right: no rollback
    _fake_log(store, registry.CHAMPION, live, good, 2)
    _fake_log(store, registry.PREVIOUS, live, bad, 1)
    assert monitor_run._rollback_reason(c, store, SYMBOL, HORIZON, h, close, None) is None

    store = ParquetStore(tmp_path / "c")  # too little live evidence: wait
    _fake_log(store, registry.CHAMPION, live[:100], bad[:100], 2)
    assert monitor_run._rollback_reason(c, store, SYMBOL, HORIZON, h, close, None) is None

    store = ParquetStore(tmp_path / "d")  # no previous model: judged against the base rate
    _fake_log(store, registry.CHAMPION, live, bad, 2)
    reason = monitor_run._rollback_reason(c, store, SYMBOL, HORIZON, h, close, None)
    assert reason and "base rate" in reason
    # predictions from before the promotion do not count against the new champion
    after = (live[-1] + pd.Timedelta(days=1)).isoformat()
    assert monitor_run._rollback_reason(c, store, SYMBOL, HORIZON, h, close, after) is None

    paper = paper_trading(read_predictions(store, SYMBOL, HORIZON, registry.CHAMPION), close, h, c)
    assert paper["paper_return"] < 0  # trading the wrong-way forecasts loses money


def test_monitoring_report_and_rollback_through_the_registry(prod, monkeypatch):
    c, store = prod["cfg"], prod["store"]
    sent = []
    monkeypatch.setattr(alerts, "send", lambda cfg, key, title, lines, now=None:
                        sent.append((key, lines)) or True)
    report = monitor_run.run(c, store, pd.Timestamp("2022-08-06", tz="UTC"))
    assert report["feeds"]["stale_or_failed"] == {}
    entry = report["models"][0]
    assert entry["role"] == registry.CHAMPION and entry["version"] == 2
    fd = entry["feature_drift"]
    assert 0 <= fd["drifted_share"] <= 1 and len(fd["worst"]) == 5
    assert "rolled_back" not in entry  # one logged prediction is no evidence
    assert json.loads(c.monitoring.report.read_text(encoding="utf-8"))["models"]

    monkeypatch.setattr(monitor_run, "_rollback_reason", lambda *a: "live Brier worse (test)")
    report = monitor_run.run(c, store, pd.Timestamp("2022-08-07", tz="UTC"))
    assert report["models"][0]["rolled_back"]["now_serving"] == 1
    assert registry.alias_versions(c, SYMBOL, HORIZON)[registry.CHAMPION] == 1
    assert registry.alias_versions(c, SYMBOL, HORIZON)[registry.PREVIOUS] is None
    assert any("ROLLED BACK version 2" in line for _, lines in sent for line in lines)
    rolled = {m["version"]: m for m in registry.list_models(c)}[2]
    assert rolled["rolled_back"] == "live Brier worse (test)" and rolled["role"] is None

    # with nothing to fall back to, the model is simply taken out of service
    monitor_run.run(c, store, pd.Timestamp("2022-08-08", tz="UTC"))
    assert registry.alias_versions(c, SYMBOL, HORIZON)[registry.CHAMPION] is None
    res = TestClient(create_app(c, store)).get(f"/predict/RND-USDT?horizon={HORIZON}")
    assert res.status_code in (409, 503)


def test_cycle_without_ingest_logs_nothing_when_no_model_is_approved(prod):
    out = scheduler.run_cycle(prod["cfg"], prod["store"], ingest=False)
    assert all(p["role"] != registry.CHAMPION for p in out)
