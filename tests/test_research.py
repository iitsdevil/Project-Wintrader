"""Feature selection, sanity signal, dead-zone trading, GARCH baseline, Deflated Sharpe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import wintrader.research.archive.direction as studies
from tests.conftest import make_inputs
from wintrader import metrics as M
from wintrader.cv import walk_forward_splits
from wintrader.research import summarize
from wintrader.research.archive.direction import (
    ablation_configs,
    ablation_study,
    choose_threshold,
    deadzone_study,
    selection_study,
    trade_signal,
)
from wintrader.research.archive.selection import (
    correlation_clusters,
    near_constant,
    rank_features,
    selection_stability,
)
from wintrader.research.common import horizon_y, prepare, save
from wintrader.research.studies import (
    garch_forecast,
    garch_params,
    snr_study,
    theoretical_accuracy,
    volatility_study,
)


@pytest.fixture(scope="module")
def rcfg(small_cfg, tmp_path_factory):
    """Small, fast research setup: three feature groups, one higher timeframe."""
    f = small_cfg.features
    features = f.model_copy(update={
        "groups": ["returns", "momentum", "calendar"],
        "multi_timeframe": f.multi_timeframe.model_copy(update={"timeframes": ["4h"]}),
    })
    research = small_cfg.research.model_copy(update={
        "results_dir": tmp_path_factory.mktemp("results"), "horizons": ["4h"],
        "snr_symbol": "TEST", "snr_horizon": "4h", "snr_levels": [0.0, 0.1, 1.0],
        "dead_zone_k": [0.5],
    })
    selection = small_cfg.selection.model_copy(update={"top_n": [5, 15]})
    return small_cfg.model_copy(update={
        "features": features, "research": research, "selection": selection,
        "targets": small_cfg.targets.model_copy(update={"horizons": {"4h": 4}}),
    })


@pytest.fixture(scope="module")
def data(rcfg):
    return prepare(make_inputs(4500), rcfg, "TEST")


# --- selection ------------------------------------------------------------------------
def test_near_constant_and_correlated_features_are_removed():
    rng = np.random.default_rng(0)
    a = rng.normal(size=2000)
    x = pd.DataFrame({
        "a": a, "a_copy": a * 2 + rng.normal(0, 0.01, 2000), "b": rng.normal(size=2000),
        "flat": 1.0, "almost_flat": np.where(np.arange(2000) < 5, 3.0, 0.0),
        "minus_a": -a,
    })
    assert set(near_constant(x, 0.99)) == {"flat", "almost_flat"}
    dropped = correlation_clusters(x[["a", "a_copy", "b", "minus_a"]], 0.95)
    assert dropped == {"a_copy": "a", "minus_a": "a"}  # one kept per cluster, sign ignored


@pytest.mark.parametrize("method", ["shap", "permutation"])
def test_ranking_puts_the_informative_feature_first(small_cfg, method):
    rng = np.random.default_rng(1)
    n = 4000
    x = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"noise_{i}" for i in range(8)])
    y = pd.Series((x["noise_3"] + rng.normal(0, 1.0, n) > 0).astype(float))
    cfg = small_cfg.selection.model_copy(update={"method": method})
    result = rank_features(x, y, 4, cfg, small_cfg.model)
    assert result.ranking[0] == "noise_3" and result.top(3)[0] == "noise_3"
    assert len(result.ranking) == 8


def test_selection_only_ever_sees_the_folds_fit_rows(data, rcfg, monkeypatch):
    """Structural leak check: the ranking function must never receive calibration or
    test rows of its own fold (let alone later data)."""
    seen: list[pd.Timestamp] = []
    real = studies.rank_features

    def spy(x, y, *args, **kwargs):
        seen.append(x.index.max())
        return real(x, y, *args, **kwargs)

    monkeypatch.setattr(studies, "rank_features", spy)
    selection_study(data, rcfg)
    folds = list(walk_forward_splits(len(data.x), 4, rcfg.cv))
    assert len(seen) == len(folds)
    for last_seen, fold in zip(seen, folds, strict=True):
        assert last_seen == data.x.index[fold.fit[-1]]
        assert last_seen < data.x.index[fold.calib[0]] < data.x.index[fold.test[0]]


def test_selection_stability_metrics():
    jaccard, freq = selection_stability([["a", "b"], ["a", "c"], ["a", "c"]])
    assert jaccard == pytest.approx((1 / 3 + 1.0) / 2)
    assert freq["a"] == 1.0 and freq["c"] == pytest.approx(2 / 3)


# --- synthetic signal sanity check ----------------------------------------------------
def test_evaluation_detects_a_planted_signal_and_scales_with_snr(data, rcfg):
    table = snr_study(data, rcfg).set_index("snr")
    acc = table["acc"]
    assert abs(acc[0.0] - 0.5) < 4 * table["acc_se"][0.0]  # no signal -> chance
    assert acc[0.0] < acc[0.1] < acc[1.0]  # more signal -> more accuracy
    assert acc[1.0] > 0.70
    for snr in (0.1, 1.0):  # never better than information-theoretically possible
        assert acc[snr] <= theoretical_accuracy(snr) + 0.03
    assert table["sharpe"][1.0] > table["sharpe"][0.0] and table["sharpe"][1.0] > 3
    assert "synthetic_signal" not in data.x.columns  # the oracle is gone afterwards


# --- ablation -------------------------------------------------------------------------
def test_ablation_configs_are_nested_as_specified(data, rcfg):
    configs = ablation_configs(data, rcfg)
    assert list(configs)[0] == "base" and list(configs)[-1] == "all"
    base = set(configs["base"])
    assert base and all(data.registry[f].group == "returns" for f in base)
    assert all(data.registry[f].timeframe == "1h" for f in base)
    for name, cols in configs.items():
        assert base <= set(cols), name
    extra = set(configs["base+momentum"]) - base
    assert {data.registry[f].group for f in extra} == {"momentum"}
    assert any(f.startswith("htf4h_") for f in extra)  # a group brings its HTF features
    assert set(configs["all"]) == set(data.x.columns)


# --- dead-zone trading ----------------------------------------------------------------
def test_trade_signal_respects_threshold_and_side():
    probs = pd.DataFrame({"p_down": [0.2, 0.6, 0.45, 0.3], "p_neutral": [0.2, 0.2, 0.1, 0.5],
                          "p_up": [0.6, 0.2, 0.45, 0.2]})
    assert trade_signal(probs, 0.55, True).tolist() == [1.0, -1.0, 0.0, 0.0]
    assert trade_signal(probs, 0.55, False).tolist() == [1.0, 0.0, 0.0, 0.0]
    assert trade_signal(probs, 0.40, True).tolist() == [1.0, -1.0, 0.0, 0.0]  # tie: no trade
    assert trade_signal(probs, None, True).abs().sum() == 0


def test_threshold_choice_prefers_not_trading_when_nothing_pays(data, rcfg):
    idx = data.x.index[:1000]
    rng = np.random.default_rng(0)
    p = rng.dirichlet([2, 2, 2], size=len(idx))
    noise = pd.DataFrame(p, index=idx, columns=["p_down", "p_neutral", "p_up"])
    assert choose_threshold(noise, data.close, 4, rcfg) is None  # random signals lose to costs
    fwd = np.log(data.close).shift(-4).sub(np.log(data.close)).reindex(idx)
    oracle = pd.DataFrame({"p_down": (fwd < 0) * 0.9, "p_neutral": 0.1, "p_up": (fwd > 0) * 0.9},
                          index=idx).astype(float)
    assert choose_threshold(oracle, data.close, 4, rcfg) is not None


def test_deadzone_study_reports_coverage_hit_rate_and_costed_pnl(data, rcfg):
    row = deadzone_study(data, rcfg)[0]
    assert 0 < row["neutral_share"] < 1 and 0 <= row["coverage"] <= 1
    assert 0 <= row["folds_trading"] <= 1
    # on pure noise the model must not look skilled
    assert row["logloss"] > row["logloss_prior"] - 0.01
    assert row["total_return"] < 0.5


# --- GARCH baseline -------------------------------------------------------------------
def test_garch_forecast_matches_brute_force_iteration():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1, 50)
    omega, alpha, beta, h = 0.05, 0.1, 0.85, 6
    got = garch_forecast(r, (omega, alpha, beta), h, initial_var=1.0)
    var_t = 1.0
    for t in range(len(r)):
        nxt = omega + alpha * r[t] ** 2 + beta * var_t
        path, v = [], nxt
        for _ in range(h):  # E[var] one step further each time
            path.append(v)
            v = omega + (alpha + beta) * v
        assert got[t] == pytest.approx(np.sqrt(sum(path)))
        var_t = nxt


def test_garch_parameters_are_recovered_from_simulated_data():
    rng = np.random.default_rng(3)
    omega, alpha, beta = 0.02, 0.08, 0.90
    r, var = np.empty(20000), omega / (1 - alpha - beta)
    for t in range(len(r)):
        r[t] = rng.normal() * np.sqrt(var)
        var = omega + alpha * r[t] ** 2 + beta * var
    _, a, b = garch_params(r, 1.0)
    assert a == pytest.approx(alpha, abs=0.02) and b == pytest.approx(beta, abs=0.03)


def test_volatility_study_compares_model_garch_and_naive(data, rcfg):
    row = volatility_study(data, rcfg)[0]
    for name in ("model", "garch", "naive"):
        assert row[f"qlike_{name}"] > 0 and row[f"rmse_{name}"] > 0
    # constant-volatility random walk: nobody should be wildly better than anybody else
    assert row["qlike_model"] < 3 * row["qlike_garch"]


# --- Deflated Sharpe ------------------------------------------------------------------
def test_deflated_sharpe_penalises_many_trials():
    kw = dict(n_obs=5000, skew=0.0, kurtosis=3.0, sharpe_variance=0.0004)
    one = M.deflated_sharpe(0.03, n_trials=1, **kw)
    many = M.deflated_sharpe(0.03, n_trials=100, **kw)
    assert one == pytest.approx(0.983, abs=0.01)  # single trial = plain probabilistic Sharpe
    assert many < 0.2 < one
    assert M.expected_max_sharpe(100, 0.0004) > M.expected_max_sharpe(10, 0.0004) > 0
    assert M.deflated_sharpe(-0.01, n_trials=50, **kw) < 0.01  # losers never pass
    fat = M.deflated_sharpe(0.03, n_trials=1, n_obs=5000, skew=-2.0, kurtosis=20.0,
                            sharpe_variance=0.0004)
    assert fat < one  # negative skew / fat tails reduce confidence


def test_summary_table_combines_all_variants_with_baselines(data, rcfg):
    rows, baselines = ablation_study(data, rcfg)
    save(rows, rcfg, "ablation")
    save(baselines, rcfg, "baselines")
    save(selection_study(data, rcfg)[0], rcfg, "selection")
    save(deadzone_study(data, rcfg), rcfg, "deadzone")
    table = summarize(rcfg)
    assert set(table["step"]) == {"ablation", "selection", "deadzone"}
    assert (table["n_trials"] == len(table)).all()
    assert table["dsr"].between(0, 1).all()
    assert {"sharpe_buy_hold", "sharpe_ma_cross", "beats_buy_hold", "beats_all_naive"} <= set(table)
    y = horizon_y(data, "4h")
    assert rows[0]["n_oos"] <= y["ret"].notna().sum()
    # pure-noise inputs: nothing may be flagged as a credible winner
    assert not (table["dsr"] > 0.95).any()


# ------------------------------------------------------------ closed research is blocked


def test_single_asset_direction_tuning_is_blocked_unless_overridden(cfg, inputs):
    from tests.conftest import ROOT
    from wintrader.config import load_config
    from wintrader.research import run_step
    from wintrader.research.archive import CLOSED_STEPS, ClosedResearchError
    from wintrader.research.archive.execution import run_study
    from wintrader.research.archive.modeling import tuning_study

    shipped = load_config(ROOT / "configs" / "default.yaml")
    assert shipped.research.allow_single_asset_direction_tuning is False

    def must_not_load(symbol):
        raise AssertionError("a blocked study must not even read data")

    for step in CLOSED_STEPS:
        with pytest.raises(ClosedResearchError, match="RESEARCH_LOG"):
            run_step(step, shipped, ["BTC/USDT"], must_not_load)
    # calling the study functions directly is blocked as well
    with pytest.raises(ClosedResearchError):
        ablation_study(None, shipped)
    with pytest.raises(ClosedResearchError):
        tuning_study(None, shipped)
    with pytest.raises(ClosedResearchError):
        run_study(shipped, ["BTC/USDT"], must_not_load)
    # the override is explicit and lives in the config
    assert cfg.research.allow_single_asset_direction_tuning is True
    assert {"snr", "volatility", "summary"}.isdisjoint(CLOSED_STEPS)


def test_the_served_pipeline_never_imports_archived_research():
    import subprocess
    import sys

    code = ("import sys; import wintrader.training, wintrader.scheduler, wintrader.serve.api, "
            "wintrader.monitor.run, wintrader.ops, wintrader.backup; "
            "bad = [m for m in sys.modules if m.startswith('wintrader.research.archive.')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr[-500:]


def test_news_volatility_study_compares_with_and_without_news_on_the_same_folds(rcfg):
    from wintrader.research.studies import NEWS_VOL_RULE, news_volatility_study

    groups = [*rcfg.features.groups, "news"]
    on = rcfg.model_copy(update={"features": rcfg.features.model_copy(update={"groups": groups})})
    news_data = prepare(make_inputs(4500), on, "TEST")
    assert news_data.registry.names(group="news")  # the synthetic feed was picked up
    rows = news_volatility_study(news_data, on, ["4h"])  # the only horizon in this setup
    assert [r["horizon"] for r in rows] == ["4h"]
    for r in rows:
        assert r["qlike_with"] > 0 and r["qlike_without"] > 0 and r["folds"] >= 2
        assert r["improved"] == (r["qlike_with"] < r["qlike_without"])
        assert 0 <= r["folds_improved"] <= 1 and r["news_features"] == 4
    assert NEWS_VOL_RULE == 8  # the pre-registered rule is not edited after the fact
    with pytest.raises(ValueError, match="news_history"):
        news_volatility_study(prepare(make_inputs(4500), rcfg, "TEST"), rcfg, ["4h"])
