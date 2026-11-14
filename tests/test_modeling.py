"""Phase-3 modelling layer: baselines, calibration, blend, GRU, tuning, regime, tracking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import wintrader.research.modeling as modeling
from tests.conftest import make_inputs
from wintrader import metrics as M
from wintrader.cv import walk_forward_splits
from wintrader.features.selection import rank_features_dual, stable_features
from wintrader.models.gbm import calibrate
from wintrader.models.linear import LogisticModel
from wintrader.models.sequence import SequenceModel
from wintrader.models.tuning import tune_lgbm
from wintrader.research import summarize
from wintrader.research.common import horizon_y, prepare, save
from wintrader.research.modeling import (
    blend,
    models_study,
    per_regime_predictions,
    regime_study,
    reliability_table,
    sequence_study,
    stable_selection_study,
    tuning_study,
)
from wintrader.research.studies import ablation_study
from wintrader.tracking import data_version, feature_set_hash, log_rows


@pytest.fixture(scope="module")
def mcfg(small_cfg, tmp_path_factory):
    f, m = small_cfg.features, small_cfg.modeling
    tmp = tmp_path_factory.mktemp("modeling")
    return small_cfg.model_copy(update={
        "features": f.model_copy(update={
            "groups": ["returns", "momentum", "regime"],
            "multi_timeframe": f.multi_timeframe.model_copy(update={"timeframes": ["4h"]}),
        }),
        "targets": small_cfg.targets.model_copy(update={"horizons": {"1h": 1, "4h": 4}}),
        "research": small_cfg.research.model_copy(update={
            "results_dir": tmp / "results", "horizons": ["4h"]}),
        "data": small_cfg.data.model_copy(update={"reports_dir": tmp / "reports"}),
        "modeling": m.model_copy(update={
            "ensemble_min_rows": 300, "regime_min_fit_rows": 200, "regime_min_calib_rows": 50,
            "sequence": m.sequence.model_copy(update={
                "feature_groups": ["returns", "momentum"], "length": 12, "hidden": 8,
                "max_epochs": 2, "torch_threads": 1}),
            "tuning": m.tuning.model_copy(update={"n_trials": 3, "tune_every": 2}),
            "stable_selection": m.stable_selection.model_copy(update={
                "top_n": 8, "permutation_top_k": 10, "min_features": 3}),
        }),
    })


@pytest.fixture(scope="module")
def data(mcfg):
    return prepare(make_inputs(4500), mcfg, "TEST")


def _planted(n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = pd.Series((x["f2"] - 0.5 * x["f4"] + rng.normal(0, 1, n) > 0).astype(float))
    return x, y


# --- logistic baseline ----------------------------------------------------------------
def test_logistic_learns_a_linear_signal_and_handles_missing_values():
    x, y = _planted()
    x.iloc[::7, 0] = np.nan
    x["empty"] = np.nan  # a column with no data must not break the pipeline
    model = LogisticModel(1.0, 0).fit(x[:2000], y[:2000], x[2000:2500], y[2000:2500])
    p = model.predict(x[2500:])
    assert M.accuracy(y[2500:].to_numpy(), p) > 0.70
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_logistic_scaling_is_fitted_on_the_fit_slice_only():
    x, y = _planted()
    shifted = x.copy()
    shifted.iloc[2000:] += 100.0  # calibration/test rows live somewhere else entirely
    a = LogisticModel(1.0, 0).fit(x[:2000], y[:2000], x[2000:2500], y[2000:2500])
    b = LogisticModel(1.0, 0).fit(shifted[:2000], y[:2000], shifted[2000:2500], y[2000:2500])
    scale_a = a.pipeline.named_steps["standardscaler"]
    scale_b = b.pipeline.named_steps["standardscaler"]
    np.testing.assert_allclose(scale_a.mean_, scale_b.mean_)  # later rows had no influence
    np.testing.assert_allclose(scale_a.mean_, x[:2000].mean().to_numpy(), atol=1e-9)


# --- calibration ----------------------------------------------------------------------
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_repairs_an_overconfident_model(method):
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.3, 0.7, 8000)
    y = (rng.uniform(size=8000) < true_p).astype(float)
    over = np.clip(0.5 + 3 * (true_p - 0.5), 0.01, 0.99)  # same ranking, far too extreme
    fixed = calibrate(over[:4000], y[:4000], over[4000:], method)
    assert M.brier(y[4000:], fixed) < M.brier(y[4000:], over[4000:])
    # 10 bins of 400 samples: sampling noise alone gives an ECE of ~0.02
    raw_ece = M.expected_calibration_error(y[4000:], over[4000:])
    assert M.expected_calibration_error(y[4000:], fixed) < min(0.05, raw_ece / 3)
    np.testing.assert_array_equal(calibrate(over[:10], y[:10], over[4000:], "none"), over[4000:])
    with pytest.raises(ValueError):
        calibrate(over[:100], y[:100], over, "magic")


def test_reliability_table_of_a_calibrated_forecast_lies_on_the_diagonal():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.2, 0.8, 50_000)
    y = (rng.uniform(size=len(p)) < p).astype(float)
    table = reliability_table(y, p, 10)
    assert len(table) == 10 and table["count"].sum() == len(p)
    assert table["mean_predicted"].is_monotonic_increasing
    assert (table["mean_predicted"] - table["observed_up"]).abs().max() < 0.02


# --- ensemble -------------------------------------------------------------------------
def test_blend_weights_use_only_resolved_out_of_fold_rows():
    """Early rows say model A is right and B is noise; rows whose outcome was not yet
    known at the test start say the opposite. Only the early rows may shape the weights."""
    rng = np.random.default_rng(0)
    n, h, test_start = 2000, 24, 1500
    y = rng.integers(0, 2, n).astype(float)
    good, noise = (2 * y - 1) + rng.normal(0, 1, n), rng.normal(0, 1, n)
    resolved = np.arange(n) + h < test_start
    history = pd.DataFrame({
        "pos": np.arange(n, dtype=float),
        "lgbm_platt": np.where(resolved, good, noise),
        "logistic": np.where(resolved, noise, good),
        "y": y,
    })
    _, weights = blend(history, np.zeros((5, 2)), test_start, h, min_rows=100)
    assert weights[0] > 1.0 and abs(weights[1]) < 0.2
    # an unresolved outcome (NaN) and too little history both fall back to a plain average
    p, none = blend(history.iloc[:50], np.array([[2.0, 0.0]]), test_start, h, min_rows=100)
    assert none is None and p[0] == pytest.approx(1 / (1 + np.exp(-1.0)))


# --- GRU ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def seq_data(mcfg):
    """Forward returns driven by the mean of feature 0 over the last few bars."""
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=(n, 4))
    signal = pd.Series(x[:, 0]).rolling(3).mean().fillna(0).to_numpy()
    y = np.column_stack([signal + rng.normal(0, 0.5, n), 2 * signal + rng.normal(0, 1.0, n)]) * 0.01
    cfg = mcfg.modeling.sequence.model_copy(update={"max_epochs": 8, "hidden": 16, "length": 8})
    fit, cal, test = np.arange(0, 2000), np.arange(2050, 2500), np.arange(2550, 3000)
    model = SequenceModel(cfg, [0.1, 0.5, 0.9], 2, seed=0).fit(x, y, fit, cal)
    return model, x, y, test


def test_gru_learns_a_temporal_signal_with_ordered_calibrated_quantiles(seq_data):
    model, x, y, test = seq_data
    q, p = model.predict(x, test)
    assert q.shape == (len(test), 2, 3) and p.shape == (len(test), 2)
    assert (np.diff(q, axis=2) >= 0).all()  # quantiles never cross
    for j in range(2):
        assert M.accuracy((y[test, j] > 0).astype(float), p[:, j]) > 0.65
        assert 0.65 < M.coverage(y[test, j], q[:, j, 0], q[:, j, -1]) < 0.92  # nominal 0.80


def test_gru_prediction_at_a_bar_ignores_everything_after_it(seq_data):
    model, x, _, test = seq_data
    t = test[:50]
    future_changed = x.copy()
    future_changed[t[-1] + 1:] = 1e3
    a, b = model.predict(x, t), model.predict(future_changed, t)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    past_changed = x.copy()
    past_changed[t[-1] - 2] += 5.0  # teeth: the model does read its window
    assert not np.array_equal(model.predict(past_changed, t[-1:])[0], a[0][-1:])


def test_gru_scaling_uses_fit_rows_only(mcfg):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(600, 3))
    x[400:] += 50.0
    y = rng.normal(size=(600, 1)) * 0.01
    cfg = mcfg.modeling.sequence.model_copy(update={"max_epochs": 1})
    model = SequenceModel(cfg, [0.1, 0.5, 0.9], 1, 0).fit(
        x, y, np.arange(0, 300), np.arange(310, 400))
    np.testing.assert_allclose(model._mean, x[:300].mean(axis=0))


# --- tuning ---------------------------------------------------------------------------
def test_tuning_returns_valid_parameters(mcfg):
    x, y = _planted(2500)
    params, loss = tune_lgbm(x, y, 4, mcfg.modeling.tuning, mcfg.model)
    assert 50 <= params["n_estimators"] <= 400 and 4 <= params["num_leaves"] <= 63
    assert params["n_jobs"] == mcfg.model.lgbm["n_jobs"]  # non-tuned settings are kept
    assert 0 < loss < 0.69  # better than a coin on the inner validation split


def test_tuning_is_nested_inside_each_folds_fit_rows(data, mcfg, monkeypatch):
    import wintrader.models.tuning as tuning

    seen = []
    real = tuning.tune_lgbm

    def spy(x, y, *a, **k):
        seen.append(x.index.max())
        return real(x, y, *a, **k)

    monkeypatch.setattr(tuning, "tune_lgbm", spy)
    out = tuning_study(data, mcfg)
    folds = list(walk_forward_splits(len(data.x), 4, mcfg.cv))
    tuned_folds = [f for i, f in enumerate(folds) if i % mcfg.modeling.tuning.tune_every == 0]
    assert len(seen) == len(tuned_folds) == len(out["tuning_params"])
    for last, fold in zip(seen, tuned_folds, strict=True):
        assert last == data.x.index[fold.fit[-1]] < data.x.index[fold.calib[0]]
    assert {r["variant"] for r in out["models_tuning"]} == {"tuned", "default"}


# --- regime ---------------------------------------------------------------------------
def test_per_regime_models_fall_back_to_global_when_data_is_thin(data, mcfg):
    y = horizon_y(data, "4h")
    strict = mcfg.model_copy(update={"modeling": mcfg.modeling.model_copy(
        update={"regime_min_fit_rows": 10**9})})
    fallback = per_regime_predictions(data, y, 4, strict)
    assert fallback.attrs["specialised_share"] == 0.0
    from wintrader.research.common import walk_forward_direction
    plain = walk_forward_direction(data.x, y, 4, mcfg)["p_up"]
    pd.testing.assert_series_equal(fallback["p_up"], plain)
    specialised = per_regime_predictions(data, y, 4, mcfg)
    assert specialised.attrs["specialised_share"] > 0.3
    assert not specialised["p_up"].equals(fallback["p_up"])


def test_regime_study_compares_three_variants(data, mcfg):
    rows = regime_study(data, mcfg)["models_regime"]
    assert [r["variant"] for r in rows] == ["no_regime_features", "regime_as_feature",
                                            "per_regime_models"]
    assert rows[0]["feature_set_hash"] != rows[1]["feature_set_hash"]


# --- stable selection -----------------------------------------------------------------
def test_stable_features_requires_persistence_and_real_out_of_sample_use():
    tops = [["a", "b", "c"], ["a", "b", "d"], ["a", "c", "d"]]
    perms = [pd.Series({"a": 0.01, "b": 0.02, "c": -0.01}),
             pd.Series({"a": 0.01, "b": 0.01, "d": 0.0}),
             pd.Series({"a": 0.02, "c": 0.01, "d": 0.03})]
    assert stable_features(tops, perms, 0.6, 1) == ["a", "b"]  # c and d helped only once
    assert stable_features(tops[:1], perms[:1], 0.6, 1) == ["a", "b"]  # uses history so far only
    assert stable_features(tops, perms, 1.0, 2) == ["a", "c", "d"]  # too few -> current top-N


def test_dual_ranking_scores_the_shap_shortlist_by_permutation(mcfg):
    x, y = _planted(4000)
    shap, perm = rank_features_dual(x, y, 4, mcfg.selection, mcfg.model, permutation_top_k=3)
    assert set(shap.top(2)) == {"f2", "f4"} and list(perm.index) == shap.top(3)
    assert perm["f2"] > 0 and perm["f4"] > 0


def test_stable_selection_study_reports_top_features(data, mcfg):
    out = stable_selection_study(data, mcfg)
    row = out["models_stable"][0]
    assert row["n_features"] >= mcfg.modeling.stable_selection.min_features
    feats = pd.DataFrame(out["top_features"])
    assert feats["shap_top_share"].between(0, 1).all()
    assert feats["perm_positive_share"].between(0, 1).all()
    assert {"group", "timeframe", "stable_in_last_fold"} <= set(feats.columns)


# --- tracking -------------------------------------------------------------------------
def test_hashes_identify_feature_sets_and_data(data):
    assert feature_set_hash(["b", "a"]) == feature_set_hash(["a", "b"]) != feature_set_hash(["a"])
    changed = data.ohlcv.copy()
    changed.iloc[100, changed.columns.get_loc("close")] *= 1.0001
    assert data_version(data.ohlcv) == data_version(data.ohlcv.copy()) != data_version(changed)


def test_runs_are_logged_to_mlflow_with_params_metrics_and_tags(mcfg, tmp_path):
    import mlflow

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    cfg = mcfg.model_copy(update={"tracking": mcfg.tracking.model_copy(
        update={"enabled": True, "uri": uri, "experiment": "unit"})})
    rows = [{"step": "models", "variant": "lgbm_platt", "symbol": "TEST", "horizon": "4h",
             "acc": 0.51, "brier": 0.2499, "bad": float("nan"), "kind": "model",
             "feature_set_hash": "abc123"}]
    assert log_rows(rows, cfg, {"data_version": "d1"}) == 1
    runs = mlflow.search_runs(experiment_names=["unit"])
    assert len(runs) == 1
    run = runs.iloc[0]
    assert run["metrics.acc"] == 0.51 and run["metrics.brier"] == 0.2499
    assert "metrics.bad" not in runs.columns or pd.isna(run.get("metrics.bad"))
    assert run["params.variant"] == "lgbm_platt" and run["params.holdout_start"]
    assert run["tags.data_version"] == "d1" and run["tags.feature_set_hash"] == "abc123"
    assert log_rows(rows, mcfg, {}) == 0  # disabled -> nothing written


# --- end to end -----------------------------------------------------------------------
def test_model_family_study_then_sequence_then_summary(data, mcfg):
    out = models_study(data, mcfg)
    direction = pd.DataFrame(out["models_direction"])
    assert set(direction["horizon"]) == {"1h", "4h"}
    variants = set(direction["variant"])
    assert {"prior", "random_walk", "persistence", "ma_cross", "reversal", "logistic",
            "lgbm_raw", "lgbm_platt", "lgbm_isotonic", "ensemble"} == variants
    rules = direction[direction["variant"].isin(["persistence", "ma_cross", "reversal"])]
    assert rules["brier"].isna().all() and rules["acc"].notna().all()
    assert (direction.loc[direction["variant"] == "random_walk", "brier"] == 0.25).all()
    assert set(direction["kind"]) == {"model", "baseline"}
    quant = pd.DataFrame(out["models_quantile"])
    assert set(quant["variant"]) == {"lgbm_quantile", "unconditional"}
    assert quant["coverage"].between(0.6, 0.95).all()
    rel = pd.DataFrame(out["reliability"])
    assert set(rel["variant"]) == set(modeling.PROB_MODELS)
    # blend weights only exist for folds that had enough resolved history before them
    assert all(w["fold"] >= 1 for w in out["ensemble_weights"])
    # pure-noise inputs: no model family may look skilled
    models = direction[direction["kind"] == "model"]
    assert (models["brier"] > models["brier_prior"] - 0.002).all()

    seq = pd.DataFrame(sequence_study(data, mcfg)["models_sequence"])
    assert set(seq["variant"]) == {"gru", "lgbm"} and set(seq["horizon"]) == {"1h", "4h"}
    assert seq.groupby("horizon")["n_oos"].nunique().eq(1).all()  # scored on identical rows
    gru = seq[seq["variant"] == "gru"]
    assert gru["beats_lgbm"].isin([True, False]).all() and gru["pinball"].notna().all()

    rows, baselines = ablation_study(data, mcfg)
    for name, table in (("ablation", rows), ("baselines", baselines),
                        ("models_direction", out["models_direction"]),
                        ("models_sequence", seq.to_dict("records"))):
        save(table, mcfg, name)
    modeling.plot_reliability(rel, mcfg.research.results_dir / "reliability.png")
    assert (mcfg.research.results_dir / "reliability.png").stat().st_size > 5000
    table = summarize(mcfg)
    assert {"models", "sequence", "ablation"} <= set(table["step"])
    assert "prior" not in set(table["variant"]) and "lgbm" not in set(table["variant"])
    assert (table["n_trials"] == len(table)).all()
