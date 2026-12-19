"""LightGBM models: calibrated P(up), 3-class dead-zone direction, conformalised return
quantiles, volatility.

Base models are fitted on the *fit* slice. Everything that maps raw scores to calibrated
outputs (probability calibrator, conformal quantile offset, volatility bias factor) is
fitted on the later, purged *calibration* slice. Neither slice touches the test block.

Tree models need no feature scaling, so there is no scaler to leak through.
"""

from __future__ import annotations

from typing import Self

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from wintrader.config import ModelConfig

_EPS = 1e-6
_VOL_FLOOR = 1e-5
DIRECTION_CLASSES = (-1.0, 0.0, 1.0)  # down, neutral, up


def quantile_columns(quantiles: list[float]) -> list[str]:
    return [f"q{round(q * 100):02d}" for q in quantiles]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _params(cfg: ModelConfig) -> dict:
    return {**cfg.lgbm, "random_state": cfg.seed}


def calibrate(raw_cal: np.ndarray, y_cal: np.ndarray, raw: np.ndarray, method: str) -> np.ndarray:
    """Map raw scores to probabilities with a calibrator fitted on a held-out slice.
    ``method``: ``none`` | ``sigmoid`` (Platt) | ``isotonic``."""
    if method == "none" or len(np.unique(y_cal)) < 2:
        return np.clip(raw, 0.0, 1.0)
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw_cal, y_cal)
        return iso.predict(raw)
    if method == "sigmoid":
        platt = LogisticRegression(C=1e6).fit(_logit(raw_cal).reshape(-1, 1), y_cal)
        return platt.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
    raise ValueError(f"unknown calibration method: {method!r}")


class DirectionModel:
    """Binary P(up) with sigmoid or isotonic calibration."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.clf: lgb.LGBMClassifier | None = None
        self._calibrator: LogisticRegression | IsotonicRegression | None = None

    def fit(self, x_fit: pd.DataFrame, up_fit: pd.Series,
            x_cal: pd.DataFrame, up_cal: pd.Series) -> Self:
        self.clf = lgb.LGBMClassifier(**_params(self.cfg)).fit(x_fit, up_fit.astype(int))
        raw, y = self.raw(x_cal), up_cal.to_numpy()
        if len(np.unique(y)) < 2:
            self._calibrator = None  # degenerate calibration slice: keep raw scores
        elif self.cfg.calibration_method == "isotonic":
            self._calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw, y)
        else:
            self._calibrator = LogisticRegression(C=1e6).fit(_logit(raw).reshape(-1, 1), y)
        return self

    def raw(self, x: pd.DataFrame) -> np.ndarray:
        assert self.clf is not None
        return np.asarray(self.clf.predict_proba(x))[:, 1]

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        raw = self.raw(x)
        if self._calibrator is None:
            p = raw
        elif isinstance(self._calibrator, IsotonicRegression):
            p = self._calibrator.predict(raw)
        else:
            p = self._calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        return np.clip(p, 0.0, 1.0)


def _expand(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Place class-probability columns into the fixed (down, neutral, up) layout; a
    class that never appeared in the training slice gets probability zero."""
    out = np.zeros((len(proba), len(DIRECTION_CLASSES)))
    for j, c in enumerate(classes):
        out[:, DIRECTION_CLASSES.index(float(c))] = proba[:, j]
    return out


class DeadZoneModel:
    """Three-class direction (down / neutral / up), calibrated by multinomial logistic
    regression on the log-probabilities of the calibration slice."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.clf: lgb.LGBMClassifier | None = None
        self._calibrator: LogisticRegression | None = None

    def fit(self, x_fit: pd.DataFrame, dir_fit: pd.Series,
            x_cal: pd.DataFrame, dir_cal: pd.Series) -> Self:
        self.clf = lgb.LGBMClassifier(**_params(self.cfg)).fit(x_fit, dir_fit.to_numpy())
        if dir_cal.nunique() >= 2:
            self._calibrator = LogisticRegression(C=1e6, max_iter=500).fit(
                np.log(np.clip(self.raw(x_cal), _EPS, 1)), dir_cal.to_numpy()
            )
        return self

    def raw(self, x: pd.DataFrame) -> np.ndarray:
        assert self.clf is not None
        return _expand(np.asarray(self.clf.predict_proba(x)), self.clf.classes_)

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        """Calibrated probabilities, columns ``p_down``, ``p_neutral``, ``p_up``."""
        raw = self.raw(x)
        if self._calibrator is not None:
            raw = _expand(
                self._calibrator.predict_proba(np.log(np.clip(raw, _EPS, 1))),
                self._calibrator.classes_,
            )
        return pd.DataFrame(raw, index=x.index, columns=["p_down", "p_neutral", "p_up"])


class QuantileModel:
    """Quantile regressors with a conformal offset on the outer pair."""

    def __init__(self, cfg: ModelConfig, quantiles: list[float]) -> None:
        self.cfg, self.quantiles = cfg, quantiles
        self._models: list[lgb.LGBMRegressor] = []
        self._offset = 0.0

    def fit(self, x_fit: pd.DataFrame, ret_fit: pd.Series,
            x_cal: pd.DataFrame, ret_cal: pd.Series) -> Self:
        self._models = [
            lgb.LGBMRegressor(objective="quantile", alpha=q, **_params(self.cfg)).fit(x_fit, ret_fit)
            for q in self.quantiles
        ]
        # Conformalised quantile regression: shift the lowest/highest quantile by a
        # constant so the interval reaches nominal coverage on the calibration slice.
        # Coverage is only approximate on time series, so it is re-measured out of sample.
        raw, y = self._raw(x_cal), ret_cal.to_numpy()
        alpha = 1 - (self.quantiles[-1] - self.quantiles[0])
        scores = np.maximum(raw[:, 0] - y, y - raw[:, -1])
        self._offset = float(np.quantile(scores, min(1.0, (1 - alpha) * (1 + 1 / len(y)))))
        return self

    def _raw(self, x: pd.DataFrame) -> np.ndarray:
        return np.column_stack([m.predict(x) for m in self._models])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        q = self._raw(x)
        q[:, 0] -= self._offset
        q[:, -1] += self._offset
        return np.sort(q, axis=1)  # enforce non-crossing quantiles


class VolModel:
    """Forward realised volatility, modelled in logs with a bias factor from the
    calibration slice (exp of a mean log under-predicts the mean)."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._model: lgb.LGBMRegressor | None = None
        self._scale = 1.0

    def fit(self, x_fit: pd.DataFrame, vol_fit: pd.Series,
            x_cal: pd.DataFrame, vol_cal: pd.Series) -> Self:
        self._model = lgb.LGBMRegressor(**_params(self.cfg)).fit(
            x_fit, np.log(vol_fit + _VOL_FLOOR)
        )
        self._scale = float(vol_cal.mean() / max(self._raw(x_cal).mean(), _VOL_FLOOR))
        return self

    def _raw(self, x: pd.DataFrame) -> np.ndarray:
        assert self._model is not None
        return np.clip(np.exp(self._model.predict(x)) - _VOL_FLOOR, _VOL_FLOOR, None)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self._raw(x) * self._scale


class HorizonModel:
    """Everything forecast for one horizon: P(up), return quantiles, volatility."""

    def __init__(self, cfg: ModelConfig, quantiles: list[float]) -> None:
        self.quantiles = quantiles
        self.direction = DirectionModel(cfg)
        self.quantile = QuantileModel(cfg, quantiles)
        self.vol = VolModel(cfg)

    def fit(
        self, x_fit: pd.DataFrame, y_fit: pd.DataFrame, x_cal: pd.DataFrame, y_cal: pd.DataFrame
    ) -> Self:
        """``y_*`` frames have columns ``ret``, ``up``, ``vol`` (no NaNs allowed)."""
        if y_fit.isna().any().any() or y_cal.isna().any().any():
            raise ValueError("training targets contain NaN - purge is misconfigured")
        self.direction.fit(x_fit, y_fit["up"], x_cal, y_cal["up"])
        self.quantile.fit(x_fit, y_fit["ret"], x_cal, y_cal["ret"])
        self.vol.fit(x_fit, y_fit["vol"], x_cal, y_cal["vol"])
        return self

    def used_input_mask(self) -> np.ndarray:
        """Input positions used by any fitted forecast head, including missing branches."""
        models = (self.direction.clf, *self.quantile._models, self.vol._model)
        if any(model is None for model in models):
            raise ValueError("forecast input use requested for an unfitted model")
        masks = [model.booster_.feature_importance(importance_type="split") > 0
                 for model in models if model is not None]
        return np.logical_or.reduce(masks)

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(
            self.quantile.predict(x), index=x.index, columns=quantile_columns(self.quantiles)
        )
        out.insert(0, "p_up", self.direction.predict(x))
        out["vol"] = self.vol.predict(x)
        return out
