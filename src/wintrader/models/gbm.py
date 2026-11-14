"""Per-horizon LightGBM bundle: calibrated P(up), conformalised return quantiles, volatility.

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


def quantile_columns(quantiles: list[float]) -> list[str]:
    return [f"q{round(q * 100):02d}" for q in quantiles]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class HorizonModel:
    def __init__(self, cfg: ModelConfig, quantiles: list[float]) -> None:
        self.cfg = cfg
        self.quantiles = quantiles
        self._params = {**cfg.lgbm, "random_state": cfg.seed}
        self._clf: lgb.LGBMClassifier | None = None
        self._calibrator: LogisticRegression | IsotonicRegression | None = None
        self._q_models: list[lgb.LGBMRegressor] = []
        self._conformal_offset = 0.0
        self._vol_model: lgb.LGBMRegressor | None = None
        self._vol_scale = 1.0

    # --- fitting -------------------------------------------------------------
    def fit(
        self, x_fit: pd.DataFrame, y_fit: pd.DataFrame, x_cal: pd.DataFrame, y_cal: pd.DataFrame
    ) -> Self:
        """``y_*`` frames have columns ``ret``, ``up``, ``vol`` (no NaNs allowed)."""
        if y_fit.isna().any().any() or y_cal.isna().any().any():
            raise ValueError("training targets contain NaN - purge is misconfigured")

        self._clf = lgb.LGBMClassifier(**self._params).fit(x_fit, y_fit["up"].astype(int))
        self._fit_calibrator(self._raw_proba(x_cal), y_cal["up"].to_numpy())

        self._q_models = [
            lgb.LGBMRegressor(objective="quantile", alpha=q, **self._params).fit(x_fit, y_fit["ret"])
            for q in self.quantiles
        ]
        self._fit_conformal(self._raw_quantiles(x_cal), y_cal["ret"].to_numpy())

        self._vol_model = lgb.LGBMRegressor(**self._params).fit(
            x_fit, np.log(y_fit["vol"] + _VOL_FLOOR)
        )
        raw_vol = self._raw_vol(x_cal)
        self._vol_scale = float(y_cal["vol"].mean() / max(raw_vol.mean(), _VOL_FLOOR))
        return self

    def _fit_calibrator(self, raw: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            self._calibrator = None  # degenerate calibration slice: keep raw scores
        elif self.cfg.calibration_method == "isotonic":
            self._calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw, y)
        else:
            self._calibrator = LogisticRegression(C=1e6).fit(_logit(raw).reshape(-1, 1), y)

    def _fit_conformal(self, raw_q: np.ndarray, y: np.ndarray) -> None:
        """Conformalised quantile regression on the outer pair of quantiles.

        Shifts the lowest/highest quantile by a constant so the interval reaches its
        nominal coverage on the calibration slice. Coverage is only approximate on
        time series (no exchangeability), so it is re-measured out of sample.
        """
        alpha = 1 - (self.quantiles[-1] - self.quantiles[0])
        scores = np.maximum(raw_q[:, 0] - y, y - raw_q[:, -1])
        level = min(1.0, (1 - alpha) * (1 + 1 / len(y)))
        self._conformal_offset = float(np.quantile(scores, level))

    # --- prediction ----------------------------------------------------------
    def _raw_proba(self, x: pd.DataFrame) -> np.ndarray:
        assert self._clf is not None
        return self._clf.predict_proba(x)[:, 1]

    def _raw_quantiles(self, x: pd.DataFrame) -> np.ndarray:
        return np.column_stack([m.predict(x) for m in self._q_models])

    def _raw_vol(self, x: pd.DataFrame) -> np.ndarray:
        assert self._vol_model is not None
        return np.clip(np.exp(self._vol_model.predict(x)) - _VOL_FLOOR, _VOL_FLOOR, None)

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        raw = self._raw_proba(x)
        if self._calibrator is None:
            p_up = raw
        elif isinstance(self._calibrator, IsotonicRegression):
            p_up = self._calibrator.predict(raw)
        else:
            p_up = self._calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]

        q = self._raw_quantiles(x)
        q[:, 0] -= self._conformal_offset
        q[:, -1] += self._conformal_offset
        q = np.sort(q, axis=1)  # enforce non-crossing quantiles

        out = pd.DataFrame(q, index=x.index, columns=quantile_columns(self.quantiles))
        out.insert(0, "p_up", np.clip(p_up, 0.0, 1.0))
        out["vol"] = self._raw_vol(x) * self._vol_scale
        return out
