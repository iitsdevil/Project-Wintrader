"""Logistic-regression baseline.

Unlike trees, a linear model needs imputation and scaling. Both are estimated on the
fit slice only (inside ``fit``), never on calibration or test rows.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from wintrader.models.gbm import calibrate

_CLIP = 5.0  # standardised features are winsorised at +/- 5 sigma


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -_CLIP, _CLIP)


class LogisticModel:
    def __init__(self, c: float, seed: int) -> None:
        self.pipeline: Pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            FunctionTransformer(_clip),
            LogisticRegression(C=c, max_iter=300, random_state=seed),
        )
        self._cal: tuple[np.ndarray, np.ndarray] | None = None

    def fit(self, x_fit: pd.DataFrame, up_fit: pd.Series,
            x_cal: pd.DataFrame, up_cal: pd.Series) -> Self:
        self.pipeline.fit(x_fit.to_numpy(), up_fit.astype(int).to_numpy())
        self._cal = (self.raw(x_cal), up_cal.to_numpy())
        return self

    def raw(self, x: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(x.to_numpy())[:, 1]

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        assert self._cal is not None
        return calibrate(self._cal[0], self._cal[1], self.raw(x), "sigmoid")
