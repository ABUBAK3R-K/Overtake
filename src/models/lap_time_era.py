"""Era-aware variants of the lap-time model (Stage 5).

``EraLapTimeModel`` is the baseline XGBoost lap-time model with optional extra inputs:

* ``era_code`` (0 = ground effect and earlier, 1 = 2026), for the era_feature strategy;
* experimental energy proxies (``EXPERIMENTAL_FEATURES``): how far below the field the car's speed-trap
  readings were on the PREVIOUS lap. A hybrid car that has run out of electrical deployment loses speed
  at the end of a straight, so a persistent deficit may say something about the next lap that tyre age and
  gap do not. Previous lap only, never the lap being predicted.

``finetune`` continues boosting from fitted trees on new rows only (pretrain on 2022-25, then 2026).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.lap_time import FEATURES, XGB_PARAMS, LapTimeModel

EXPERIMENTAL_FEATURES = ["prev_st_deficit", "prev_i2_deficit"]


class EraLapTimeModel(LapTimeModel):
    def __init__(self, extra_features: list[str] | None = None, params: dict | None = None, sc_ratio: float = 1.5):
        super().__init__(params=params or XGB_PARAMS, sc_ratio=sc_ratio)
        self.features = [*FEATURES, *(extra_features or [])]

    def fit(self, rows: pd.DataFrame) -> "EraLapTimeModel":
        self.booster = xgb.XGBRegressor(**self.params, tree_method="hist", enable_categorical=True)
        self.booster.fit(rows[self.features], rows["target"])
        return self

    def finetune(self, rows: pd.DataFrame, n_estimators: int = 80, learning_rate: float = 0.03) -> "EraLapTimeModel":
        params = {**self.booster.get_params(), "n_estimators": n_estimators, "learning_rate": learning_rate}
        new = xgb.XGBRegressor(**params)
        new.fit(rows[self.features], rows["target"], xgb_model=self.booster.get_booster())
        self.booster = new
        return self

    def predict_rows(self, X: pd.DataFrame) -> np.ndarray:
        return X["ref_pace"].to_numpy() + self.booster.predict(X[self.features])
