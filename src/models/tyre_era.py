"""Era-aware variants of the tyre model (Stage 5 of the era upgrade).

Four ways to use the 2022-25 and 2026 data are compared (see src/evaluation/era_eval.py):

  pooled        one model, no idea which era a lap is from (the existing RoutedTyreModel)
  separate      one model per era, each trained only on its own era
  era_feature   one model with an era flag as an extra input (EraRoutedTyreModel)
  finetune      pretrain on 2022-25, then add boosting rounds on 2026 laps only
                (EraRoutedTyreModel.fit_finetune)

Only the served model's structure is reused: circuit-aware for circuits seen in training,
circuit-agnostic otherwise, no track temperature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.eras import get_era
from src.models.tyre import TyreModel
from src.preprocessing.cleaning import DRY_COMPOUNDS


class EraTyreModel(TyreModel):
    """Pooled TyreModel with an ``era_code`` input (0 = ground effect and earlier, 1 = 2026)."""

    @property
    def feature_names(self) -> list[str]:
        return [*super().feature_names, "era_code"]

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame({
            "compound": pd.Categorical(frame["compound"], categories=list(DRY_COMPOUNDS)),
            "tyre_age": frame["tyre_age_at_lap"].astype(float).clip(1, self.max_age),
            "circuit": pd.Categorical(frame["circuit"], categories=self.circuits),
            "era_code": frame["era_code"].astype(float),
        }, index=frame.index)
        return X[self.feature_names]

    def fit(self, train: pd.DataFrame, vocabulary: list[str] | None = None) -> "EraTyreModel":
        """``vocabulary`` fixes the circuit categories up front, so a later ``finetune`` on laps
        from circuits that were absent from ``train`` still lines up with the fitted trees."""
        self.use_track_temp = False
        self.circuits = sorted(vocabulary if vocabulary is not None else train["circuit"].unique())
        self.boosters = {"all": self._new_booster().fit(self._features(train), train["pace_loss"])}
        return self

    def finetune(self, extra: pd.DataFrame, n_estimators: int = 60, learning_rate: float = 0.03) -> "EraTyreModel":
        """Continue boosting from the fitted trees on ``extra`` rows only."""
        booster = self.boosters["all"]
        params = {**booster.get_params(), "n_estimators": n_estimators, "learning_rate": learning_rate}
        new = type(booster)(**params)
        new.fit(self._features(extra), extra["pace_loss"], xgb_model=booster.get_booster())
        self.boosters["all"] = new
        return self


@dataclass
class EraRoutedTyreModel:
    known: EraTyreModel
    agnostic: EraTyreModel

    @classmethod
    def new(cls, params: dict, max_age: int) -> "EraRoutedTyreModel":
        return cls(known=EraTyreModel("pooled", params, max_age, use_circuit=True, use_temp=False),
                   agnostic=EraTyreModel("pooled", params, max_age, use_circuit=False, use_temp=False))

    def fit(self, train: pd.DataFrame) -> "EraRoutedTyreModel":
        self.known.fit(train)
        self.agnostic.fit(train)
        return self

    def fit_finetune(self, pretrain: pd.DataFrame, new_era: pd.DataFrame) -> "EraRoutedTyreModel":
        """Pretrain on the old era, then continue boosting on the new era's laps only. The circuit
        vocabulary covers both eras from the start, so new-era circuits count as seen."""
        vocabulary = sorted(set(pretrain["circuit"]) | set(new_era["circuit"]))
        self.known.fit(pretrain, vocabulary=vocabulary)
        self.agnostic.fit(pretrain)
        if len(new_era):
            self.known.finetune(new_era)
            self.agnostic.finetune(new_era)
        return self

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        frame = frame.reset_index(drop=True)
        seen = frame["circuit"].isin(self.known.circuits).to_numpy()
        out = np.full(len(frame), np.nan)
        if seen.any():
            out[seen] = self.known.predict_frame(frame[seen])
        if (~seen).any():
            out[~seen] = self.agnostic.predict_frame(frame[~seen])
        return out


def era_code(race_ids: pd.Series) -> pd.Series:
    """0 for the ground-effect profile (and earlier seasons), 1 for the 2026 profile."""
    return race_ids.map(lambda r: int(get_era(r).id == "reg_2026"))
