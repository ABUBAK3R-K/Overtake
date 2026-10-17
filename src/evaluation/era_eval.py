"""Era-aware, time-respecting evaluation of the tyre model (Stage 5).

* Walk-forward by race date: a test race is only ever scored by a model trained on races that
  came before it (season, round; a sprint comes before its Grand Prix). Folds are blocks of
  consecutive races, trained on everything before the block's first race. Never a random split.
* Cold starts: the circuits of COLD_RACES (Sepang, Madrid) are removed from every training set,
  in every fold, and scored separately as true cold starts.
* Four era strategies: pooled, separate (one model per era), era_feature, finetune
  (pretrain on 2022-25, then add rounds on earlier 2026 races).
* The frozen split in configs/tyre_split.toml is not used here and is not touched.

Targets are the same wear targets as the served model (src.models.tyre.build_training_frame).
Metrics are src.evaluation.tyre_eval.summarise: curve MAE / lap MAE / lap RMSE with race-bootstrap
intervals (laps within a race share conditions, so laps are never resampled).
"""

from __future__ import annotations

import csv
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.eras import get_era
from src.evaluation.tyre_eval import summarise
from src.ingestion.session import load_race_list
from src.models.tyre import RoutedTyreModel, build_training_frame, load_config, load_lap_frame
from src.models.tyre_baselines import MeanCurveModel, ZeroModel
from src.models.tyre_era import EraRoutedTyreModel, era_code

log = logging.getLogger("overtake.evaluation.era_eval")

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO_ROOT / "experiments.csv"
COLD_RACES = ("2026_malaysia", "2026_madrid")  # Sepang and Madrid: no earlier F1 data in the library
BLOCK = {"ground_effect": 4, "reg_2026": 3}
MIN_TRAIN_ROWS = 3000
EXPERIMENT_FIELDS = ["date", "task", "model", "features", "split", "strategy", "era", "slice",
                     "metric", "value", "ci_lo", "ci_hi", "n_races", "n_laps", "note"]


def race_order() -> dict[str, float]:
    """Chronological key; a sprint is run before its Grand Prix."""
    return {r["race_id"]: r["season"] * 100 + r["round"] - (0.5 if r["format"] == "sprint" else 0.0)
            for r in load_race_list()}


def tyre_frame() -> pd.DataFrame:
    """Wear-target frame for every ingested race, tagged with order, era and format."""
    frame = build_training_frame(load_lap_frame())
    meta = {r["race_id"]: r for r in load_race_list()}
    order = race_order()
    skip = {r for r, m in meta.items() if m.get("exclude_from_models")}  # measured source-data holes
    frame = frame[frame["race_id"].isin(meta) & ~frame["race_id"].isin(skip)].copy()
    frame["order"] = frame["race_id"].map(order)
    frame["format"] = frame["race_id"].map(lambda r: meta[r]["format"])
    # the era recorded in the race list ("pre_2022" stays separate from "ground_effect"; get_era would fold it in)
    frame["era_id"] = frame["race_id"].map(lambda r: meta[r]["era"])
    frame["era_code"] = era_code(frame["race_id"])
    frame["train_weight"] = frame["race_id"].map(lambda r: float(meta[r].get("train_weight", 1.0)))
    return frame


def cold_circuits(frame: pd.DataFrame) -> set[str]:
    return set(frame.loc[frame["race_id"].isin(COLD_RACES), "circuit"])


def make_folds(frame: pd.DataFrame, era_id: str, test_season: int) -> list[list[str]]:
    """Blocks of consecutive Grand Prix of ``test_season`` (cold-start races excluded)."""
    races = (frame[(frame["era_id"] == era_id) & (frame["format"] == "race")
                   & (frame["race_id"].str[:4].astype(int) == test_season)
                   & ~frame["race_id"].isin(COLD_RACES)]
             .drop_duplicates("race_id").sort_values("order")["race_id"].tolist())
    size = BLOCK[era_id]
    return [races[i:i + size] for i in range(0, len(races), size)]


def _fit_predict(model_kind: str, strategy: str, history: pd.DataFrame, test: pd.DataFrame,
                 test_era: str, config: dict) -> np.ndarray | None:
    """Train on ``history`` under ``strategy`` and predict ``test``; None if not applicable."""
    params, max_age = config["xgboost"], config["max_age"]
    if strategy == "separate":
        history = history[history["era_id"] == test_era]
    if len(history) < MIN_TRAIN_ROWS:
        return None

    if model_kind == "zero":
        return ZeroModel().fit(history).predict_frame(test) if strategy == "pooled" else None
    if model_kind == "mean_curve":
        if strategy not in ("pooled", "separate"):
            return None
        return MeanCurveModel(max_age).fit(history).predict_frame(test)
    if model_kind == "bayes":
        if strategy not in ("pooled", "separate"):
            return None
        from src.models.tyre_bayes import BayesTyreModel
        return BayesTyreModel(config["reference_max_age"], max_age).fit(history).predict_frame(test)
    if model_kind == "xgb":
        if strategy in ("pooled", "separate"):
            return RoutedTyreModel.new(params, max_age).fit(history).predict_frame(test)
        if strategy == "era_feature":
            if history["era_code"].nunique() < 2:
                return None  # a flag that never varies in training is just the pooled model
            return EraRoutedTyreModel.new(params, max_age).fit(history).predict_frame(test)
        if strategy == "finetune":
            old, new = history[history["era_code"] == 0], history[history["era_code"] == 1]
            if test_era != "reg_2026" or old.empty:
                return None
            return EraRoutedTyreModel.new(params, max_age).fit_finetune(old, new).predict_frame(test)
    raise ValueError(f"unknown model/strategy {model_kind}/{strategy}")


MODELS = ("zero", "mean_curve", "xgb", "bayes")
STRATEGIES = ("pooled", "separate", "era_feature", "finetune")


def walk_forward(frame: pd.DataFrame, era_id: str, test_season: int, models=MODELS,
                 strategies=STRATEGIES) -> pd.DataFrame:
    config = load_config()
    cold = cold_circuits(frame)
    usable = frame[~frame["circuit"].isin(cold)]
    parts = []
    for fold_no, block in enumerate(make_folds(frame, era_id, test_season)):
        start = frame.loc[frame["race_id"] == block[0], "order"].iloc[0]
        history = usable[usable["order"] < start]
        test = usable[usable["race_id"].isin(block)]
        for m in models:
            for s in strategies:
                pred = _fit_predict(m, s, history, test, era_id, config)
                if pred is None:
                    continue
                parts.append(test.assign(pred=np.asarray(pred), model=m, strategy=s, fold=fold_no,
                                         split="walk_forward", test_era=era_id))
                log.info("%s %s fold %d/%s: %d laps", m, s, fold_no, era_id, len(test))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def cold_start(frame: pd.DataFrame, models=MODELS, strategies=STRATEGIES) -> pd.DataFrame:
    """Each cold-start race scored by models trained only on earlier races at other circuits."""
    config = load_config()
    cold = cold_circuits(frame)
    usable = frame[~frame["circuit"].isin(cold)]
    parts = []
    for race_id in COLD_RACES:
        test = frame[frame["race_id"] == race_id]
        if test.empty:
            continue
        history = usable[usable["order"] < test["order"].iloc[0]]
        for m in models:
            for s in strategies:
                pred = _fit_predict(m, s, history, test, "reg_2026", config)
                if pred is None:
                    continue
                parts.append(test.assign(pred=np.asarray(pred), model=m, strategy=s, fold=-1,
                                         split="cold_start", test_era="reg_2026"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def score(preds: pd.DataFrame, n_boot: int = 500) -> list[dict]:
    """Metric rows (model x strategy x era x slice) with race-bootstrap intervals."""
    rows = []
    if preds.empty:
        return rows
    for (split, era, model, strat), g in preds.groupby(["split", "test_era", "model", "strategy"]):
        slices = {"all": g}
        for c in sorted(g["compound"].unique()):
            slices[f"compound:{c}"] = g[g["compound"] == c]
        for circuit in sorted(g["circuit"].unique()):
            slices[f"circuit:{circuit}"] = g[g["circuit"] == circuit]
        for name, sub in slices.items():
            s = summarise(sub, n_boot=n_boot if name == "all" or name.startswith("compound") else 0)
            for metric in ("curve_mae", "lap_mae", "lap_rmse"):
                if metric not in s or not np.isfinite(s[metric]):
                    continue
                ci = s.get(f"{metric}_ci", (np.nan, np.nan))
                rows.append({"split": split, "era": era, "model": model, "strategy": strat, "slice": name,
                             "metric": metric, "value": round(float(s[metric]), 4),
                             "ci_lo": round(float(ci[0]), 4) if np.isfinite(ci[0]) else "",
                             "ci_hi": round(float(ci[1]), 4) if np.isfinite(ci[1]) else "",
                             "n_races": s["n_races"], "n_laps": s["n_laps"]})
            if name == "all":
                zero = summarise(sub.assign(pred=0.0), n_boot=0)
                rows.append({"split": split, "era": era, "model": model, "strategy": strat, "slice": name,
                             "metric": "zero_curve_mae", "value": round(float(zero["curve_mae"]), 4), "ci_lo": "", "ci_hi": "",
                             "n_races": s["n_races"], "n_laps": s["n_laps"]})
    return rows


FEATURES_BY_MODEL = {
    "zero": "none", "mean_curve": "compound,age", "bayes": "compound,age,circuit(random effect)",
    "xgb": "compound,age,circuit (seen) | compound,age (unseen)",
}


def log_experiments(rows: list[dict], task: str, note: str = "") -> None:
    """Append to experiments.csv (model, features, split, era, metric, date, ...)."""
    new = not EXPERIMENTS.exists()
    with open(EXPERIMENTS, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXPERIMENT_FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            feat = FEATURES_BY_MODEL.get(r["model"], "")
            if r["strategy"] in ("era_feature", "finetune") and r["model"] == "xgb":
                feat += " + era_code"
            w.writerow({"date": date.today().isoformat(), "task": task, "features": feat, "note": note,
                        **{k: r.get(k, "") for k in EXPERIMENT_FIELDS if k not in ("date", "task", "features", "note")}})
