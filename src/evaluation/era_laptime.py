"""Era-aware, walk-forward evaluation of the lap-time baseline (Stage 5), plus the experimental energy proxies.

Same protocol as src/evaluation/era_eval.py (blocks of consecutive races, trained only on earlier races,
Sepang and Madrid never in training, never a random split) applied to the lap-time model. The simple baseline
to beat is "persistence": predict the driver's reference pace (median of their last five clean laps).

Errors are seconds. Intervals resample races, since laps within a race share conditions.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.eras import get_era
from src.evaluation.era_eval import BLOCK, COLD_RACES, MIN_TRAIN_ROWS, race_order
from src.ingestion.session import PROCESSED_DIR, load_race_list
from src.models.lap_time import build_training_rows
from src.models.lap_time_era import EXPERIMENTAL_FEATURES, EraLapTimeModel
from src.models.tyre import load_lap_frame
from src.models.tyre_era import era_code

log = logging.getLogger("overtake.evaluation.era_laptime")
CACHE = PROCESSED_DIR.parent / "cache" / "laptime_rows_scheduled_distance.parquet"


def laptime_rows(refresh: bool = False) -> pd.DataFrame:
    """(anchor, target-lap) feature rows for every race that models may use, tagged with order / era."""
    meta = {r["race_id"]: r for r in load_race_list()}
    if CACHE.exists() and not refresh:
        rows = pd.read_parquet(CACHE)
    else:
        laps = load_lap_frame()
        laps = laps[laps["race_id"].isin(meta) & ~laps["race_id"].map(lambda r: bool(meta[r].get("exclude_from_models")))]
        rows = build_training_rows(laps)
        rows["circuit"] = rows["race_id"].map(laps.drop_duplicates("race_id").set_index("race_id")["circuit"])
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(CACHE, index=False)
    order = race_order()
    rows = rows[rows["race_id"].isin(meta)].copy()
    rows["order"] = rows["race_id"].map(order)
    rows["format"] = rows["race_id"].map(lambda r: meta[r]["format"])
    rows["era_id"] = rows["race_id"].map(lambda r: meta[r]["era"])
    rows["era_code"] = era_code(rows["race_id"])
    return rows


def add_energy_proxies(rows: pd.DataFrame) -> pd.DataFrame:
    """prev_st_deficit / prev_i2_deficit: the driver's speed-trap and intermediate-2 speed on lap T-1 minus
    the field median on that lap (km/h). NaN where the source has no reading (and for all pre-2025 races)."""
    parts = []
    for path in sorted((PROCESSED_DIR / "speed_traps").glob("*.parquet")):
        d = pd.read_parquet(path)
        for col in ("st", "i2"):
            ok = d[col].where(d[col] > 150)  # drops 0 / stopped-car readings
            d[f"{col}_def"] = ok - ok.groupby(d["lap_number"]).transform("median")
        d["lap_number"] = d["lap_number"] + 1  # becomes the lap being predicted: only lap T-1 is used
        parts.append(d[["race_id", "driver", "lap_number", "st_def", "i2_def"]])
    prox = pd.concat(parts, ignore_index=True).rename(columns={"st_def": "prev_st_deficit", "i2_def": "prev_i2_deficit"})
    return rows.merge(prox, on=["race_id", "driver", "lap_number"], how="left")


def _history(rows: pd.DataFrame, block: list[str]) -> pd.DataFrame:
    cold = set(rows.loc[rows["race_id"].isin(COLD_RACES), "circuit"])
    start = rows.loc[rows["race_id"] == block[0], "order"].iloc[0]
    return rows[(rows["order"] < start) & ~rows["circuit"].isin(cold)]


def fit_predict(strategy: str, history: pd.DataFrame, test: pd.DataFrame, test_era: str,
                extra: list[str] | None = None) -> np.ndarray | None:
    if strategy == "separate":
        history = history[history["era_id"] == test_era]
    if len(history) < MIN_TRAIN_ROWS:
        return None
    if strategy in ("pooled", "separate"):
        return EraLapTimeModel(extra).fit(history).predict_rows(test)
    if strategy == "era_feature":
        if history["era_code"].nunique() < 2:
            return None
        return EraLapTimeModel(["era_code", *(extra or [])]).fit(history).predict_rows(test)
    if strategy == "finetune":
        old, new = history[history["era_code"] == 0], history[history["era_code"] == 1]
        if test_era != "reg_2026" or old.empty:
            return None
        model = EraLapTimeModel(extra).fit(old)
        return (model.finetune(new) if len(new) else model).predict_rows(test)
    raise ValueError(strategy)


def make_blocks(rows: pd.DataFrame, era_id: str, season: int) -> list[list[str]]:
    races = (rows[(rows["era_id"] == era_id) & (rows["format"] == "race") & (rows["race_id"].str[:4].astype(int) == season)
                  & ~rows["race_id"].isin(COLD_RACES)].drop_duplicates("race_id").sort_values("order")["race_id"].tolist())
    return [races[i:i + BLOCK[era_id]] for i in range(0, len(races), BLOCK[era_id])]


def walk_forward(rows: pd.DataFrame, era_id: str, season: int,
                 strategies=("pooled", "separate", "era_feature", "finetune")) -> pd.DataFrame:
    parts = []
    for fold, block in enumerate(make_blocks(rows, era_id, season)):
        hist, test = _history(rows, block), rows[rows["race_id"].isin(block)]
        parts.append(test.assign(pred=test["ref_pace"].to_numpy(), model="persistence", strategy="pooled", fold=fold,
                                 split="walk_forward", test_era=era_id))
        for s in strategies:
            pred = fit_predict(s, hist, test, era_id)
            if pred is not None:
                parts.append(test.assign(pred=pred, model="xgb", strategy=s, fold=fold, split="walk_forward", test_era=era_id))
                log.info("lap-time xgb %s fold %d/%s", s, fold, era_id)
    return pd.concat(parts, ignore_index=True)


def cold_start(rows: pd.DataFrame, strategies=("pooled", "separate", "era_feature", "finetune")) -> pd.DataFrame:
    parts = []
    cold = set(rows.loc[rows["race_id"].isin(COLD_RACES), "circuit"])
    for race in COLD_RACES:
        test = rows[rows["race_id"] == race]
        if test.empty:
            continue
        hist = rows[(rows["order"] < test["order"].iloc[0]) & ~rows["circuit"].isin(cold)]
        parts.append(test.assign(pred=test["ref_pace"].to_numpy(), model="persistence", strategy="pooled", fold=-1,
                                 split="cold_start", test_era="reg_2026"))
        for s in strategies:
            pred = fit_predict(s, hist, test, "reg_2026")
            if pred is not None:
                parts.append(test.assign(pred=pred, model="xgb", strategy=s, fold=-1, split="cold_start", test_era="reg_2026"))
    return pd.concat(parts, ignore_index=True)


def _per_race(p: pd.DataFrame) -> pd.DataFrame:
    err = (p["pred"] - p["lap_time"]).abs()
    one = p["horizon"] == 1
    return pd.DataFrame({"race_id": p["race_id"], "abs": err, "sq": err ** 2, "abs1": err.where(one), "one": one.astype(float)}
                        ).groupby("race_id").agg(abs=("abs", "sum"), sq=("sq", "sum"), n=("abs", "size"),
                                                 abs1=("abs1", "sum"), n1=("one", "sum"))


def _reduce(s: pd.DataFrame) -> dict:
    n, n1 = s["n"].sum(), s["n1"].sum()
    return {"mae": s["abs"].sum() / n, "rmse": float(np.sqrt(s["sq"].sum() / n)), "mae_h1": s["abs1"].sum() / n1 if n1 else np.nan}


def score(preds: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> list[dict]:
    rng, rows = np.random.default_rng(seed), []
    for (split, era, model, strat), g in preds.groupby(["split", "test_era", "model", "strategy"]):
        slices = {"all": g, **{f"compound:{c}": g[g["compound"] == c] for c in ("SOFT", "MEDIUM", "HARD")},
                  **{f"circuit:{c}": g[g["circuit"] == c] for c in sorted(g["circuit"].unique())}}
        for name, sub in slices.items():
            if sub.empty:
                continue
            sums = _per_race(sub)
            point = _reduce(sums)
            ci = {}
            if name == "all" and len(sums) > 1 and n_boot:
                vals, cols = sums.to_numpy(), list(sums.columns)
                boots = pd.DataFrame([_reduce(pd.DataFrame(vals[rng.integers(0, len(vals), len(vals))], columns=cols))
                                      for _ in range(n_boot)])
                ci = {m: (float(boots[m].quantile(.025)), float(boots[m].quantile(.975))) for m in ("mae", "rmse", "mae_h1")}
            for m, v in point.items():
                if np.isfinite(v):
                    lo, hi = ci.get(m, ("", ""))
                    rows.append({"split": split, "era": era, "model": model, "strategy": strat, "slice": name, "metric": m,
                                 "value": round(float(v), 4), "ci_lo": round(lo, 4) if lo != "" else "",
                                 "ci_hi": round(hi, 4) if hi != "" else "", "n_races": int(len(sums)), "n_laps": int(len(sub))})
    return rows


def energy_proxy_experiment(rows: pd.DataFrame, n_boot: int = 500) -> list[dict]:
    """EXPERIMENTAL. 2026 walk-forward, trained only on races that have speed-trap readings (2025+), with and
    without the proxy features. Kept only if it lowers held-out error with a margin the intervals support."""
    rows = add_energy_proxies(rows)
    rows = rows[rows["race_id"].str[:4].astype(int) >= 2025]
    out = []
    for variant, extra in (("without_proxies", None), ("with_proxies", EXPERIMENTAL_FEATURES)):
        parts = []
        for fold, block in enumerate(make_blocks(rows, "reg_2026", 2026)):
            hist, test = _history(rows, block), rows[rows["race_id"].isin(block)]
            pred = fit_predict("pooled", hist, test, "reg_2026", extra)
            if pred is not None:
                parts.append(test.assign(pred=pred, model=f"xgb_{variant}", strategy="pooled", fold=fold,
                                         split="walk_forward", test_era="reg_2026"))
        if parts:
            out += score(pd.concat(parts, ignore_index=True), n_boot=n_boot)
    return out
