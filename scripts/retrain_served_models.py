"""Retrain the three served models on every ingested race (2018-2026), after archiving the current ones.

Why: the Stage 5 evidence (docs/era-model-results.md, docs/era-laptime-results.md) favours the pooled strategy, so
the served models are the same pooled models, now trained on 2025-2026 as well. This changes the predictions the
simulator, optimizer, backtest and dashboard consume (note it in PROJECT_STATUS.md).

* tyre (RoutedTyreModel) and the Bayesian tyre model: as `python -m src.models.tyre` / `tyre_bayes`.
* lap time: as `python -m src.models.lap_time` but from the cached feature rows (data/cache/laptime_rows.parquet,
  built by src/evaluation/era_laptime.py) and WITHOUT scoring the frozen split.
Races with a measured source hole (exclude_from_models) and races whose wear targets are not identified are left out.
The previous model directories are copied to <dir>/archive_<date>/ first; nothing is deleted.

Usage: python scripts/retrain_served_models.py
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.era_laptime import laptime_rows  # noqa: E402
from src.ingestion.session import load_race_list  # noqa: E402
from src.models import lap_time, tyre, tyre_bayes  # noqa: E402


def archive(directory: Path) -> None:
    if not directory.exists():
        return
    target = directory / f"archive_{date.today().isoformat()}"
    if target.exists():
        return
    target.mkdir()
    for f in directory.iterdir():
        if f.is_file():
            shutil.copy2(f, target / f.name)
    print(f"archived {directory.name} -> {target.name}", flush=True)


def main() -> None:
    meta = {r["race_id"]: r for r in load_race_list()}
    excluded = {r for r, m in meta.items() if m.get("exclude_from_models")}
    laps = tyre.load_lap_frame()
    laps = laps[~laps["race_id"].isin(excluded)]
    tags = json.loads((ROOT / "configs" / "race_tags.json").read_text(encoding="utf-8"))

    for d in (tyre.MODEL_DIR, lap_time.MODEL_DIR, tyre_bayes._served_path().parent):
        archive(d)

    cfg = tyre.load_config()
    train = tyre.build_training_frame(laps, cfg)
    print(f"tyre: {len(train)} wear-target laps across {train['race_id'].nunique()} races", flush=True)
    routed = tyre.RoutedTyreModel.new(cfg["xgboost"], cfg["max_age"]).fit(train)
    routed.save(tyre.MODEL_DIR, metrics={"retrained": date.today().isoformat(),
                                         "note": "pooled routed model on all ingested races 2018-2026; held-out numbers are in docs/era-model-results.md"})
    print(f"tyre: saved routed model, {len(routed.circuits)} known circuits", flush=True)

    train["train_weight"] = train["race_id"].map(lambda r: tags[r]["train_weight"] if r in tags else 1.0)
    bayes = tyre_bayes.BayesTyreModel().fit(train)
    tyre_bayes.save(bayes)
    print(f"bayes: saved ({len(bayes.circuits)} circuits, sigma {bayes.sigma:.3f} s)", flush=True)

    rows = laptime_rows()
    model = lap_time.LapTimeModel(sc_ratio=lap_time.safety_car_ratio(laps)).fit(rows)
    model.save(lap_time.MODEL_DIR, metrics={"retrained": date.today().isoformat(), "n_rows": int(len(rows)),
                                            "n_races": int(rows["race_id"].nunique()),
                                            "note": "pooled lap-time model on all ingested races; held-out numbers are in docs/era-laptime-results.md"})
    print(f"lap time: saved ({len(rows)} rows, {rows['race_id'].nunique()} races)", flush=True)


if __name__ == "__main__":
    main()
