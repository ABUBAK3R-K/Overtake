# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with this repository.

## What this is

Overtake: F1 race-strategy platform. Ingests FastF1 data into Parquet/DuckDB, trains tyre-degradation and lap-time models (XGBoost), replays a race to any lap, runs Monte Carlo simulation, recommends pit calls, and backtests them. Served by FastAPI, which also serves the dashboard: a Vite + React + TypeScript app in `frontend/`, built into `frontend/dist` (not committed). Scope docs: `PRD.md` (what), `Design.md` (how; §5 has the locked cross-lane interfaces), `overtake-15-day-sprint-plan.md` (when), `PROJECT_STATUS.md` (current progress).

## Commands

Windows dev environment; venv at `.venv`.

```bash
pip install -r requirements.txt
git config core.hooksPath .githooks          # once per clone
python -m src.ingestion.run_ingestion                 # all races in configs/races.toml (resumable, skips existing)
python -m src.ingestion.run_ingestion 2023_bahrain    # specific race(s)
python -m src.ingestion.run_ingestion --force         # rebuild existing
python scripts/build_race_list_2025_2026.py           # 2025+ race list (Jolpica calendar + OpenF1 session keys)
python -m src.ingestion.run_ingestion --skip-telemetry 2025_bahrain   # 2025+ comes from OpenF1; telemetry is a separate slow pass
python scripts/validate_2025_2026.py                  # docs/data-quality-2025-2026.md
python scripts/measure_eras.py                        # configs/eras/measured/*.yaml + docs/era-findings.md
python scripts/run_era_experiments.py                 # tyre: walk-forward by race, 4 era strategies, cold starts (resumable)
python scripts/run_era_laptime.py                     # lap time, same protocol + experimental energy proxies
python scripts/run_era_gnn.py                         # GNN vs baseline on identical held-out laps (~1.5 h)
python scripts/retrain_served_models.py               # archives, then retrains the served models on every ingested race
python scripts/run_calibration.py --seasons 2024 2025 2026 --workers 1   # reliability + Brier, docs/calibration.md
python scripts/run_full_backtest.py --seasons 2024 2025 2026 --stride 3 --workers 1   # then scripts/report_era_backtest.py
python -m src.models.tyre                    # retrain the served RoutedTyreModel (all races)
python scripts/run_tyre_eval.py              # score the frozen tyre test set (do this once, not for tuning)
python -m src.models.lap_time                # retrain lap-time model
python -m src.models.tyre_bayes              # fit + save the Bayesian tyre model the Tyre view's "with a range" uses
python scripts/validate_dataset.py           # writes configs/race_tags.json + data/processed/dataset_report.md
python scripts/build_race_list.py            # regenerates configs/races.toml
python scripts/build_track_outlines.py       # circuit outlines for the dashboard map (resumable, ~30 s/race, needs data/cache)
python scripts/build_team_colors.py          # configs/team_colors.json from FastF1's per-season constants
python -m pytest tests
python -m pytest tests/test_leakage.py::test_name   # single test
uvicorn backend.main:app --reload            # API + dashboard (serves frontend/dist)
cd frontend && npm install && npm run build  # build the dashboard; needed before uvicorn serves it
cd frontend && npm run dev                   # dashboard dev server on :5173, proxies /api to :8000
cd frontend && node scripts/verify.mjs       # a11y (axe), spoiler-boundary, keyboard and URL checks against :8000
cd frontend && node scripts/shots.mjs "/2023_bahrain/race?lap=20"   # screenshots at 1440/1024/390, both themes
cd frontend && ./scripts/shots-all.sh        # every view at every width in both themes (slow: runs real engines)
```

## Commit rule

The pre-commit hook (`.githooks/pre-commit`) **rejects any commit that does not include `PROJECT_STATUS.md`**. Update it (tick milestones, note decisions, add a Change Log line) and `git add` it every commit.

## Architecture

Pipeline: `src/ingestion` → Parquet (`data/processed/<table>/<race_id>.parquet`, one file per table per race) → DuckDB views via `src/ingestion/storage.connect()` → `src/models` (tyre, lap_time) → `src/simulation` (replay → `RaceState`, safety_car, monte_carlo) → `src/strategy/optimizer` → `src/evaluation/backtest` → `backend/main.py` (FastAPI, `/api/*`, mounts `frontend/dist` at `/`).

- **Two lanes share interfaces.** Prediction lane (ingestion, tyre, lap-time) exposes `predict_tyre_degradation(compound, age, circuit, track_temp)` and `predict_lap_time(state, driver)`; Decision lane (replay, SC, Monte Carlo, optimizer, backtest, dashboard) consumes them. Signatures are contracts in Design.md §5 — don't change them casually.
- **No-leakage rule (hard).** Every feature or state lookup must go through `src/preprocessing/leakage.as_of_lap(df, lap_col, current_lap)`; "as of lap N" means laps ≤ N only. Whole-race attributes (weather summary, race tags in `configs/race_tags.json`) are for stratifying evaluation only, never model features.
- **Race identity.** `race_id = <season>_<short_circuit_name>` is the primary key in every table; never rename an existing id. `configs/races.toml` is the versioned race list (112 races: 2022–2024 full at `train_weight` 1.0, curated 2018–2021 at 0.4); changing it changes all downstream results.
- **Ingestion** (`run_ingestion.py`): tables are `races, laps, tyres, telemetry, weather, race_control, pit_stops`. Bump `SCHEMA_VERSION` when a table's columns/meaning change so stale races re-ingest (tracked in `data/processed/manifest.json`). Handles retries and FastF1's 500 calls/hour limit (sleeps on rate limit); any new download must stay resumable. FastF1 cache lives in `data/cache/` (large).
- **Tyre model evaluation.** `configs/tyre_split.toml` is a frozen split (14 test races incl. 3 wet; Monaco/Monza/Baku held out in every era). Never tune on it or regenerate it; use the inner CV helpers in `src/evaluation/tyre_eval.py`. The served model is `RoutedTyreModel` (circuit-aware for seen circuits, circuit-agnostic for unseen; `track_temp` deliberately ignored). Wet-race numbers are unreliable (dry-compound laps only).
- **Model config** lives in `configs/models.toml`; changing it changes predictions the decision lane consumes, so retrain and note it in `PROJECT_STATUS.md`.
- **Dashboard** (`frontend/`): design plan and critique in `docs/ui-design-plan.md`, decisions log in `docs/ui-design-log.md`. Global state (race, lap, driver, engine, pace model, view) lives in a Zustand store mirrored to the URL (`/:raceId/:view?lap=&driver=&engine=&model=`). The call and Strategy view stream engine progress (`/api/strategy/.../stream`, server-sent events; streams stop when the client leaves). The simulator's `expected_time`/`final_times` are gaps to the leader, not race times: never present them as "seconds quicker to the flag". Spoiler boundary: the UI never requests a lap after the current one (`useFrame`/`useBackfillFrames` in `src/lib/queries.ts`; checked by `scripts/verify.mjs`). Reserved colours (tyres, timing purple/green, flags) are never reused for anything else.
- The GNN lap-time model has no served checkpoint (`?model=gnn` answers 503). Its era-aware version was scored against the baseline on identical held-out laps (`scripts/run_era_gnn.py`, docs/era-gnn-results.md) and lost in both eras, so none is saved. GRU/GNN scoring on the frozen split (`scripts/run_lap_time_eval.py`) has not been run.

## Era upgrade (2025 and 2026)

- **FastF1 cannot download new sessions** (F1's archive answers 401); 2025+ comes from OpenF1 via `src/ingestion/openf1_session.py`, a FastF1-shaped adapter that records every correction it makes. `configs/races.toml` stays the frozen 112 races; `configs/races_2025_2026.toml` is generated. `load_race_list()` merges both and adds `format`, `source`, `new_circuit`, `exclude_from_models`.
- **No scattered season checks.** Regulations differ in `configs/eras/*.yaml`, read through `src/eras.py` (`get_era`); every numeric entry carries provenance (measured with n and interval, or a flagged prior; `Era.unverified()`). A test fails on a stray `season >= 2022`. Measured values live in `configs/eras/measured/` (generated, do not edit). The simulator reads pit loss from the era; the safety-car pit loss stays on its prior because the measurement is weakly identified.
- **Evaluation of anything era-related is walk-forward by race, never random**; Sepang and Madrid (`COLD_RACES`) are in no training set. Do not use `configs/tyre_split.toml` for this. Runners cache each stage under `data/cache/` so a crash or an out-of-memory kill costs one stage. The dev machine has 5.9 GB of RAM: run one heavy job at a time.
- **Pooled is the served strategy.** Per-era models, an era flag and fine-tuning were worse or indistinguishable (docs/era-model-results.md, era-laptime-results.md). The GNN is worse than the baseline in both eras: `?model=gnn` stays disabled and no checkpoint exists.
- Races with a measured source hole (`exclude_from_models`, e.g. 2025 Miami) are in the library but never in training, evaluation or backtests; races whose wear targets are not identified (per-race std > 5 s) are dropped inside `build_training_frame`.
- Calls carry a paired interval (`coin_flip`, `vs_stay_out`, `signal_notes`); `OVERTAKE_SIMS` sets the simulation count (default 500).
- An older `uvicorn` on port 8000 may serve stale code: verify against your own server (`VERIFY_BASE=http://127.0.0.1:8001 VERIFY_RACE=2026_singapore node scripts/verify.mjs`).

## Working agreements (from memory)

Follow PRD.md §8 phases in order; present a short plan before each phase and a check-in (built / measured / failed) after it. Report unflattering results plainly. Extra deps approved beyond Design.md §2: torch, shap, gymnasium (Bayesian tyre model in NumPy/SciPy, no PyMC), PyYAML (the era profiles are YAML by request).
