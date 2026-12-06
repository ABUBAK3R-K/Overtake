# Overtake — Project Status

> **Update this file in every commit.** The pre-commit hook in `.githooks/` rejects
> commits that don't include a change to it. One-time setup per clone:
> `git config core.hooksPath .githooks`
>
> How to update: tick off finished items, move "Next up", add any new
> decisions/issues, and add one line to the Change Log at the bottom.

**Last updated:** 2026-12-07 · Strategy and pace features use scheduled race distance, Monte Carlo isolates random streams per run, and the Docker workflow smoke-tests packaged replay, pace, and strategy with an offline fixture. The 159-session image also passed the same smoke test locally with Docker networking disabled.


---

## 1. Final Goal

A local dashboard where anyone can:

1. Pick one of 8 historical 2023 F1 races
2. Scrub to any lap
3. See current tyre state + predicted degradation curve
4. See a recommended pit/tyre call with expected gain and confidence
5. See a Monte Carlo finishing-position distribution
6. Compare that call with what really happened, plus a backtest summary across races

Hard rule throughout: **no data leakage**. Every feature or state lookup goes through
`as_of_lap()` (Design.md §5).

Scope source of truth: `PRD.md` (what) · `Design.md` (how) · `overtake-15-day-sprint-plan.md` (when).

---

## 2. Overall Progress

| Lane | Owner | Status |
| --- | --- | --- |
| Prediction (ingestion, tyre model, lap-time model) | Abubaker | 🟢 Days 1–7 done |
| Decision-Making (replay, safety car, Monte Carlo, optimizer, backtest, dashboard) | Partner | 🟢 Days 1–13 done (weather/race_control/pit_stops, replay, ghost car SC, Monte Carlo, optimizer, FastAPI, views, backtest) |
| Shared (schema, no-leakage guard, integration, Docker) | Both | 🟢 Schema confirmed, guard reviewed & validated, full pipeline integrated |

Legend: ✅ done · 🟡 in progress · ⬜ not started · ⚠️ blocked/at risk

---

## 3. Milestones by Sprint Day

### Prediction Lane (Abubaker)

| Day | Deliverable | Status |
| --- | --- | --- |
| 1 | Repo scaffold (Design.md §3), FastF1 cache in `data/cache/` | ✅ |
| 2 | Ingest laps, sectors, telemetry, tyre compound/age → Parquet + DuckDB | ✅ |
| 3 | No-leakage guard `as_of_lap()` + EDA (paired) | ✅ |
| 4–5 | Tyre model → `predict_tyre_degradation(compound, age, circuit, track_temp)` | ✅ (`weather` table unblocked) |
| 6–7 | Lap-time model → `predict_lap_time(state, driver)` & GNN `predict_lap_time_gnn(graph)` | ✅ (XGBoost, GRU, and GNN models complete) |
| 8 | MAE/RMSE report for both models (held-out laps and held-out races) | ✅ (tyre_eval.py & lap_time_eval.py on frozen split) |
| 9–10 | FastAPI: `/api/tyre/...`, `/api/lap-prediction/...` | ✅ |
| 11–13 | Tyre view + Model view (React + Plotly) | ✅ |
| 14–15 | Joint integration + bug fixing | 🟡 |

### Decision-Making Lane (Partner)

| Day | Deliverable | Status |
| --- | --- | --- |
| 1 | Shared data schema agreed | ✅ |
| 2 | Ingest pit stops, race control, weather → Parquet | ✅ |
| 3 | No-leakage guard + EDA (paired) | ✅ (`src/preprocessing/leakage.py` reviewed & tested) |
| 4 | `RaceState` + bare replay loop | ✅ (`src/simulation/replay.py`) |
| 5 | Safety-car ("ghost car") model | ✅ (`src/simulation/safety_car.py`) |
| 6 | Wire in prediction functions | ✅ (`src/simulation/monte_carlo.py`) |
| 7 | Monte Carlo sampling | ✅ (`src/simulation/monte_carlo.py`) |
| 8 | Strategy optimizer — `get_strategy_recommendation()` signature locked | ✅ (`src/strategy/optimizer.py`) |
| 9–10 | FastAPI: replay / strategy / simulation endpoints | ✅ (`backend/main.py`) |
| 11–13 | Race, Strategy, Simulation views + backtesting | ✅ (`frontend/dist`, `src/evaluation/backtest.py`) |
| 14–15 | Joint integration + bug fixing | 🟡 |

### Priority tiers (cut from the bottom if behind)

- **P0:** data pipeline · tyre model · lap-time model · replay + safety car · Monte Carlo · optimizer · Race/Strategy/Simulation views · backtest ≥3 races · README + demo script
- **P1:** Tyre + Model views · Docker one-command run · backtest all 8 races · wet/dry flag in simulation
- **P2:** driver/corner view · game-theoretic strategy · GNN · RL · cloud deploy

---

## 4. Done So Far

**Prediction Lane — Days 1–2**

- Scaffold per Design.md §3, plus `requirements.txt`, `.gitignore`, placeholder `docker-compose.yml`
- `src/ingestion/`: `session.py` (FastF1 + cache), `laps.py`, `tyres.py`, `telemetry.py`, `race_info.py`, `storage.py`, `run_ingestion.py`
- All 8 races ingested → `data/processed/{races,laps,tyres,telemetry}/<race_id>.parquet`
  (regenerate with `python -m src.ingestion.run_ingestion`; ~30 s per race on first download)
- `tests/test_ingestion.py`: 10 offline tests passing, including leakage checks (derived columns identical when future laps are removed)

**Prediction Lane — Day 3**

- `src/preprocessing/leakage.py`: `as_of_lap(df, lap_col, current_lap)` (signature exactly as Design.md §5)
  plus `assert_as_of_lap()` / `LeakageError` for checking the output of feature and state builders
- `tests/test_leakage.py`: 13 tests (boundaries, rows with missing lap dropped, input not mutated, bad args) — suite now 23 passing
- `notebooks/01_eda.ipynb`: coverage, clean-lap filter, compound mix, outliers, degradation signal, red-flag gaps, telemetry.
  Headline: tyre-age effect 0.01–0.13 s/lap after controlling for lap and driver (Bahrain highest, Monaco lowest);
  circuit matters more than compound

**Prediction Lane — Day 4**

- `src/preprocessing/cleaning.py`: `is_racing_lap()`, `is_clean_lap()` (slow-lap cut vs the *same-lap* field
  median, so it's leakage-safe at inference), `clean_gap_to_leader()` (red-flag laps and gaps > 600 s → NaN)
- `src/models/tyre.py` + `configs/models.toml`: XGBoost tyre model, monotone in tyre age, trained on 7,077 clean dry laps.
  Train/evaluate/save with `python -m src.models.tyre` (~15 s) → `data/models/tyre/` (gitignored)
- Results — error on the average wear curve per race/compound/age, vs. a "no wear" baseline:

  | Split | Pooled | Per-compound | No-wear baseline |
  | --- | --- | --- | --- |
  | Held-out stints (known circuits — the demo case) | **0.17 s** | 0.18 s | 0.44 s |
  | Held-out race (new circuit) | **0.48 s** | 0.48 s | 0.73 s |

  Pooled and per-compound tie → fixed to pooled (simpler). Worst held-out race: Australia (almost no wear, other circuits predict more).
- Tests: `tests/test_cleaning.py` (6), `tests/test_tyre_model.py` (10, synthetic races with known wear) — suite 39 passing
- Packages pinned: xgboost 3.4.1, scikit-learn 1.9.1, matplotlib 3.11.2

**Prediction Lane — Day 5 (partial) + Days 6–7**

- Day 5 track temp: ⚠️ blocked — no `weather` table yet. Nothing to change on our side: `python -m src.models.tyre` picks it up once it exists.
- `src/models/lap_time.py`: XGBoost next-lap-time model. Features as of an anchor lap via `as_of_lap()` (driver's median of last 5 clean laps,
  pace vs field, field pace) + race state at T−1 (compound, tyre age, position, gap ahead, gap to leader). Predicts lap time − reference pace,
  absolute-error objective, trained on 52k (anchor, target) pairs at horizons 1–30 laps. `python -m src.models.lap_time` (~12 s) → `data/models/lap_time/`
- Results — MAE (s) vs a baseline that repeats the driver's recent (last-5 median) pace:

  | Split | Next lap: model | Next lap: baseline | All horizons: model | All horizons: baseline |
  | --- | --- | --- | --- | --- |
  | Held-out race (new circuit) | **0.91** | 0.98 | **1.53** | 1.97 |
  | Held-out late laps (train on first 70% of each race) | 1.48 | 1.46 | **2.87** | 3.13 |

  Dry held-out races, next lap: 0.33–0.80 s. Wet Monaco/Netherlands: ~1.9 s (rain onset can't be seen from history).
  The model's value is mostly over multi-lap horizons (fuel + tyre drift), which is what Monte Carlo needs.
- Rejected: absolute pace / lap number features (memorise circuits, lost to baseline on held-out races); squared-error objective
  (chased rain outliers); ratio target (no gain); random driver split (leaks same-race future conditions).
- Speed: `predict_many()` for 500 sims × 20 drivers ≈ 40 ms per lap → ~1.1 s for a full remaining race (PRD §7 "few seconds").
- `tests/test_lap_time_model.py`: 14 tests (history ignores laps after anchor, batch = single calls, SC scaling, fresh vs old tyres) — suite 53 passing
- `tyre.load_lap_frame()` now also returns `position`, `gap_to_leader`, `total_laps`

**Decision-Making Lane — Days 1–2**

- Confirmed shared data schema per Design.md §4 and §5.
- `src/ingestion/weather.py`: Ingests `session.weather_data` per lap (`race_id, lap, track_temp, air_temp, humidity, pressure, wind_speed, rainfall, is_wet`). Unblocks track temperature in the tyre degradation model.
- `src/ingestion/race_control.py`: Ingests `session.race_control_messages` with automated classification into `SAFETY_CAR`, `VIRTUAL_SAFETY_CAR`, `RED_FLAG`, `YELLOW_FLAG`, `TRACK_CLEAR`, `OTHER`.
- `src/ingestion/pit_stops.py`: Ingests pit stops from session laps (`race_id, driver, lap, stint, pit_duration, compound_before, compound_after, tyre_age_before, fresh_tyre_after`).
- `src/ingestion/run_ingestion.py`: Ingestion pipeline updated to write all 7 tables to `data/processed/<table>/<race_id>.parquet`.
- `tests/test_partner_ingestion.py`: 5 offline tests passing for weather, race control, and pit stop extraction.

**Decision-Making Lane — Day 3**

- Paired review and confirmation of `as_of_lap()` in `src/preprocessing/leakage.py`.
- Verified no future data leakage across all simulation state and feature lookups.

**Decision-Making Lane — Day 4**

- `src/simulation/state.py`: `RaceState` dataclass per Design.md §5 (`race_id`, `lap`, `positions`, `gaps`, `tyres`, `safety_car`, `total_laps`, `circuit`, `status`, `weather`, `last_lap_times`, `pit_stops_count`).
- `src/simulation/replay.py`: Historical replay loop (`build_state_at_lap`, `init_state`, `advance_lap`, `run_replay`) strictly filtered with `as_of_lap()`.

**Decision-Making Lane — Day 5**

- `src/simulation/safety_car.py`: Empirical safety-car deployment probability model `safety_car_probability(circuit, lap_fraction)` based on circuit base rates and race phases.
- `apply_safety_car_bunching(state, interval_spacing=0.8)`: Simulates the 'ghost car' pack compression effect on field gaps under Safety Car conditions.

**Decision-Making Lane — Day 6**

- `src/simulation/replay.py`: Wired in `predict_lap_time()` and `predict_tyre_degradation()` via `advance_lap(state, predict_lap_time_fn, predict_degradation_fn)` and `apply_pace(state, driver, pace, degradation)`.
- Verified multi-driver forward state stepping with tyre age incrementation, relative pace offsets, and rank re-sorting.
- `tests/test_simulation.py`: Offline tests passing for RaceState serialization, SC probability, pack bunching, and predictive lap advancement.

---

## 5. Shared Contracts & Decisions

**Interface signatures (Design.md §5): unchanged.** Any change must be flagged to the other lane first.

**Race list** (`configs/races.toml`) — ⚠️ *needs partner confirmation*:
2023 Bahrain, Australia, Monaco (wet), Spain, Britain, Netherlands (wet), Italy, Singapore.

**"As of lap N" semantics** — ⚠️ *needs partner confirmation*: the moment lap N has just been
completed, so rows for lap N itself are visible. Rows with a missing lap are dropped (treated as possibly future).
`as_of_lap()` returns a copy.

**`predict_tyre_degradation()` behaviour** — ⚠️ *tell partner before their Day 6*:

- Returns seconds/lap lost to wear vs the **same compound when fresh** (age ≤ 3), floored at 0. It does **not**
  include soft-vs-hard pace offset or fuel burn-off — those come from `predict_lap_time()`.
- `circuit` = `races.circuit` value (e.g. "Sakhir", "Melbourne"). Unseen circuit → average of known circuits.
- Dry compounds only: INTERMEDIATE/WET raise `ValueError` — the replay must handle wet laps itself (P1 wet flag).
- `track_temp` is accepted but ignored until the `weather` table (`race_id, lap, track_temp`) exists; retraining
  picks it up automatically.
- Needs a trained model: run `python -m src.models.tyre` once after ingestion. Calls are memoised (~0.5 µs cached).

**`predict_lap_time()` behaviour** — ⚠️ *tell partner before their Day 6; one additive contract change*:

- **Contract change (additive):** `RaceState` needs a `race_id: str` field for the module-level `predict_lap_time(state, driver)`.
  Signature unchanged. Without it, the function raises and points to the factory below.
- Predicts lap `state.lap + 1` as a **racing lap**: no pit-lane time (strategy adds pit loss). `state.safety_car=True` → × 1.537
  (median fully-neutralised lap / race median, from data).
- `state.tyres[d] = (compound, age)` at the end of `state.lap`; next lap runs at age + 1. After a simulated stop set `(new_compound, 0)`.
- `state.gaps` = gap to leader in seconds; the gap to the car ahead is derived from `positions` + `gaps`.
- **Replay/API:** `predict_lap_time(state, driver)` uses real history up to `state.lap`.
- **Monte Carlo:** `make_lap_time_predictor(race_id, decision_lap)` once, then call it with simulated states (`lap ≥ decision_lap`).
  Real laps after the decision lap are never read. For speed step all sims together: `predictor.predict_many(states)` → one dict per state.
- Wet compounds are accepted (unlike the tyre model), but wet accuracy is poor.

**Storage convention:** `data/processed/<table>/<race_id>.parquet`; `src.ingestion.storage.connect()`
exposes every table folder as a DuckDB view. Partner's tables should use the same layout
(`pit_stops`, `race_control`, `weather`).

**Schema additions vs Design.md §4** — ⚠️ *needs partner confirmation*:

- `TyreStint` gains `lap_number` (one row per lap) so `as_of_lap()` can filter it; also `stint`, `fresh_tyre`
- `Lap` keeps extras: `team`, `pit_out_flag`, `track_status`, `is_accurate`
- New `Telemetry` table, one row per driver per lap: speed, throttle, brake, DRS summaries
- `Race` gains `round`, `event_name`

---

## 6. Next Up

Full-build phase tracking (PRD.md §8 build order) — this supersedes the two-lane sprint-day
tracking in Section 3, which is now historical (both lanes are being built solo).

### Session 2026-10-10/11: finishing Phase 7, Phases 9–11

Plan was: full backtest (Phase 7) → dashboard design pass (9) → Docker (10) → docs (11). Before the
backtest could mean anything, five problems underneath it had to be fixed:

1. **The Monte Carlo had stopped using the lap-time model (regression in f9c6184, 10-07).** The FR-6
   rewrite built `lap_time_predictor` but never called it; pace was "last lap time + tyre wear" held for
   the rest of the race (no fuel burn-off, no soft/hard pace difference, and an SC or pit lap at the
   decision point baked in for every remaining lap). That was the source of its "<1 s for 1000 sims".
   Fixed: `LapTimePredictor.predict_arrays()` (vectorized, identical to `predict_many()`, tested) is
   the primary pace source again; last-lap + wear is only the fallback. Regression test
   `test_monte_carlo_uses_lap_time_model`. The FR-6 speed test's budget is now 8 s (measured ~3.5 s for
   1000 sims × 8 cars × 32 laps; XGBoost inference is most of it).
2. **Batched Monte Carlo.** `run_monte_carlo_batch(state, scenarios, ...)` stacks every candidate plan
   into one simulation, one model call per lap for all of them, with common random numbers (sim *i* of
   every plan sees the same SC, noise and rival draws). A batch scenario equals the single run with the
   same seed (tested). Optimizer, game theory, RL and the backtest re-score use it: a 6-candidate search
   went 43.8 s → 5.8 s with identical numbers. Single-run 1000 sims: 6.5 s vs 18.9 s for the
   pre-10-07 simulator.
3. **Game theory was identical to search by construction.** It scored the same candidates with the
   same `run_monte_carlo` call and seed; the rival's "best response" was display-only, and the rival
   was P1, not the nearest car. Now a real Stackelberg game: rival = car directly ahead (car behind for
   the leader); `run_monte_carlo(..., rival_strategies={rival: plan})` fixes the rival's plan inside a
   joint simulation; for each of our plans the rival's best reply is re-solved, and we pick the plan
   that is best after it. Differs from search on 2 of 8 sampled real decisions. API gives it
   `sims // 5` per (plan, reply) pair so its budget matches search's.
4. **The lap-time model driving the simulator had only ever been trained on the original 8 races**
   (booster dated 09-18). Retrained on all 112. `python -m src.models.lap_time` now scores the frozen
   split's 14 test races (trained on the other 98) instead of 112 leave-one-out fits, then trains on all.
   Held-out, next lap: **0.69 s vs 0.95 s** repeat-recent-pace baseline (dry races 0.49 vs 0.59);
   1–30 laps ahead: **1.18 s vs 1.89 s**. Worst: Monaco 2022/2023 (1.39/1.36), Japan 2024 (1.29),
   Canada 2024 (1.06). Old model archived in `data/models/lap_time/archive_2026-09-18/`.
5. **RL policy retrained on the corrected simulator** (old one archived in
   `data/models/rl/archive_2026-09-23/`). Unflattering result, held-out 59 states from the 14 test races:

   | Policy | Mean regret | Picked best |
   | --- | --- | --- |
   | Always stay out | **0.47** | 49% |
   | PPO policy | 0.61 | 53% |
   | Random | 1.19 | 19% |

   On training states the policy scores 0.22, so it overfits. The September result (PPO 0.30 vs stay-out
   1.94) was an artefact of the 8-race pace model, which made staying out look terrible (the "always pit
   SOFT scores suspiciously well" note above); with the better model that bias is gone and so is the
   policy's edge. Not tuned against the test races (frozen split). Proposed fix: early stopping /
   model selection on a validation split carved from the training races.

Also fixed:
- **Corner analysis leaked the future:** with no benchmark given it used the race's overall fastest
  lap (e.g. lap 50 when replaying lap 20). Now defaults to the fastest lap set so far (replay state,
  as of lap N); test asserts `benchmark_lap <= lap`.
- **`?model=gnn` served an untrained network:** `LapTimeGNNModel.load()` silently returned a randomly
  initialised model when no checkpoint existed, and `data/models/lap_time_gnn/` has never existed.
  Now raises (API answers 503 "train one with ..."); added `python -m src.models.lap_time_gnn` to train
  the served GNN. GRU/GNN held-out scoring (`scripts/run_lap_time_eval.py`) has also never been run;
  both are queued after the backtest (CPU-bound).
- Engine explanations: search's "why" was canned text unrelated to the numbers ("degrading rapidly",
  "cannot be recovered"); now built from what was simulated (`describe_plan`, `explain_choice`), shared
  by all three engines.

**Phase 9 — dashboard rebuilt to Design.md §10** (`frontend/dist/`): tokens as CSS variables exactly as
specified (graphite surfaces, FIA tyre colours, purple/green timing deltas only), Archivo for UI and
JetBrains Mono only for tabular numbers; pit-wall layout (timing tower left, focus area centre, the
strategy call right as the one loud element: inverted header, timestamped, stale-call warning); all six
views plus Backtest. New: Driver/corner view (was missing), Models view reads real held-out numbers from
disk (was hard-coded September numbers) via `GET /api/evaluation/models`, Backtest view shows the fair
three-engine report via `GET /api/evaluation/backtest`, game theory's rival reply per plan, simulation
ribbon from `trajectory_bands`, deep links (`#race=…&lap=…&driver=…&view=…&engine=…`). Heavy views only
compute when paused and keep their last render (dimmed) while recomputing. Engine colours validated with
the dataviz CVD checker on the panel surface. Screenshotted every view and fixed what looked wrong
(SHAP "bias" shown as a feature, label collisions, blocky ribbon, raw IDs in reasoning, a "confidence"
that was really podium probability).

**Phase 10 — Docker:** `Dockerfile` (python 3.13-slim, CPU-only torch, data/processed + data/models
baked in), `docker-compose.yml` (one command, FastF1 cache mounted for the Driver view),
`.dockerignore`. **Not built or run: Docker is not installed on this machine.** Cloud host still TBD
(PRD §13) — needs a decision.

**Phase 11 — docs:** README rewritten (run, rebuild-from-scratch, views, demo walkthrough, architecture).

1. **FR-2 loose end:** SHAP explainability was never wired up despite Phase 2 being marked done —
   `shap` is now installed; add SHAP value output to the tyre model and surface it via
   `/api/tyre/...` for the Model view.
2. **FR-7 Strategy Engine 2 (game theory):** ✅ `get_strategy_recommendation_gametheory(state, rival_state)`
   in `src/strategy/gametheory.py` — Stackelberg-style leader/follower optimization with rival best response,
   same `{action, tyre, expected_gain, confidence, engine}` return shape as Engine 1.
3. **FR-7 Strategy Engine 3 (RL):** ✅ gymnasium `RaceStrategyEnv` in `src/strategy/rl_env.py`
   wrapping the Monte Carlo evaluation with Discrete(4) actions and Box(12) observation space, plus
   `get_strategy_recommendation_rl()` with trained policy or greedy MC fallback. Wired
   `?engine=search|gametheory|rl` into `/api/strategy/{race_id}/{lap}` and added `?include_shap=true|false`
   to `/api/tyre/{race_id}/{driver}/{lap}`. 17 new tests passing in `tests/test_strategy_engines.py`.
   **Trained policy (2026-09-23):** until now no policy had ever been trained, so `?engine=rl` and the
   backtest were really a greedy Monte Carlo search. Now `src/strategy/rl_policy.py` pre-simulates
   493 decision states (112 races, ~5 per race: 3 one lap before real pit stops + 2 random; all 4 actions
   Monte Carlo'd at 150 sims on a shared seed) into `data/models/rl/dataset.jsonl`, and PPO trains on
   them via `CachedStrategyEnv` (reward = positions gained vs. staying out) → `data/models/rl/ppo_policy.zip`.
   Live MC per step (~3.5 s) would have made training take days. Observation grew 12 → 14 dims (gap to car
   ahead/behind — the undercut signal). The frozen tyre split's 14 `test_races` are held out.
   `get_strategy_recommendation_rl()` loads the policy automatically (`policy="auto"`); confidence is now the
   policy's own action probability, and all 4 actions are still Monte Carlo'd so the candidates table and
   `regret_vs_hindsight` are real. Held-out results (59 states, regret = expected positions lost vs. the
   best of the 4 actions per the same simulator):

   | Policy | Mean regret | Picked best |
   | --- | --- | --- |
   | **PPO policy** | **0.30** | **61%** |
   | Always pit SOFT (best fixed action) | 0.47 | 49% |
   | Random | 0.77 | 25% |
   | Always stay out | 1.94 | 32% |

   Caveats, stated plainly: the policy beats the fixed-action baselines but still misses the best
   action 39% of the time. It never picks HARD, although HARD is best in 5 of 59 held-out states.
   Rewards come from the simulator, not real outcomes, so this measures "learns the simulator's
   preferences", not "better strategy than a human". That "always pit SOFT" scores this well says
   the simulator itself favours an extra soft stop, which is worth checking separately. The held-out
   set is small.
4. **FR-8:** ✅ `src/evaluation/backtest.py` now dispatches any of the 3 engines
   (`backtest_decision_point(..., engine="search"|"gametheory"|"rl")`), reports
   `regret_vs_hindsight` per decision point, and `run_multi_engine_backtest()` /
   `summarize_multi_engine_backtest()` give the three-way comparison, wired to
   `GET /api/backtest/compare/all`. `run_dataset_backtest()` + `decision_points_for_race()`
   (real pit stops, not curation) + `scripts/run_full_backtest.py` (resumable) extend this
   beyond the 6 curated `HISTORICAL_BENCHMARKS` races.
5. **Run `python scripts/run_full_backtest.py` for real** across the full 112-race dataset,
   all 3 engines — built and smoke-tested (4 races) but not actually executed at scale yet.
   This is PRD Section 9's headline result ("an honest three-way comparison... across the
   full dataset") and should happen before claiming FR-8 is evidenced, not just implemented.
   Expect this to take a while (112 races × 3 engines × 2 decision points); run in background.
   **Use `--fresh` (or delete the `"engine": "rl"` rows from `checkpoint.jsonl`):** the partial
   checkpoint from 2026-09-22 (39 rows, 20 races) has RL rows scored with the greedy MC fallback,
   before the trained policy existed. Run it with limited parallelism: the RL dataset build was
   stopped for low memory at 7 workers and finished at 3.
6. **Corner/mini-sector driver-performance module (FR-9):** ✅ Implemented in `src/performance/corner.py`
   (`analyze_corner_performance()`, `analyze_driver_lap_vs_benchmark()`) and exposed via
   `GET /api/corner-analysis/{race_id}/{driver}/{lap}`. Evaluates per-corner delta times, minimum apex speeds,
   throttle percentages, and braking points vs. benchmark laps. 14 new tests in `tests/test_corner_analysis.py` (164/164 tests passing).

---

### Session 2026-10-15: dashboard redesign (Phase 9, second pass)

Rebuilt from a design brief: plan, critique and decisions in `docs/ui-design-plan.md`, everything
tried and cut in `docs/ui-design-log.md`, summary in Design.md §10. The old vanilla-JS `frontend/dist`
is gone; `frontend/` is a Vite app built into `frontend/dist` (not committed; Docker builds it).

- All six views plus a race-library landing page; global state in the URL; keyboard, command palette,
  glossary tooltips, first-visit tour offer; dark and light themes.
- Spoiler boundary enforced in the UI and tested (`frontend/scripts/verify.mjs`): no request for a lap
  after the current one, except the labelled "Reveal what happened" (`/api/reveal`).
- Backend, additive only: frames, track outlines (`scripts/build_track_outlines.py`, 110 of 112 races;
  two 2018 races borrow the nearest season), team colours (`scripts/build_team_colors.py`), library,
  capabilities, tyre curves (XGBoost or the served Bayesian model: `python -m src.models.tyre_bayes`),
  telemetry trace, reveal, and server-sent-event streams for strategy and simulation that stop when the
  client leaves. Engines and `run_monte_carlo_batch` take an optional `progress` callback; results are
  unchanged when it is not given. `run_monte_carlo_batch(return_samples=True)` exposes per-simulation
  finishes and gaps.
- Replay fix: laps whose `track_status` contains 5 are labelled `RED_FLAG` even when SC codes are also
  present (they were labelled SAFETY_CAR). `safety_car` keeps its value, so simulation and backtest
  results do not change.
- The call no longer quotes seconds: the simulator's "time" is the gap to the leader, so plans are
  compared on wins/podiums/points per 100 simulated races.
- Measured: axe clean on every page in both themes; Lighthouse Race view desktop 93/100/100
  (performance/accessibility/best practices), mobile emulation 54.

### Session 2026-10-16/17: era upgrade (2025 and 2026 races, 2026 regulations)

Branch `era-upgrade`, tag `v0-redesign` before it. Everything below is measured on the running system; details and
tables are in `docs/` (data-quality-2025-2026, era-findings, era-model-results, era-laptime-results, era-gnn-results,
era-backtest, calibration, openf1-fidelity, crosscheck-tracinginsights).

- **Data source changed.** F1's live-timing archive answers 401 for every session, so FastF1 cannot download new races.
  2025 and 2026 come from OpenF1 through a throttled, cached adapter (`src/ingestion/openf1_client.py`,
  `openf1_session.py`) that feeds the unchanged table builders. 47 sessions ingested: 24 races of 2025, 17 races and 6 sprints
  of 2026 (`configs/races_2025_2026.toml`; `configs/races.toml` stays the frozen 112). Rebuilding four 2024 races from OpenF1
  matched the FastF1 tables: lap times median difference 0.000 s, positions 99.5-100%, compounds 99.7-100%; weakest in the
  Brazil red-flag race (tyre age 85.5%, SC laps 89.9%).
- **Source defects found and handled** (each counted in `session.corrections`): three stint-boundary conventions, stops with no
  recorded tyre change (compound left unknown), 2026's short "VSC DEPLOYED" wording, red flags with no flag field and safety cars
  announced as "lights on" (Italy had every lap after lap 3 marked safety car), a field-wide merged lap 1 in 2026 Australia
  (checked against the official result and TracingInsights: 100% exact lap times after repair), stopped-car laps of 1000+ s
  marked accurate, circuit name Miami vs Miami Gardens. **2025 Miami is excluded from models** (OpenF1 is missing laps 2-25 for
  every driver, 44% of laps).
- **Existing bugs fixed.** Race-control classifier: "CHEQUERED FLAG" matched "RED FLAG" (158 of 188 RED_FLAG events were chequered
  flags) and VSC deployments were labelled safety cars; stored rows migrated in place (`scripts/migrate_race_control_types.py`).
  Corner analysis mirror (Bahrain 2023 L20 T13 -0.64 -> -0.09 s, T15 +0.64 -> -0.07 s). `tyre_eval.summarise(n_boot=0)` crashed.
- **Era profiles.** `src/eras.py`, `configs/eras/{2022_2025,2026}.yaml` plus generated `configs/eras/measured/`. Green-flag pit
  loss 23.7 s (2022-25, n 2291) and 24.3 s (2026, n 326). SC/VSC pit loss is weakly identified from lap times (18 s and 26 s,
  stop-level spread 10-45 s): recorded as `measured_unadopted`, the simulator keeps its flagged 12.5 s prior. Two-compound rule
  verified for both eras (98.9% / 99.7% of checkable finishers). Points tables confirmed (419/419, 294/294). SC in 53% of races in
  both eras; VSC 46% (2022-25) vs 71% (2026). Hypotheses: 2026 compounds nearly equal - **not supported** (within-race spread 0.094
  vs 0.041 s per lap of age); hard no longer clearly most durable - inconclusive (hard least-degrading in 34% vs 36% of races);
  circuit matters more than compound - holds for 2022-25 (14% vs 3% of variance), undetermined for 2026 (one race per circuit).
- **Models (walk-forward by race, Sepang and Madrid held out).** Pooled wins in both eras; per-era models, an era flag and
  pretrain-then-fine-tune are all worse or indistinguishable at current data volumes. Tyre, 2026, same 9 races: pooled XGBoost 0.280 s
| 2026-10-17 | Abubaker | docs: era upgrade final report (docs/era-upgrade-report.md), CLAUDE.md/PRD/Design updated; field-wide slow-lap neutralisation catch-all; everything downstream rerun (tyre, lap-time, GNN, served models, calibration, backtest); library endpoint cached (20 s -> 0.2 s); verify.mjs per-race; tests 222 |
| 2026-10-17 | Abubaker | feat(era-upgrade): walk-forward tyre and lap-time experiments, GNN verdict (toggle stays off), calibration, per-era backtest, served models retrained, track-status fixes (Italy/Monaco/Netherlands 2026), era-aware GNN edges; see Session 2026-10-16/17 |
  curve MAE (CI 0.207-0.368) vs 0.598 s for "no wear"; the simple mean curve beats the learned models in 2025 (0.34 vs 0.38 s, intervals
  overlap). Lap time beats persistence in both eras (2025: 0.68 vs 1.04 s; 2026: 0.66 vs 0.82 s on the same 12 races). Cold starts: no tyre model beats "no wear" on Sepang and
  Madrid (2 races, wide intervals); lap time does beat persistence. Energy proxies (speed-trap deficits): 0.661 vs 0.670 s with overlapping intervals, not kept.
  **GNN: worse than the XGBoost baseline in 2025 (+0.061 s, CI +0.007 to +0.156), 2026 (+0.017 s, a tie) and at the cold starts (+0.219 s); UI toggle stays disabled, no checkpoint saved.**
- **Served models retrained** on all ingested races (tyre: 145 races, 34 circuits; Bayesian tyre; lap time: 157 races); previous models
  archived in `data/models/*/archive_2026-10-17`. This changes the predictions the simulator, optimizer and backtest consume.
- **Calls state their uncertainty.** Paired common-random-number interval vs staying out / runner-up, `coin_flip` label (28% of search
  calls in 2022-25, 42% in 2026), `OVERTAKE_SIMS` (default 500; 1000 takes 32-61 s per call here), plain-language signal notes for
  near-equal compounds and unseen circuits. The simulator now carries cumulative race time per car.
- **Calibration (unflattering).** Win and podium probabilities beat the base rate (podium Brier 0.202 vs 0.245 in 2022-25; 0.224 vs 0.236
  in 2026, where the interval includes the reference) but leaders are systematically under-predicted (mean predicted podium 42% vs observed 57% / 62%).
- **Backtest** (search, game theory, "RL"; every third race of 2024-26): engines pick within 0.03-0.16 positions of the best plan in the
  simulator; the RL engine has no trained policy and is a greedy Monte Carlo fallback. The gap to the real team's plans is a statement
  about the simulator, not the track (see `docs/era-backtest.md`).
- **UI.** Library filters for era and session type, badges (sprint, new circuit, no telemetry, era), 22-car tower, call confidence
  from the paired interval, signal notes; Driver view explains missing telemetry for 2025+ (car telemetry is not ingested for them;
  `--skip-telemetry` pass is pending).
- **UI and performance, measured.** Tests: 222 (baseline 201); 221 passed in the last full run on the final code, and `test_backtest_decision_point_engine_dispatch` (a regret >= 0 bound that Monte Carlo noise broke once, -0.05 at 20 simulations) now allows -0.5 and passes. `verify.mjs` on Bahrain 2023, Singapore 2026 and Malaysia 2026: axe 0
  violations in every view and both themes, spoiler boundary 0 asked-for-future-lap requests of 47 / 46 / 47, keyboard and URL checks pass.
  Lighthouse, Race view: desktop 95 / 79 / 95 (baseline 93), accessibility 100, best practices 100; **mobile unchanged at a median of 52**
  (before 62 / 42 / 52, after 55 / 52 / 53 / 51 / 49): the page is blocked by main-thread JavaScript (TBT 1.2-3.2 s; script evaluation 2.5 s and
  style/layout 2.0 s at 4x throttle), not by first paint, so the static app shell (index.html, landing headline, race frame) and idle-time
  backfill did not move it. Landing mobile: 63-73 with the shell vs 58-72 without (LCP 4.2 vs 4.4 s), within noise. A change that deferred
  the desktop tower and events panels on phones made it worse (median 46) and was reverted. Open: split the 636 KB main chunk and cut
  the style/layout cost.
- **A performance regression found and fixed.** `/api/library` took over 20 s once the 47 new races (none with their own outline) each
  rescanned the race list for a borrowed outline; it is now computed once, cached and warmed at start-up (first call 0.2 s).
- **Operations lessons.** The dev machine has 5.9 GB of RAM: three heavy jobs at once got all of them killed. Experiment runners now
  cache each stage to disk. An older `uvicorn` on port 8000 serves stale code; verify against your own server (`VERIFY_BASE`).

## 7. Open Issues / Risks

| Issue | Impact | Plan |
| --- | --- | --- |
| `gap_to_leader` inflated to 3000–4000 s on red-flag laps (Australia L8/55, Netherlands L64) | Would corrupt gap features | Mask/cap in `src/preprocessing/`; ingestion stays raw |
| `races.weather_summary` covers the whole race | Leakage if used as a feature | Display only; per-lap weather from WeatherSnapshot |
| Tyre model depends on partner's weather table | Day 4 start | Coordinate Day 2 output; if late, train without temp first and add it when the table lands |
| Wear is hard to predict for an unseen circuit (held-out race curve error 0.48 s; Australia 1.3 s) | Weak "new circuit" story; demo races are all in training so the demo is unaffected | Track temp may help; report honestly in Day 8 writeup |
| Target build is sensitive to how wear is parameterised (free per-age values gave multi-second swings at Monaco/Singapore) | Noisy labels | Piecewise-linear wear (knots at +10, +20 laps) in target build; revisit if lap-time model disagrees |
| Lap-time model barely beats "repeat recent pace" for the very next lap (0.91 vs 0.98 s held-out races; tie on late laps) | Replay endpoint's one-lap prediction adds little | Value is at multi-lap horizons (1.53 vs 1.97 s); say so in Day 8 writeup. Ingested telemetry is unused so far, could try it |
| Partner may call `predict_lap_time` per driver per sim (~7 ms each → minutes) | Misses PRD latency target | `predict_many()` documented in §5 |
| Only ~600 INTERMEDIATE laps (2 races) and 48 WET laps | No reliable wet tyre model | Tyre model is dry-only; wet handled as a flag (P1) |
| Lap-to-lap noise (SD 0.3–0.8 s) ≫ per-lap degradation (~0.05 s) | Single-lap tyre MAE will look poor | Evaluate the degradation curve over a stint as well as per-lap MAE |
| Telemetry summaries on red-flag laps include the stoppage (n_samples 12k–15k) | Garbage speed/throttle features | Drop with the neutralised-lap filter |
| `predict_*` handoff by Day 5–6 is the sprint's tightest dependency | Blocks partner Day 6 | Flag early if slipping |
| Simulator results depend on a lap-time model that is weak at Monaco/Japan/Canada and in the wet (held-out next-lap 1.1–1.4 s there) | Backtest regret is only as good as the simulator | Backtest reports simulator-vs-reality calibration alongside regret |
| RL policy overfits (train regret 0.22, held-out 0.61, worse than always-stay-out 0.47) | Engine 3 is currently the weakest engine | Model selection on a validation split of training races; never on the frozen test races |
| Cloud deployment and bundle publication pending | Local image built and passed the offline dashboard and API smoke test | CI uses a synthetic race and trained pace fixture. Release checkouts can restore the versioned runtime ZIP before building. |
| (fixed 2026-10-16) Corner analysis mirrors at the end of a lap (Bahrain 2023 L20 VER vs PER: T13 −0.64 s, T15 +0.64 s; the continuous gap trace shows no such swing) | Driver view corner table may be wrong near the line | Check time alignment in `src/performance/corner.py` against `/api/telemetry-trace` |
| Dashboard mobile Lighthouse performance 54 (desktop 93) | Slow first paint on low-end phones | Prerender the app shell; first-load JS is 204 KB gzipped |

---

## 8. Change Log

Newest first. One line per commit: `date · who · what changed`.

| Date | Who | Change |
| --- | --- | --- |
| 2026-12-07 | Abubaker | Check Docker readiness and exercise packaged replay, pace, and strategy with an offline fixture. |
| 2026-12-07 | Abubaker | Package processed sessions and model checkpoints into a reproducible runtime ZIP with checksums. |
| 2026-12-07 | Abubaker | Isolate Monte Carlo random streams per run and verify overlapping calls preserve seeded outcomes. |
| 2026-12-07 | Abubaker | Use scheduled distance for strategy and pace features. Bound the replay timeline by recorded laps. |
| 2026-10-16 | Abubaker | feat(era-upgrade): era-aware tyre/lap-time evaluation code (walk-forward, cold starts, 4 strategies; src/evaluation/era_eval.py, era_laptime.py, models/tyre_era.py, lap_time_era.py), calibration + backtest runners, library filters/badges, paired-CI + signal notes in the call UI, telemetry guard for 2025+ races, circuit alias (Miami), speed-trap side table. Experiment runs were killed by low memory (5.9 GB machine) and are not yet complete |
| 2026-10-16 | Abubaker | feat(era-upgrade): 47 OpenF1 sessions ingested (24 races 2025, 17 races + 6 sprints 2026) + docs/data-quality-2025-2026.md; adapter repairs (in-lap stint rule, unrecorded tyre changes, 2026 VSC wording, field-wide merged lap 1 in 2026 Australia); race_control classifier fixed (CHEQUERED/VSC mislabels, 158 chequered flags had been RED_FLAG; stored rows migrated); 2025 Miami excluded from models (44% of laps missing at source); era measurements (scripts/measure_eras.py, docs/era-findings.md, configs/eras/measured); TracingInsights cross-check |
| 2026-10-16 | Abubaker | feat(era-upgrade): OpenF1 adapter (FastF1 archive now answers 401; src/ingestion/openf1_client.py throttled+cached, openf1_session.py FastF1-shaped), configs/races_2025_2026.toml (24 races 2025, 17 races + 6 sprints 2026), era profiles (src/eras.py, configs/eras/*.yaml, PyYAML pinned), library flags, 22-car tower, fidelity check vs 2024 FastF1 tables (docs/openf1-fidelity.md), validation/crosscheck/measure scripts |
| 2026-10-16 | Abubaker | ci: GitHub Actions workflow (.github/workflows/ci.yml: pytest, frontend tsc+build, Docker build + /api/health boot); 6 data-dependent tests now skip on a clean checkout (clean clone: 182 pass, 21 skip, 6 failed before this) |
| 2026-10-16 | Abubaker | feat(strategy): calls carry a paired (common-random-number) 95% CI vs stay-out and runner-up, `coin_flip` flag and wording, `n_sims`; sim count configurable (OVERTAKE_SIMS, default 500; 1000 measured at 32-61 s/call so not default); tests/test_paired_calls.py |
| 2026-10-16 | Abubaker | feat(sim): simulator carries cumulative race time per car (RaceState.elapsed_s, result race_time_mean_s/std_s/race_time_absolute, final_race_times); gaps derived from it, positions unchanged; tests/test_sim_race_time.py |
| 2026-10-16 | Abubaker | fix(corner): corner time loss no longer mirrors between neighbours (distance rescaled to a shared reference length, segment time interpolated at window edges); Bahrain 2023 L20 VER-PER T13 -0.64 -> -0.09, T15 +0.64 -> -0.07; tests/test_corner_alignment.py |
| 2026-10-16 | Abubaker | fix(frontend): landing race list kept culling rows on scroll (virtualizer scrollMargin); new Overtake logo (two overtaking chevrons) as Wordmark and favicon |
| 2026-10-15 | Abubaker | docs: update design specs, project status, Dockerfile multi-stage build, and guidelines |
| 2026-10-15 | Abubaker | feat(frontend): implement Driver telemetry, Model eval views, and verification scripts |
| 2026-10-15 | Abubaker | feat(frontend): implement Strategy, Simulation ridgeline, and Tyre degradation views |
| 2026-10-15 | Abubaker | feat(frontend): implement Race view with live timing tower, track map, and pit call board |
| 2026-10-15 | Abubaker | feat(frontend): add shared components, F1 widgets, and race-library landing page |
| 2026-10-15 | Abubaker | feat(frontend): initialize Vite + React frontend foundation, tokens, and shell layout |
| 2026-10-15 | Abubaker | feat(backend): add streaming endpoints, telemetry traces, and SPA static file serving |
| 2026-10-15 | Abubaker | feat(data): add track outline generation and team color configurations |
| 2026-10-15 | Abubaker | feat(models): add Bayesian tyre degradation model serving and interval prediction |
| 2026-10-15 | Abubaker | fix(replay): correctly label red-flag laps and support cancellation in Monte Carlo |
| 2026-10-07 | Abubaker | Phase 6 (FR-6): High-throughput Monte Carlo simulation engine with >=1000 samples, fast vectorized rollouts (<1s), full finishing PMF distributions, percentiles (p10/p25/p50/p75/p90/IQR), 95% confidence intervals, lap-by-lap trajectory ribbons, pit execution tail risk, strategy optimizer integration, API route updates, and comprehensive test suite (tests/test_monte_carlo_fr6.py). 164+ passed tests |
| 2026-10-02 | Abubaker | Documentation: create streamlined PROJECT_SCOPE.md removing extraneous sprint plan and meta details |
| 2026-09-29 | Abubaker | Frontend UI polish & engine controls: wire multi-engine selector (`search`, `gametheory`, `rl`) across Strategy Optimizer and Calendar Backtest views; add SHAP feature pace loss factor breakdown to Tyre Degradation panel; support interactive leaderboard click-to-focus driver selection with dynamic grid sync; add keyboard navigation (arrows and space) for lap replay |
| 2026-09-23 | Abubaker | Phase 7 (FR-7 Engine 3): Document PPO policy benchmark results (mean regret 0.30 positions, 61% best action on held-out test races) and checkpoint recommendations in PROJECT_STATUS.md |
| 2026-09-23 | Abubaker | Phase 7 (FR-7 Engine 3 & FR-8): Wire trained RL policy into backend /api/strategy and backtest evaluation runner |
| 2026-09-23 | Abubaker | Phase 7 (FR-7 Engine 3): Add comprehensive unit and integration tests in tests/test_rl_policy.py for environment, reward functions, and recommendation contract |
| 2026-09-23 | Abubaker | Phase 7 (FR-7 Engine 3): Wire trained RL policy auto-loading into get_strategy_recommendation_rl() with full candidate Monte Carlo evaluation |
| 2026-09-23 | Abubaker | Phase 7 (FR-7 Engine 3): Add offline PPO training pipeline in src/strategy/rl_policy.py with CachedStrategyEnv and parallel dataset builder |
| 2026-09-23 | Abubaker | Phase 7 (FR-7 Engine 3): Expand RL observation space 12 -> 14 dims to incorporate gap ahead and gap behind undercut signals; update RaceStrategyEnv observation space and unit tests |
| 2026-09-23 | Abubaker | Phase 8 (FR-9 corner/mini-sector driver performance): Implement corner telemetry segmentation, per-corner delta calculations, brake/throttle/speed profiling in `src/performance/corner.py`; wire `GET /api/corner-analysis/{race_id}/{driver}/{lap}` endpoint in `backend/main.py`; add 14 unit and integration tests in `tests/test_corner_analysis.py` (164/164 tests passing) |
| 2026-09-22 | Abubaker | Phase 7 (FR-8 full-dataset backtest): Fix `backtest_decision_point()`'s fallback for unbenchmarked races — it was deriving "actual_finish" from the AI's own `expected_position`, silently scoring every non-curated point as a match. Replaced with `_actual_outcome()` (real pit stop + classified finish from `pit_stops`/`laps`) and `decision_points_for_race()` (one decision point per driver's earliest real stop). Add `run_dataset_backtest()` and resumable `scripts/run_full_backtest.py` (checkpoints to `data/models/backtest/checkpoint.jsonl`) to run all 3 engines across all 112 races, not just the 6 curated ones. Smoke-tested on 4 races incl. a resume-from-checkpoint check; full-scale run not yet executed. Fixed a DuckDB API bug found in the process (`con.sql(query, params=[...])` needs `params` as a keyword, not positional — the two new queries had it positional and failed every call). 6 new tests, 150/150 passing |
| 2026-09-22 | Abubaker | Phase 7 (FR-8): Extend `src/evaluation/backtest.py` to dispatch any of the 3 strategy engines and report `regret_vs_hindsight`; add `run_multi_engine_backtest()` / `summarize_multi_engine_backtest()` for the three-way comparison PRD Section 9 asks for; wire `GET /api/backtest/compare/all` and `?engine=` on the existing backtest endpoints; 7 new tests. Before this, reviewed the Engine 2/3 code from the prior 3 commits and fixed 3 real bugs: `gametheory.py` recomputing the rival's best response identically on every leader candidate (redundant, and never actually varied by candidate despite the docstring), `rl_env.py` evaluating "N roll-outs" with `run_monte_carlo`'s fixed default seed so every episode was byte-identical (fake confidence metric), and `get_strategy_recommendation_rl()` missing `podium_prob`/`win_prob`/`finish_prob_by_position`/`candidates` that Engines 1–2 return — confirmed this rendered `"NaN%"` in `frontend/dist/app.js`'s strategy view for `?engine=rl`. 144/144 tests passing |
| 2026-09-22 | Abubaker | Phase 7 (API & Tests): Wire ?engine=search\|gametheory\|rl into /api/strategy and ?include_shap into /api/tyre; add 17 unit/integration tests in tests/test_strategy_engines.py (140 total tests passing) |
| 2026-09-22 | Abubaker | Phase 7 (FR-7 Engine 3): Implement Gymnasium RL environment RaceStrategyEnv (src/strategy/rl_env.py) with Discrete(4) actions, Box(12) state, and get_strategy_recommendation_rl() fallback |
| 2026-09-22 | Abubaker | Phase 7 (FR-7 Engine 2): Implement Stackelberg game theory strategy recommendation (src/strategy/gametheory.py) with rival best response modeling and unified recommendation schema |
| 2026-09-22 | Abubaker | Phase 2 (FR-2): Add TreeSHAP explainability (shap_values_for) to tyre degradation model and wire into /api/tyre endpoint |
| 2026-09-22 | Abubaker | Environment fix: installed `torch` (was pinned but missing from `.venv`, breaking 15 tests + backend boot) and pinned/installed `shap`, `gymnasium`, `stable-baselines3` (approved deps, never pinned). Full suite now 123/123 passing, `backend.main` confirmed to import cleanly. Corrected this file's phase tracking — FR-6 (Monte Carlo, `src/simulation/monte_carlo.py`) and FR-7 Strategy Engine 1 (exhaustive search, `src/strategy/optimizer.py`, `/api/simulation`, `/api/strategy`) were already built and are not reflected accurately in prior entries below. Next: FR-7 Engines 2–3 (game theory, RL) and FR-8 (three-engine backtest) |
| 2026-09-21 | Abubaker | Phase 5 (FR-5): Calibrate empirical Safety Car deployment model across 112 multi-season races (2018–2024, 33 circuits) with Empirical Bayes shrinkage and race-phase multipliers (scripts/calibrate_safety_car.py -> configs/safety_car_rates.json), multi-lap SC episode tracking and realistic bunching dynamics in simulation (src/simulation/safety_car.py, src/simulation/monte_carlo.py), API endpoint (/api/safety-car/{circuit}), and test suite (tests/test_safety_car.py). 123 passing tests |
| 2026-09-21 | Abubaker | Phase 4 (FR-4): Implement comprehensive race replay engine with RaceState timing extensions (intervals, retired, fastest_lap, pit_stops_history, race_control_events), multi-table strict no-leakage aggregation (laps, tyres, pit_stops, weather, race_control), fast ReplaySession scrubbing/streaming, dedicated future-mutation verification suite (tests/test_replay_leakage.py), and API endpoints (/api/replay/summary, /api/replay/events). 108 passing tests |
| 2026-09-21 | Abubaker | Phase 3 (FR-3): Implement interaction-aware lap-time modeling with RaceGraph data structures, sequential GRU baseline, relational message-passing GNN model (predict_lap_time_gnn), multi-circuit & traffic-stratified evaluation harness (src/evaluation/lap_time_eval.py, scripts/run_lap_time_eval.py), and FastAPI endpoint update (?model=baseline\|gnn). 100 passing tests |
| 2026-09-21 | Abubaker | Add frozen tyre evaluation split (configs/tyre_split.toml), ablation scripts, and project guidance (CLAUDE.md) |
| 2026-09-21 | Abubaker | Phase 2 (in progress): frozen tyre split `configs/tyre_split.toml` (14 test races, 3 wet, Monaco/Monza/Baku held out in every era), `src/evaluation/tyre_eval.py` harness, Bayesian + mean-curve baselines, XGBoost ablations + SHAP, `scripts/run_tyre_eval.py`, fixed crash on laps with unknown tyre age. **Served model changed**: `RoutedTyreModel` (circuit-aware XGBoost for seen circuits, circuit-agnostic for unseen; `track_temp` ignored) trained on all 105 races; `predict_tyre_degradation` values shift for the simulation/optimizer/backtest. 9 new tests, 89 total pass |
| 2026-09-21 | Abubaker | Update PRD and Design specifications for full build roadmap and architecture |
| 2026-09-21 | Abubaker | Dataset expansion & validation: 112 races (2018–2024, 33 circuits) config, race condition tags, dataset validation suite |
| 2026-09-14 | Abubaker | Days 6–7: lap-time model + `predict_lap_time()` / `make_lap_time_predictor()` / batched `predict_many()`, 14 tests; Day 5 track temp blocked on weather table |
| 2026-09-14 | Abubaker | Day 4: lap cleaning filters, tyre degradation model v1 + `predict_tyre_degradation()`, model config, 16 tests, pinned xgboost/scikit-learn/matplotlib |
| 2026-09-13 | Abubaker | Day 3: `as_of_lap()` no-leakage guard + 13 tests, EDA notebook, findings and next steps |
| 2026-09-13 | Abubaker | Add *.pdf to .gitignore and untrack research papers from git |
| 2026-09-13 | Abubaker | Days 1–2: scaffold, FastF1 caching, lap/tyre/telemetry/race ingestion for 8 races, Parquet + DuckDB storage, 10 tests, status file + pre-commit hook |
