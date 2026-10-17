# Design — Overtake (Full Build)
**Technical Architecture & Interface Contracts**

Companion to `PRD.md` (defines *what*/*why*). This document defines *how*, at full scope — see `PRD.md` Section 12 for what changed from the original sprint-scoped version of this document.

---

## 1. Architecture Overview

```
FastF1 / OpenF1 (raw data, ~60-70 races, 15+ circuits)
        │
        ▼
  Ingestion Layer
        │
        ▼
  Feature Engineering + No-Leakage Guard   (shared foundation, everything below depends on this)
        │
        ├──────────────────────────────────────────────┐
        ▼                                              ▼
┌────────────────────────────┐          ┌─────────────────────────────────┐
│     PREDICTION LANE         │          │      DECISION-MAKING LANE        │
│  Tyre Degradation Model      │─predicts▶│  Race Replay Engine              │
│   (XGBoost + Bayesian state)│  pace    │   + Safety-Car "Ghost Car"       │
│  Lap-Time Model               │         │        │                         │
│   (XGBoost/GRU baseline      │         │        ▼                         │
│    + GNN interaction model)  │         │  Monte Carlo Simulation           │
│  Corner/Driver Performance    │         │        │                         │
│   Module                      │         │        ▼                         │
└────────────────────────────┘          │  Strategy Engines (3, compared)   │
                                          │   1. Exhaustive Search            │
                                          │   2. Game-Theoretic (Stackelberg) │
                                          │   3. RL Policy (DQN/PPO)          │
                                          │        │                         │
                                          │        ▼                         │
                                          │  Backtesting / Evaluation         │
                                          └─────────────────────────────────┘
                                                       │
                                                       ▼
                                         FastAPI backend (both lanes expose endpoints)
                                                       │
                                                       ▼
                                    React dashboard (Vite build) — see Section 10 for what was built
```

---

## 2. Tech Stack

| Layer | Choice |
|---|---|
| Data ingestion | FastF1 (primary, 2018+), OpenF1 (optional 2023+ supplement) |
| Storage | Parquet, queried via DuckDB |
| Tabular modeling | scikit-learn / XGBoost |
| Graph modeling | PyTorch Geometric (for the GNN interaction model) |
| RL | Stable-Baselines3 (PPO/DQN) against the project's own Monte Carlo simulator as environment |
| Simulation | Python + NumPy |
| Backend | FastAPI |
| Frontend | React + TypeScript (Vite), Tailwind v4, shadcn/Radix, Motion, TanStack Query/Table/Virtual, Zustand, React Router; charts in visx + d3 and uPlot (Plotly removed). See Section 10 |
| Packaging | Docker + docker-compose; cloud target TBD per `PRD.md` Section 13 |
| Testing | pytest |

---

## 3. Repo Structure

```
overtake/
├── data/
│   └── cache/                 # FastF1 cache
├── notebooks/
├── src/
│   ├── ingestion/              # FastF1/OpenF1 loaders
│   ├── preprocessing/          # cleaning, features, no-leakage guard
│   ├── models/
│   │   ├── tyre.py             # XGBoost + Bayesian state-space
│   │   ├── lap_time.py         # XGBoost/GRU baseline
│   │   └── lap_time_gnn.py     # graph interaction-aware model
│   ├── simulation/              # replay engine, safety-car model, Monte Carlo
│   ├── strategy/
│   │   ├── search.py            # exhaustive search baseline
│   │   ├── game_theory.py       # competitor-aware extension
│   │   └── rl_policy.py         # trained RL strategy engine
│   ├── performance/              # corner/mini-sector driver analysis
│   └── evaluation/               # backtesting across all three engines
├── backend/
├── frontend/
├── tests/
├── configs/                       # race list, hyperparameters
├── docker-compose.yml
└── README.md
```

---

## 4. Data Model

| Entity | Key fields |
|---|---|
| **Race** | race_id, circuit, season, total_laps, weather_summary |
| **Lap** | race_id, driver, lap_number, lap_time, sector_1/2/3_time, position, gap_to_leader, pit_flag |
| **TyreStint** | race_id, driver, compound, stint_start_lap, tyre_age_at_lap |
| **PitStop** | race_id, driver, lap, pit_duration, compound_before, compound_after |
| **RaceControlEvent** | race_id, lap, event_type (SC / VSC / RedFlag / YellowFlag) |
| **WeatherSnapshot** | race_id, lap, track_temp, air_temp, is_wet |
| **CornerTelemetry** | race_id, driver, lap, corner_number, min_speed, throttle_pct, brake_point, gear |

All entities key by `race_id` + `lap`/`driver`, so the no-leakage guard filters any of them consistently.

**Library flags** (per race, from the race list, additive on `/api/library`): `era`, `format` (race/sprint), `source`, `has_telemetry`, `new_circuit`, `n_cars`, and `exclude_from_models` with a `data_note` where the source has a measured hole.

---

## 5. Core Interfaces (Contracts Between Lanes)

```python
# Shared foundation
def as_of_lap(df: pd.DataFrame, lap_col: str, current_lap: int) -> pd.DataFrame:
    """Only rows with lap_col <= current_lap. Every lookup anywhere routes
    through this — including inside the GNN, RL, and game-theory code."""

# Prediction Lane
def predict_tyre_degradation(compound, age, circuit, track_temp) -> float: ...

def predict_lap_time(state: "RaceState", driver: str) -> float:
    """Baseline (XGBoost/GRU) prediction."""

@dataclass
class RaceGraph:
    lap: int
    nodes: dict[str, dict]                    # driver -> {position, tyre, pace, gap}
    edges: list[tuple[str, str, dict]]         # (driver_a, driver_b, {gap, drs_range, wake_effect})

def predict_lap_time_gnn(graph: RaceGraph) -> dict[str, float]:
    """Interaction-aware prediction for all drivers at once."""

def analyze_corner_performance(driver_telemetry, benchmark_telemetry) -> dict:
    """Per-corner time-loss breakdown vs. a benchmark lap."""

# Decision-Making Lane
@dataclass
class RaceState:
    lap: int
    positions: dict[str, int]
    gaps: dict[str, float]
    tyres: dict[str, tuple[str, int]]
    safety_car: bool

def run_monte_carlo(state: RaceState, strategy: dict, n_sims: int = 1000) -> dict: ...

def get_strategy_recommendation_search(state: RaceState) -> dict:
    """Exhaustive search baseline. All three engines below return this
    same shape — {action, tyre, expected_gain, confidence, engine} —
    so the dashboard can render any of them identically."""

def get_strategy_recommendation_gametheory(state: RaceState, rival_state: RaceState) -> dict:
    """Stackelberg-style, models rival's likely response."""

def get_strategy_recommendation_rl(state: RaceState, policy) -> dict:
    """Trained policy, same output shape as the other two engines."""
```

---

## 6. Module Design

### 6.1 Ingestion
**2025+ come from OpenF1** (see PRD §14): `src/ingestion/openf1_client.py` (throttled to 27 requests/min, atomic on-disk cache, 429 back-off) and `src/ingestion/openf1_session.py`, a duck-typed FastF1 session (`laps`, `weather_data`, `race_control_messages`, `event`, `total_laps`, `t0_date`, `car_data`). The adapter derives `Position`, `TrackStatus` (from race-control messages), `TyreLife` and `IsAccurate`, and records every correction it makes in `session.corrections`. Source quirks it handles: three different stint-boundary conventions (a pit in-lap always stays on the old set), stops with no recorded tyre change (compound left unknown, never guessed), 2026's short "VSC DEPLOYED" wording, a field-wide merged lap 1 (2026 Australia), and the Miami circuit name. Telemetry (`car_data`, ~3 MB and ~30 s per driver) is a separate resumable pass (`--skip-telemetry`). Race lists: `configs/races.toml` (frozen, 112 races) and `configs/races_2025_2026.toml` (generated by `scripts/build_race_list_2025_2026.py`), merged by `load_race_list()`.

Wrappers around FastF1's session API, one function per data type, covering the full ~60–70 race target across 15+ circuits selected deliberately for diversity (high/low degradation, street/permanent circuits, at least several wet races, at least several safety-car-heavy races).

### 6.2 Feature Engineering & No-Leakage Guard
Houses `as_of_lap()` and all derived features. Every feature function takes `current_lap` and filters through this — including the GNN's graph-construction step and the RL environment's observation function, which are easy places to accidentally leak future state if not careful.

### 6.3 Tyre Degradation Model
XGBoost regressor (compound, age, circuit, track temp, recent pace trend), compared against a Bayesian state-space model treating degradation as a latent process behind lap time — report both, and surface SHAP values in the dashboard's Model view.

### 6.4 Lap-Time Model — Baseline
XGBoost/GRU regressor, driver-independent, as the comparison point for the GNN model below. Report MAE/RMSE across circuits, not one.

### 6.5 Lap-Time Model — GNN Interaction-Aware
Each race timestep becomes a `RaceGraph` (Section 5): nodes are cars with their own state, edges encode gap/DRS-range/dirty-air relationships between nearby cars. A graph-attention or spatio-temporal GNN layer produces a pace prediction per driver that accounts for who's around them — not available to the baseline model. Compare directly against Section 6.4 on identical held-out laps; report both, honestly, even if the improvement is modest.

### 6.6 Replay Engine & Safety-Car Model
Owns `RaceState` and `advance_lap()`. Safety-car probability is an empirical lookup by circuit/race-phase built from `RaceControlEvent` data — kept simple by design, since it's a supporting model, not the project's contribution.

### 6.7 Monte Carlo Simulation
For a given state and strategy, N≥1000 forward simulations sampling noise around the pace model in use (baseline or GNN) and drawing safety-car events, aggregating into a finishing-position distribution.

### 6.8 Strategy Engine 1 — Exhaustive Search
Candidate generation (pit-lap window × compound choices) scored via Section 6.7, ranked by expected outcome. The baseline every other engine is measured against.

### 6.9 Strategy Engine 2 — Competitor-Aware Game Theory
Extends the search to jointly model a rival's likely response (Stackelberg-style: this car's best move given the rival's best response to it), rather than optimizing in isolation.

### 6.10 Strategy Engine 3 — Reinforcement Learning
A DQN or PPO policy trained with the Section 6.7 Monte Carlo simulator as its environment (race state → observation, pit/tyre decision → action, finishing performance → reward). Reuses the simulator already built for Section 6.8 rather than needing a separate one.

### 6.11 Corner/Driver-Performance Module
Segments each lap into corners using `CornerTelemetry`, compares a driver's speed/throttle/brake trace against a benchmark lap (session best or the driver's own reference), and quantifies estimated time lost per corner.

### 6.12 Backtesting
Re-runs all three strategy engines at multiple real decision points across the full dataset, comparing each against the real outcome and the best-possible hindsight strategy. This is the evidence behind the three-way comparison in `PRD.md` FR-7/FR-8 — the central experiment of the whole project.

### 6.13 API Layer

| Endpoint | Returns |
|---|---|
| `GET /api/races` | full ingested race library |
| `GET /api/replay/{race_id}/{lap}` | `RaceState` |
| `GET /api/tyre/{race_id}/{driver}/{lap}` | degradation prediction + SHAP values |
| `GET /api/lap-prediction/{race_id}/{driver}/{lap}?model=baseline\|gnn` | pace prediction from either track |
| `GET /api/strategy/{race_id}/{lap}?engine=search\|gametheory\|rl` | recommendation from the selected engine |
| `GET /api/simulation/{race_id}/{lap}` | Monte Carlo distribution |
| `GET /api/corner-analysis/{race_id}/{driver}/{lap}` | per-corner time-loss breakdown |
| `GET /api/backtest/{race_id}` | all-three-engines comparison table |

Additive endpoints added for the dashboard (the contract rows above are unchanged):

| Endpoint | Returns |
|---|---|
| `GET /api/replay/{race_id}/frames?from_lap&to_lap` | Compact `RaceState`s for a lap range, each built as of its own lap |
| `GET /api/strategy/{race_id}/{lap}/stream` | The strategy response as server-sent events, with `progress` {phase, laps done of laps left} first |
| `GET /api/simulation/{race_id}/{lap}/stream?sims&seed&batch` | Monte Carlo for every candidate plan, merged results after each batch |
| `GET /api/tyre/{race_id}/{driver}/{lap}/curves?model=xgboost\|bayes` | Wear curves; the Bayesian model adds a 90% range |
| `GET /api/telemetry-trace/{race_id}/{driver}/{lap}` | Speed, throttle, brake, gear and running gap vs the fastest lap so far |
| `GET /api/reveal/{race_id}/{driver}?after_lap` | What really happened after a lap; the only endpoint past the spoiler boundary, called only from "Reveal what happened" |
| `GET /api/track/{race_id}`, `/api/race/{race_id}/drivers`, `/api/library`, `/api/capabilities` | Circuit outline, drivers with team colours, the race library, which optional models are on disk |

Streams stop when the client disconnects. Engines take an optional `progress` callback (default `None`, results unchanged).

### 6.14 Frontend / Dashboard
Six views — **Race, Strategy, Simulation, Tyre, Driver/Corner, Model** — each fetching its own endpoint(s). The Strategy and Simulation views additionally expose the three-engine toggle (FR-7). Built to the design brief in Section 10, not a default component-library look.

---

## 7. Testing Strategy

- Unit test on `as_of_lap()` — still the single highest-value test in the repo.
- Model evaluation harness reporting MAE/RMSE for every model (tyre ×2, lap-time ×2) on a fixed multi-circuit held-out split.
- Integration test: full `run_replay()` plus all three strategy engines on one cached race, no exceptions.
- Backtest smoke test: the Section 6.12 comparison runs end-to-end on a small race subset in CI, full dataset run separately (it's expensive).

---

## 8. Deployment Design

Dockerized locally via `docker-compose up`, no live external dependency at demo time (all data pre-cached). Cloud deployment is a delivered milestone (`PRD.md` Section 8, step 10) — host TBD (`PRD.md` Section 13).

---

## 9. What's No Longer a "Future Extension"

The GNN model, RL engine, and game-theoretic strategy were previously documented here as forward-looking sketches, deliberately deferred for the 15-day sprint. They're now full module designs — Sections 6.5, 6.9, and 6.10 — built against the same interfaces that were originally kept stable specifically so this transition wouldn't require a rearchitecture. It doesn't.

---

## 10. Dashboard design, as built

The full plan, the critique that changed it, and every decision since are in `docs/ui-design-plan.md` and `docs/ui-design-log.md`. This section is the summary to hold future changes against.

**What it is for.** Someone who is not an F1 insider should understand the product in ten seconds and explore without a manual; an analyst gets the dense data one click beneath. Plain-language layers on top, numbers underneath.

**The one memorable thing: the call.** A pit board, the only inverted surface in the product (cool white `#EEF3F4` in the dark theme, Tarmac in the light one): no radius, the focus driver's team colour down its left edge, the lap stamped in the corner. It speaks in one serif sentence (Newsreader at a mid optical size), then three figures, then a plain confidence statement with a three-step meter. Everything else stays quiet so it lands.

**Colour.** Base Tarmac `#10202B` (petrol ink, chosen over the brief's `#0F1B2D` because that measured as Tailwind's slate-900), panels `#172C3A`, text `#E9EFF2` / `#97AAB7`. A designed light theme ("day paddock", Concrete `#E4EAEE`). The interactive accent is the selected driver's team colour (FastF1's per-season constants), lightened or darkened in OKLCH until it holds 3:1 on the surface it sits on. Reserved colours are never decorative and never reused: tyre compounds (always a dark disc with a compound band and letter, as Pirelli marks them), timing purple and green (text and lines only), and amber/red flags (always a flag shape with words). Lost time is never red.

**Type.** Instrument Sans for everything (its width axis gives the timing tower and timeline a condensed cut; its figures are tabular by default), Newsreader for the strategist voice only. No monospace, sentence case everywhere, no tracked caps.

**Layout.** A rail of six views (a tab bar on phones), a top bar (race, driver, engine lens, pace model, theme, help), and a lap timeline that draws only the race so far: stints in compound colour, safety-car hatching, pit marks, and an empty dashed track for laps not yet run. Race view: timing tower, circuit map, the call with the race feed beneath. No card grid, no KPI tile rows; regions are split by 1 px rules and named by a sentence.

**Spoiler boundary.** Nothing after the current lap is requested or shown, except through the labelled "Reveal what happened" control (Strategy and Tyre). Checked automatically by `frontend/scripts/verify.mjs`.

**Motion.** Seven behaviours only: the landing entrance (the circuit draws, then the board lands), cars gliding along the track, tower rows springing to new positions, the call's figures underlining when they change, simulation histograms filling batch by batch, chart lines drawing in once, and press feedback on controls. All replaced by instant changes under reduced motion.

**Honesty rules the copy follows.** Plans are compared on finishes the simulator actually measures (wins, podiums or points in 100 simulated races), never on race time, which it does not track. Wear-only arithmetic is labelled as such. Model trust numbers come from the evaluation reports at run time, not from text written once.

**Explicitly avoided**, and checked before shipping: cream background with serif and terracotta; near-black with one neon accent; identical rounded cards with soft shadows; tracked-out caps eyebrows; middle-dot meta strings; monospace as label flavour; gradient washes; per-section entrance animations; arrows on buttons.

**Measured** (October 2026): axe finds no WCAG 2.1 A/AA violations on any page in either theme. Lighthouse on the Race view: desktop performance 93, accessibility 100, best practices 100; mobile emulation performance 54 (client rendering on a slowed CPU; reaching 90 would need prerendering the shell).

## 11. Era profiles, validation and uncertainty (era upgrade)

**Era profiles.** `src/eras.py` loads `configs/eras/<name>.yaml` and deep-merges the generated `configs/eras/measured/<name>.yaml` (written by `scripts/measure_eras.py`) over it. `get_era(season_or_race_id)` is the only way code learns about regulations: pit loss (`pit_loss(circuit, safety_car)`, per circuit with shrinkage toward the era pooled value), SC/VSC rates, the overtaking aid (`drs` vs `overtake_proximity`, with an `era_channel` so the GNN edge vector keeps the two mechanisms separable), grid size, points, the mandatory-compound rule and the weak-signal threshold. A test fails on any stray `season >= 2022`-style check. `Era.unverified()` lists what is still a flagged prior.

**API additions (all additive).** `RaceState.elapsed_s`; Monte Carlo results: `race_time_mean_s`, `race_time_std_s`, `race_time_absolute`, `final_race_times`; recommendations: `n_sims`, `coin_flip`, `vs_stay_out`, `vs_runner_up`, `signal_notes`; library: the flags above. Car-telemetry endpoints answer 404 with an explanation for OpenF1-sourced races.

**Paired comparison.** Plans in a batch share random draws (common random numbers), so simulation *i* of every plan saw the same safety cars and noise. `paired_difference` returns the mean per-simulation difference in finishing position with a 95% interval; the winning plan is compared with staying out (or the runner-up when staying out wins). Simulation count is `OVERTAKE_SIMS` (default 500; 1000 measured at 32–61 s per call on the dev machine, so it is the offline setting).

**Validation.** `scripts/validate_2025_2026.py` → `docs/data-quality-2025-2026.md`; `scripts/check_openf1_fidelity.py` → `docs/openf1-fidelity.md`; `scripts/crosscheck_tracinginsights.py` → `docs/crosscheck-tracinginsights.md`.

**Evaluation protocol.** `src/evaluation/era_eval.py` (tyre) and `era_laptime.py` (lap time): walk-forward blocks by race date, history strictly earlier, cold-start circuits removed from every training set, four strategies (pooled, separate, era_feature, finetune), race-bootstrap intervals, every metric appended to `experiments.csv`. The frozen split in `configs/tyre_split.toml` is not used and not touched.

