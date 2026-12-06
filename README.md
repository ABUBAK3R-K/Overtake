# Overtake

An F1 race-strategy platform. It replays 153 historical Grands Prix and six sprints (2018–2026) lap by lap, predicts tyre wear and lap times, and simulates the rest of the race thousands of times. It can ask three engines for a pit call: search, game theory with a rival's best reply, and PPO when its checkpoint is available.

Everything a model sees at lap N comes from laps ≤ N only (`src/preprocessing/leakage.as_of_lap`). That rule has tests.

**Current progress:** [`PROJECT_STATUS.md`](PROJECT_STATUS.md). **Scope:** [`PRD.md`](PRD.md) (what) · [`Design.md`](Design.md) (how).

## Run it

With Docker, put the processed race data and checkpoints in the checkout before building.
For a clean checkout, extract the runtime ZIP made from the matching release's populated
workspace. Compare the archive SHA-256 with the value provided alongside the ZIP.

```bash
python -m zipfile -e /path/to/overtake-runtime-v1.zip .
docker compose up --build -d --wait
python scripts/smoke_runtime.py
```

The smoke test checks readiness, loads the library, replays Bahrain 2023, predicts the next
lap with the served pace checkpoint, and calculates a search pit call. The dashboard is at
http://localhost:8000. The Driver view for older races also needs the FastF1 cache.

Create the ZIP from a populated workspace with:

```bash
python scripts/package_runtime_data.py data/bundles/overtake-runtime-v1.zip
```

The ZIP contains processed sessions, model checkpoints, available evaluation reports and a
per-file SHA-256 manifest. Raw source caches and archived training runs stay in the source workspace.

Or locally (Python 3.13):

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows; .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
git config core.hooksPath .githooks              # pre-commit hook: every commit updates PROJECT_STATUS.md
uvicorn backend.main:app                         # http://localhost:8000
```

Rebuilding from source takes hours and requires the historical FastF1 cache for 2018–2024:

```bash
python -m src.ingestion.run_ingestion --skip-telemetry  # configured sessions -> Parquet
python scripts/validate_dataset.py        # race tags + dataset report
python scripts/calibrate_safety_car.py    # safety-car rates per circuit
python -m src.models.tyre                 # tyre-wear model
python -m src.models.lap_time             # lap-time model (scores the frozen test races, then trains on all)
python -m src.strategy.rl_policy all      # RL policy: simulate training states, train PPO, evaluate
python scripts/run_full_backtest.py       # three-engine backtest over every race
python -m pytest tests
```

## The dashboard

A pit-wall layout: timing tower on the left, the active view in the middle, the strategy call on the right.

| View | What it shows |
| --- | --- |
| Race | Gap to the leader, pit stops and race-control messages so far |
| Strategy | Every plan the chosen engine simulated, with expected finish and its uncertainty; for game theory, the rival's best reply to each plan |
| Simulation | Finishing-position distribution and position band through the remaining laps, for any plan you type in |
| Tyres | Predicted wear curves and a SHAP breakdown of the current wear prediction |
| Driver | Corner-by-corner time lost against the fastest lap set so far |
| Models | Held-out accuracy of every model, baselines included |
| Backtest | The three engines and the real teams compared on regret |

Any state is a link: `http://localhost:8000/#race=2023_bahrain&lap=20&driver=LEC&view=strategy&engine=gametheory`.

### Demo walkthrough

1. 2023 Bahrain, lap 20, LEC, Strategy view. Ask for a call with **Search**, then switch to **Game theory**. The table now shows what VER would do in reply to each plan.
2. Same lap, **Simulation**: try "Pit on lap 30 for Hard" against "No further stop".
3. **Tyres** for the wear curve and why the model predicts it; **Driver** for the corner where LEC loses most to the fastest lap so far.
4. Pick a wet race (2023 Netherlands) and scrub through the rain: the flag chip and tyre swatches change; the Models view says how weak the wet numbers are.
5. **Backtest**: the three engines against history, and how far the simulator itself can be trusted.

## How it works

```
FastF1 ─► src/ingestion ─► data/processed/<table>/<race_id>.parquet ─► DuckDB views
                                   │
            ┌──────────────────────┴───────────────────────┐
     src/models/tyre                              src/models/lap_time
  (wear vs fresh, XGBoost,                   (next-lap pace, XGBoost; GRU and
   circuit-aware / -agnostic)                 GNN tracks evaluated alongside)
            └──────────────────────┬───────────────────────┘
                     src/simulation (replay as of lap N, safety-car model,
                     batched Monte Carlo of the remaining laps)
                                   │
          src/strategy: search · game theory (Stackelberg) · RL (PPO)
                                   │
                     src/evaluation/backtest ─► backend (FastAPI) ─► frontend/dist
```

The Monte Carlo steps every simulation of every candidate plan together, one lap-time-model call per lap, and gives simulation *i* of every plan the same random draws, so differences between plans come from the plans, not luck.

## Results

See the Models and Backtest views, or [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the numbers and their caveats.
