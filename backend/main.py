"""FastAPI Backend Server for Overtake (Design.md Section 6.9).

Exposes REST APIs for Race Replay, Tyre Degradation, Lap Prediction,
Monte Carlo Simulation, Strategy Optimization, and Backtesting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.evaluation.backtest import (
    ENGINES,
    HISTORICAL_BENCHMARKS,
    backtest_decision_point,
    run_full_backtest,
    run_multi_engine_backtest,
    summarize_backtest,
    summarize_multi_engine_backtest,
)
from src.ingestion.session import load_race_list
from src.ingestion.storage import connect
from src.models.lap_time import predict_lap_time
from src.models.lap_time_gnn import predict_lap_time_gnn
from src.models.tyre import predict_tyre_degradation, shap_values_for
from src.performance.corner import analyze_driver_lap_vs_benchmark
from src.preprocessing.graph import build_race_graph_from_state
from src.simulation.monte_carlo import run_monte_carlo, run_monte_carlo_batch
from src.simulation.replay import ReplaySession, build_state_at_lap, get_race_metadata, run_replay
from src.simulation.safety_car import get_circuit_safety_car_profile, safety_car_probability
from src.simulation.state import RaceState
from src.strategy.optimizer import DEFAULT_SIMS, get_strategy_recommendation
from src.strategy.gametheory import get_strategy_recommendation_gametheory
from src.strategy.rl_env import get_strategy_recommendation_rl

log = logging.getLogger("overtake.backend")

app = FastAPI(
    title="Overtake AI Race Strategy API",
    description="Formula 1 AI-Powered Race Strategy & Simulation Backend",
    version="1.0.0",
)

# Compress JSON and the dashboard bundle. Starlette leaves text/event-stream
# alone, so the progress streams are not buffered.
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Enable CORS for local dashboard development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "service": "overtake-backend"}


@app.get("/api/ready")
def readiness_check() -> dict[str, str]:
    """Check the data and pace checkpoint needed by the replay and strategy paths."""
    with connect() as con:
        tables = {row[0] for row in con.sql("SHOW TABLES").fetchall()}
        missing = {"races", "laps", "tyres", "pit_stops", "telemetry"} - tables
        if missing:
            raise HTTPException(503, detail=f"Missing runtime tables: {', '.join(sorted(missing))}")
        if con.sql("SELECT 1 FROM races JOIN laps USING (race_id) LIMIT 1").fetchone() is None:
            raise HTTPException(503, detail="No ingested race laps")
    for filename in ("meta.json", "booster.json"):
        if not (MODELS_DIR / "lap_time" / filename).is_file():
            raise HTTPException(503, detail=f"Missing lap-time checkpoint file: {filename}")
    return {"status": "ready"}


@app.get("/api/capabilities")
def get_capabilities() -> dict[str, Any]:
    """Which optional models are on disk, so the dashboard can disable a
    control up front instead of discovering it through a failing request."""
    from src.models.lap_time_gnn import MODEL_DIR as GNN_DIR
    from src.models.tyre_bayes import _served_path as bayes_path
    gnn = (GNN_DIR / "meta.json").exists()  # the same test LapTimeGNNModel.load() makes
    return {
        "gnn": gnn,
        "gnn_reason": None if gnn else "No trained GNN on the server yet (python -m src.models.lap_time_gnn).",
        "bayes_tyre": bayes_path().exists(),
        "fastf1_cache": (ROOT_DIR / "data" / "cache").exists() and any((ROOT_DIR / "data" / "cache").iterdir()),
    }


@app.get("/api/races")
def get_races() -> list[dict[str, Any]]:
    """Return list of configured/ingested races with metadata."""
    try:
        races = load_race_list()
        con = connect()
        tables = {row[0] for row in con.sql("SHOW TABLES").fetchall()}
        if "races" in tables:
            df = con.sql("""
                SELECT r.* REPLACE (LEAST(r.total_laps, completed.last_lap) AS total_laps)
                FROM races r
                LEFT JOIN (SELECT race_id, MAX(lap_number) AS last_lap FROM laps GROUP BY race_id)
                    completed USING (race_id)
            """).df() if "laps" in tables else con.sql("SELECT * FROM races").df()
            if not df.empty:
                return df.to_dict(orient="records")
        return races
    except Exception as e:
        log.exception("Error loading races: %s", e)
        return load_race_list()


_REPLAY_SESSIONS: dict[str, ReplaySession] = {}


def get_replay_session(race_id: str) -> ReplaySession:
    """Retrieve or initialize an in-memory ReplaySession for high-speed replay scrubbing."""
    if race_id not in _REPLAY_SESSIONS:
        _REPLAY_SESSIONS[race_id] = ReplaySession(race_id)
    return _REPLAY_SESSIONS[race_id]


@app.get("/api/replay/{race_id}/summary")
def get_replay_summary(race_id: str) -> dict[str, Any]:
    """Return race metadata, circuit, total laps, and available replay status."""
    try:
        session = get_replay_session(race_id)
        return {
            "race_id": race_id,
            "circuit": session.circuit,
            "total_laps": session.total_laps,
            "has_laps": not session.laps_df.empty,
            "total_drivers": int(session.laps_df["driver"].nunique()) if not session.laps_df.empty else 0,
        }
    except Exception as e:
        log.exception("Error loading replay summary for %s: %s", race_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/replay/{race_id}/events/{lap}")
def get_replay_events(race_id: str, lap: int) -> dict[str, Any]:
    """Return chronological race control and pit stop timeline strictly up to lap."""
    try:
        session = get_replay_session(race_id)
        state = session.seek(lap)
        return {
            "race_id": race_id,
            "lap": lap,
            "safety_car": state.safety_car,
            "status": state.status,
            "pit_stops": state.pit_stops_history,
            "race_control": state.race_control_events,
        }
    except Exception as e:
        log.exception("Error loading replay events for %s lap %d: %s", race_id, lap, e)
        raise HTTPException(status_code=500, detail=str(e))


_FRAME_DROP = ("pit_stops_history", "race_control_events")


@app.get("/api/replay/{race_id}/frames")
def get_replay_frames(
    race_id: str,
    to_lap: int = Query(..., ge=1),
    from_lap: int = Query(default=1, ge=1),
) -> dict[str, Any]:
    """Compact RaceStates for laps from_lap..to_lap in one response, so the
    dashboard can fill its cache when a race is opened partway through.

    Each frame is RaceState.to_dict() without the cumulative pit-stop and
    race-control histories, plus only the events of that lap. Every frame is
    still built strictly as of its own lap; the client asks for laps up to
    its current lap only (the spoiler boundary in docs/ui-design-plan.md §7).
    """
    try:
        session = get_replay_session(race_id)
        to_lap = min(to_lap, session.total_laps)
        if from_lap > to_lap:
            raise HTTPException(status_code=422, detail="from_lap is after to_lap")
        frames = []
        for lap in range(from_lap, to_lap + 1):
            d = session.seek(lap).to_dict()
            d["pit_stops"] = [p for p in d["pit_stops_history"] if p.get("lap") == lap]
            d["race_control"] = [m for m in d["race_control_events"] if m.get("lap") == lap]
            for k in _FRAME_DROP:
                d.pop(k, None)
            frames.append(d)
        return {"race_id": race_id, "total_laps": session.total_laps, "frames": frames}
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Error loading frames for %s: %s", race_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/replay/{race_id}/{lap}")
def get_replay_lap(race_id: str, lap: int) -> dict[str, Any]:
    """Return full RaceState at the specified lap."""
    try:
        session = get_replay_session(race_id)
        state = session.seek(lap)
        return state.to_dict()
    except Exception as e:
        log.exception("Error loading replay for %s lap %d: %s", race_id, lap, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tyre/{race_id}/{driver}/{lap}")
def get_tyre_prediction(
    race_id: str,
    driver: str,
    lap: int,
    horizon: int = Query(default=30, ge=1, le=60),
    include_shap: bool = Query(default=True),
) -> dict[str, Any]:
    """Return tyre degradation curves, wear prediction, and optional SHAP feature
    contributions for the driver's current stint. (Design.md §6.3 / FR-2)
    """
    try:
        state = build_state_at_lap(race_id, lap)
        current_comp, current_age = state.tyres.get(driver, ("MEDIUM", 1))
        circuit = state.circuit
        track_temp = state.weather.get("track_temp", 30.0)

        # Generate wear curve across ages 0 to 40 for Soft, Medium, Hard
        curves = {}
        for comp in ["SOFT", "MEDIUM", "HARD"]:
            curve = []
            for age in range(0, 41):
                try:
                    wear = predict_tyre_degradation(comp, age, circuit, track_temp)
                except Exception:
                    wear = age * (0.07 if comp == "SOFT" else (0.05 if comp == "MEDIUM" else 0.035))
                curve.append({"age": age, "pace_loss_seconds": round(wear, 3)})
            curves[comp] = curve

        current_loss = 0.0
        try:
            current_loss = predict_tyre_degradation(current_comp, current_age, circuit, track_temp)
        except Exception:
            current_loss = current_age * 0.05

        # SHAP contributions for current tyre state (FR-2 loose end)
        shap_contributions: dict[str, float] = {}
        if include_shap:
            try:
                shap_contributions = shap_values_for(
                    current_comp, current_age, circuit, track_temp
                )
            except Exception as shap_err:
                log.debug("SHAP unavailable: %s", shap_err)

        result: dict[str, Any] = {
            "race_id": race_id,
            "driver": driver,
            "current_lap": lap,
            "circuit": circuit,
            "compound": current_comp,
            "current_age": current_age,
            "track_temp": track_temp,
            "current_pace_loss_seconds": round(current_loss, 3),
            "degradation_curves": curves,
        }
        if shap_contributions:
            result["shap"] = shap_contributions
        return result
    except Exception as e:
        log.exception("Error generating tyre degradation for %s %s: %s", race_id, driver, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/lap-prediction/{race_id}/{driver}/{lap}")
def get_lap_prediction(
    race_id: str,
    driver: str,
    lap: int,
    model: str = Query(default="baseline", pattern="^(baseline|gnn)$"),
) -> dict[str, Any]:
    """Return predicted next lap time for driver given current race state."""
    try:
        state = build_state_at_lap(race_id, lap)
        interaction_context = None

        if model == "gnn":
            graph = build_race_graph_from_state(state)
            gnn_preds = predict_lap_time_gnn(graph)
            pred_time = gnn_preds.get(driver, predict_lap_time(state, driver))

            # Extract driver-specific traffic & aerodynamic context
            d_edges = [e for e in graph.edges if e[1] == driver]
            wake_intensity = max([e[2].get("wake_effect", 0.0) for e in d_edges] + [0.0])
            in_drs = any(e[2].get("drs_range", False) and e[2].get("direction") == "ahead_to_follower" for e in d_edges)
            gap_ahead = min([e[2].get("gap", 999.0) for e in d_edges if e[2].get("direction") == "ahead_to_follower"] + [999.0])

            interaction_context = {
                "gap_ahead": round(gap_ahead, 3) if gap_ahead < 900.0 else None,
                "in_drs_range": in_drs,
                "wake_intensity": round(wake_intensity, 3),
                "in_pack": len(d_edges) >= 2,
            }
        else:
            pred_time = predict_lap_time(state, driver)

        base_time = state.last_lap_times.get(driver, pred_time)
        res = {
            "race_id": race_id,
            "driver": driver,
            "current_lap": lap,
            "model": model,
            "predicted_next_lap_time": round(pred_time, 3),
            "previous_lap_time": round(base_time, 3) if base_time else None,
            "predicted_delta": round(pred_time - base_time, 3) if base_time else 0.0,
            "safety_car": state.safety_car,
        }
        if interaction_context is not None:
            res["interaction_context"] = interaction_context
        return res
    except Exception as e:
        if isinstance(e, FileNotFoundError):
            raise HTTPException(status_code=503, detail=str(e))
        log.exception("Error predicting lap time for %s %s: %s", race_id, driver, e)
        raise HTTPException(status_code=500, detail=str(e))


def _strategy(race_id: str, lap: int, driver: Optional[str], sims: int, engine: str, progress=None) -> dict[str, Any]:
    """One recommendation from the chosen engine; shared by the plain and the
    streaming endpoint so both return exactly the same thing."""
    state = build_state_at_lap(race_id, lap)
    target_driver = driver or (
        "VER" if "VER" in state.positions
        else next(iter(state.positions.keys()), "VER")
    )
    if engine == "gametheory":
        # Simulates ~5 rival replies per candidate jointly; sims // 5 per
        # pair keeps its total budget level with search's.
        return get_strategy_recommendation_gametheory(
            state, rival_state=state,
            target_driver=target_driver,
            n_sims=max(20, sims // 5),
            progress=progress,
        )
    if engine == "rl":
        return get_strategy_recommendation_rl(
            state, target_driver=target_driver, n_sims=sims, progress=progress,
        )
    rec = get_strategy_recommendation(state, target_driver=target_driver, n_sims=sims, progress=progress)
    rec["engine"] = "search"
    return rec


@app.get("/api/strategy/{race_id}/{lap}")
def get_strategy(
    race_id: str,
    lap: int,
    driver: Optional[str] = Query(default=None),
    sims: int = Query(default=DEFAULT_SIMS, ge=20, le=5000),
    engine: str = Query(default="search", pattern="^(search|gametheory|rl)$"),
) -> dict[str, Any]:
    """Return strategy recommendation for a driver (FR-6 / FR-7).

    ``?engine=search`` (default) — exhaustive candidate search via Monte Carlo.
    ``?engine=gametheory`` — Stackelberg competitor-aware game theory.
    ``?engine=rl`` — trained PPO policy (greedy MC if none trained yet).
    All three return the same response shape so the dashboard toggle works
    without any frontend changes (Design.md §6.13).
    """
    try:
        return _strategy(race_id, lap, driver, sims, engine)
    except Exception as e:
        log.exception("Error generating strategy for %s lap %d engine=%s: %s",
                      race_id, lap, engine, e)
        raise HTTPException(status_code=500, detail=str(e))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class _StreamCancelled(Exception):
    """Raised inside a stream's worker once the client has gone away."""


def _sse(work, *, throttle_s: float = 0.1) -> StreamingResponse:
    """Run ``work(emit)`` in a thread and stream what it emits as server-sent
    events, ``emit(event, data)``. Progress events are throttled; the final
    ``result`` (or ``error``) always goes out. When the client disconnects,
    the next ``emit`` raises, so abandoned simulations stop instead of
    running on and slowing everyone else down."""
    q: queue.Queue = queue.Queue()
    last = [0.0]
    cancelled = threading.Event()

    def emit(event: str, data: Any) -> None:
        if cancelled.is_set():
            raise _StreamCancelled()
        if event == "tick":  # a cancellation check only; nothing is sent
            return
        now = time.monotonic()
        if event == "progress" and now - last[0] < throttle_s:
            return
        last[0] = now
        q.put((event, data))

    def run() -> None:
        try:
            work(emit)
        except _StreamCancelled:
            log.info("stream cancelled by the client")
        except Exception as e:  # reported to the client, which shows it
            log.exception("stream failed: %s", e)
            q.put(("error", {"detail": str(e)}))
        finally:
            q.put(None)

    threading.Thread(target=run, daemon=True).start()

    async def events():
        loop = asyncio.get_running_loop()
        try:
            while (item := await loop.run_in_executor(None, q.get)) is not None:
                event, data = item
                yield f"event: {event}\ndata: {json.dumps(data, default=_json_default)}\n\n"
        finally:
            cancelled.set()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/strategy/{race_id}/{lap}/stream")
def stream_strategy(
    race_id: str,
    lap: int,
    driver: Optional[str] = Query(default=None),
    sims: int = Query(default=DEFAULT_SIMS, ge=20, le=5000),
    engine: str = Query(default="search", pattern="^(search|gametheory|rl)$"),
):
    """GET /api/strategy/... with real progress, as server-sent events:
    ``progress`` {phase, done, total} while the engine works (phase is
    "loading_policy", "preparing" or "simulating" laps), then one ``result``
    identical to the plain endpoint's response, or ``error`` {detail}."""
    def work(emit):
        rec = _strategy(race_id, lap, driver, sims, engine,
                        progress=lambda phase, done, total: emit("progress", {"phase": phase, "done": done, "total": total}))
        emit("result", rec)
    return _sse(work)


@app.get("/api/simulation/{race_id}/{lap}")
def get_simulation(
    race_id: str,
    lap: int,
    driver: Optional[str] = Query(default=None),
    pit_lap: Optional[int] = Query(default=None),
    compound: Optional[str] = Query(default=None),
    sims: int = Query(default=1000, ge=50, le=5000),
) -> dict[str, Any]:
    """Return Monte Carlo finishing probability distribution (>=1000 samples) for custom or baseline strategy (FR-6)."""
    try:
        state = build_state_at_lap(race_id, lap)
        target_driver = driver or ("VER" if "VER" in state.positions else next(iter(state.positions.keys()), "VER"))
        
        strategy = None
        if pit_lap and compound:
            strategy = {"pit_laps": [pit_lap], "compounds": [compound.upper()]}

        res = run_monte_carlo(state, strategy=strategy, target_driver=target_driver, n_sims=sims)
        return res
    except Exception as e:
        log.exception("Error running simulation for %s lap %d: %s", race_id, lap, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/simulation/{race_id}/{lap}/stream")
def stream_simulation(
    race_id: str,
    lap: int,
    driver: Optional[str] = Query(default=None),
    sims: int = Query(default=1000, ge=100, le=5000),
    batch: int = Query(default=100, ge=20, le=1000),
    seed: int = Query(default=42, ge=0),
):
    """Monte Carlo for every candidate plan (the plans the search engine
    weighs), in batches, as server-sent events: after each batch a
    ``progress`` event with the merged results so far (the last one is
    ``result``), so the dashboard fills its distributions in as they arrive.
    Batch k uses seed + k; within a batch all plans share the random draws."""
    from src.models.lap_time import make_lap_time_predictor
    from src.strategy.optimizer import generate_candidate_strategies

    def work(emit):
        state = build_state_at_lap(race_id, lap)
        target = driver or next(iter(sorted(state.positions, key=state.positions.get)), "VER")
        plans = generate_candidate_strategies(state, target)
        try:
            predictor = make_lap_time_predictor(state.race_id, state.lap)
        except Exception:
            predictor = None
        n_batches = -(-sims // batch)
        positions: list[list[int]] = [[] for _ in plans]
        times: list[list[float]] = [[] for _ in plans]
        edges = None
        for k in range(n_batches):
            n = min(batch, sims - k * batch)
            res = run_monte_carlo_batch(
                state, [{"strategy": p} for p in plans], target_driver=target, n_sims=n,
                lap_time_predictor=predictor, seed=seed + k, return_samples=True,
                progress=lambda *_: emit("tick", None),  # stop within a lap if the client leaves
            )
            for i, r in enumerate(res):
                positions[i].extend(r.get("final_positions", []))
                times[i].extend(r.get("final_times", []))  # gap to the leader at the flag
            if edges is None:  # bins fixed after the first batch (padded) so bars do not jump
                allt = np.concatenate([np.asarray(t, dtype=float) for t in times if t]) if any(times) else np.zeros(1)
                lo, hi = float(np.percentile(allt, 1)), float(np.percentile(allt, 99))
                pad = max(2.0, (hi - lo) * 0.35)
                edges = np.linspace(lo - pad, hi + pad, 33)
            out = []
            for p, pos, t in zip(plans, positions, times):
                pos_a = np.asarray(pos, dtype=int)
                vals, cnts = np.unique(pos_a, return_counts=True)
                tc, _ = np.histogram(np.clip(t, edges[0], edges[-1]), bins=edges)
                out.append({
                    "name": p["name"], "pit_laps": p.get("pit_laps", []), "compounds": p.get("compounds", []),
                    "counts": {int(v): int(c) for v, c in zip(vals, cnts)}, "n": int(len(pos_a)),
                    "expected_position": round(float(pos_a.mean()), 3) if len(pos_a) else None,
                    "position_std": round(float(pos_a.std()), 3) if len(pos_a) else None,
                    "win_prob": round(float((pos_a == 1).mean()), 4) if len(pos_a) else 0.0,
                    "p2_prob": round(float((pos_a == 2).mean()), 4) if len(pos_a) else 0.0,
                    "p3_prob": round(float((pos_a == 3).mean()), 4) if len(pos_a) else 0.0,
                    "podium_prob": round(float((pos_a <= 3).mean()), 4) if len(pos_a) else 0.0,
                    "points_prob": round(float((pos_a <= 10).mean()), 4) if len(pos_a) else 0.0,
                    "gap_median": round(float(np.median(t)), 2) if t else None,
                    "gap_counts": tc.tolist(),
                })
            payload = {"race_id": race_id, "lap": lap, "driver": target, "seed": seed, "batch": batch,
                       "done": int(len(positions[0])) if plans else 0, "total": sims,
                       "n_cars": len(state.positions), "gap_edges": np.round(edges, 2).tolist(), "plans": out}
            emit("result" if k == n_batches - 1 else "progress", payload)
    return _sse(work, throttle_s=0.0)


@app.get("/api/backtest/{race_id}")
def get_race_backtest(
    race_id: str,
    engine: str = Query(default="search", pattern="^(search|gametheory|rl)$"),
) -> list[dict[str, Any]]:
    """Return backtest benchmarks for a specific race."""
    matching = [b for b in HISTORICAL_BENCHMARKS if b["race_id"] == race_id]
    if not matching:
        matching = [{"race_id": race_id, "driver": "VER", "decision_lap": 20, "actual_action": "BOX LAP 20", "actual_compound": "HARD", "actual_finish": 1, "circuit": "Circuit", "note": "Standard pit window"}]

    results = []
    for bm in matching:
        res = backtest_decision_point(race_id=race_id, driver=bm["driver"], decision_lap=bm["decision_lap"], n_sims=80, engine=engine)
        results.append(res)
    return results


@app.get("/api/backtest")
def get_full_backtest(
    engine: str = Query(default="search", pattern="^(search|gametheory|rl)$"),
) -> dict[str, Any]:
    """Return full historical calendar backtesting summary for one engine."""
    results = run_full_backtest(n_sims=60, engine=engine)
    return summarize_backtest(results)


@app.get("/api/backtest/compare/all")
def get_backtest_engine_comparison() -> dict[str, Any]:
    """Run the full backtest suite for all three FR-7 engines and return the
    three-way comparison (PRD FR-8 / Section 9's headline result). Slower
    than the single-engine endpoints above since it runs the whole benchmark
    set three times — intended for the dashboard's backtest summary view,
    not per-lap polling.
    """
    multi = run_multi_engine_backtest(n_sims=60, engines=ENGINES)
    return summarize_multi_engine_backtest(multi)


MODELS_DIR = Path(__file__).resolve().parents[1] / "data" / "models"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@app.get("/api/evaluation/backtest")
def get_fair_backtest_report() -> dict[str, Any]:
    """The full-dataset three-engine backtest (FR-8), as last run by
    `scripts/run_full_backtest.py`: summary tables plus one row per decision
    point. Read from disk; running it takes hours, so it is never triggered here.
    """
    summary = _read_json(MODELS_DIR / "backtest" / "dataset_report.json")
    if summary is None:
        raise HTTPException(status_code=404, detail="no backtest report; run scripts/run_full_backtest.py")
    points = []
    checkpoint = MODELS_DIR / "backtest" / "fair_checkpoint.jsonl"
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line) if line.strip() else {}
            if "engines" not in row:
                continue
            points.append({
                "race_id": row["race_id"], "driver": row["driver"],
                "decision_lap": row["decision_lap"], "circuit": row.get("circuit"),
                "hindsight_best": row.get("hindsight_best", {}).get("name"),
                "real": {
                    "pit_laps": ((row.get("real") or {}).get("strategy") or {}).get("pit_laps"),
                    "compounds": ((row.get("real") or {}).get("strategy") or {}).get("compounds"),
                    "expected_position": (row.get("real") or {}).get("expected_position"),
                    "regret": (row.get("real") or {}).get("regret"),
                },
                "actual_finish": row.get("actual_finish"),
                "engines": {
                    e: {"strategy": (v.get("strategy") or {}).get("name"),
                        "expected_position": v.get("expected_position"), "regret": v.get("regret")}
                    for e, v in row["engines"].items()
                },
            })
    return {"summary": summary, "points": points}


@app.get("/api/evaluation/models")
def get_models_summary() -> dict[str, Any]:
    """Held-out evaluation numbers for every served model, read from the
    reports the training/eval scripts write (nothing is recomputed here)."""
    lap_meta = _read_json(MODELS_DIR / "lap_time" / "meta.json") or {}
    return {
        "tyre": _read_json(MODELS_DIR / "tyre" / "test_report.json"),
        "lap_time": {
            "metrics": lap_meta.get("metrics"),
            "feature_importance": lap_meta.get("feature_importance"),
        },
        "lap_time_tracks": _read_json(MODELS_DIR / "lap_time" / "test_report.json"),
        "rl_policy": _read_json(MODELS_DIR / "rl" / "policy_meta.json"),
    }


def _require_car_telemetry(race_id: str) -> None:
    """Raw car telemetry (speed/throttle/brake over distance) comes from the FastF1 cache, which only exists
    for 2018-2024. 2025+ races are ingested from OpenF1 without it (F1's archive no longer serves FastF1)."""
    race = next((r for r in load_race_list() if r["race_id"] == race_id), None)
    if race is not None and race["source"] == "openf1":
        raise HTTPException(
            status_code=404,
            detail=f"No car telemetry for {race_id}: 2025 and later races are ingested from OpenF1 without the "
                   "FastF1 telemetry cache, so the per-corner and trace views are not available for them yet.")


@app.get("/api/corner-analysis/{race_id}/{driver}/{lap}")
def get_corner_analysis(
    race_id: str,
    driver: str,
    lap: int,
    benchmark_driver: Optional[str] = Query(default=None),
    benchmark_lap: Optional[int] = Query(default=None),
) -> dict[str, Any]:
    """Per-corner time-loss breakdown for one driver's lap vs. a benchmark
    lap (PRD FR-9, Design.md Section 6.11). Defaults the benchmark to the
    fastest lap set so far (as of `lap`, via the replay), never one from
    later in the race.

    Loads a full FastF1 session on demand (cached in-process after the first
    call for a given race_id) rather than reading the ingested `telemetry`
    table, which only stores per-lap summaries — see src/performance/corner.py.
    The first request for a given race can take tens of seconds even from
    local cache; later requests for the same race are fast.
    """
    _require_car_telemetry(race_id)
    try:
        if benchmark_driver is None or benchmark_lap is None:
            fastest = get_replay_session(race_id).seek(lap).fastest_lap or {}
            if not fastest.get("driver"):
                raise HTTPException(status_code=404, detail=f"no timed lap yet at lap {lap}")
            benchmark_driver = benchmark_driver or fastest["driver"]
            benchmark_lap = benchmark_lap or int(fastest["lap"])
        return analyze_driver_lap_vs_benchmark(
            race_id, driver, lap,
            benchmark_driver=benchmark_driver, benchmark_lap=benchmark_lap,
        )
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Error running corner analysis for %s %s lap %d", race_id, driver, lap)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/safety-car/{circuit}")
def get_safety_car_risk(
    circuit: str,
    lap_fraction: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    event_type: str = Query(default="ANY", pattern="^(ANY|SAFETY_CAR|VIRTUAL_SAFETY_CAR)$"),
) -> dict[str, Any]:
    """Return calibrated Safety Car risk profile and deployment probabilities for a circuit."""
    profile = get_circuit_safety_car_profile(circuit)
    if lap_fraction is not None:
        prob = safety_car_probability(circuit, lap_fraction, event_type=event_type)
        profile["queried_lap_fraction"] = lap_fraction
        profile["queried_event_type"] = event_type
        profile["current_lap_probability"] = prob
    return profile


ROOT_DIR = Path(__file__).resolve().parents[1]
TRACK_OUTLINE_DIR = ROOT_DIR / "data" / "processed" / "track_outline"
TEAM_COLORS = _read_json(ROOT_DIR / "configs" / "team_colors.json") or {}
RACE_TAGS = _read_json(ROOT_DIR / "configs" / "race_tags.json") or {}


@app.get("/api/race/{race_id}/drivers")
def get_race_drivers(race_id: str) -> list[dict[str, Any]]:
    """Every driver who started, with team and team colour (dashboard accent).
    Team colours are FastF1's per-season constants (scripts/build_team_colors.py)."""
    rows = connect().sql(
        "SELECT driver, any_value(team) AS team FROM laps WHERE race_id = $race_id GROUP BY driver ORDER BY driver",
        params={"race_id": race_id},
    ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail=f"no laps for {race_id}")
    colors = TEAM_COLORS.get(race_id[:4], {})
    return [{"driver": d, "team": t, "team_color": colors.get(t)} for d, t in rows]


@app.get("/api/track/{race_id}")
def get_track_outline(race_id: str) -> dict[str, Any]:
    """Circuit outline (480 points, evenly spaced by distance, start/finish
    first) and corner positions, from scripts/build_track_outlines.py."""
    outline = _read_json(TRACK_OUTLINE_DIR / f"{race_id}.json")
    if outline is not None:
        return outline
    # Races without their own outline (a few 2018 races, and 2025+ which are ingested from OpenF1) borrow the nearest
    # season's outline of the same circuit, and say so.
    races = {r["race_id"]: r for r in get_races()}
    borrowed = _borrowed_outline(race_id, races)
    if borrowed is not None:
        return borrowed
    raise HTTPException(status_code=404, detail=f"no outline for {race_id}; run scripts/build_track_outlines.py {race_id}")


def _borrowed_outline(race_id: str, races: dict[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The nearest-season outline of the same circuit, or None. `races` is passed in so a caller looping over
    every race does not rebuild the race list for each one."""
    me = races.get(race_id)
    if not me:
        return None
    same = sorted(
        (abs(int(r["season"]) - int(me["season"])), rid)
        for rid, r in races.items()
        if r.get("circuit") == me.get("circuit") and rid != race_id and (TRACK_OUTLINE_DIR / f"{rid}.json").exists()
    )
    if not same:
        return None
    outline = _read_json(TRACK_OUTLINE_DIR / f"{same[0][1]}.json")
    return {**outline, "race_id": race_id, "borrowed_from": same[0][1]}


_LIBRARY_CACHE: dict[str, Any] = {}


@app.get("/api/library")
def get_library() -> list[dict[str, Any]]:
    """Cached per ingestion manifest: the library is static while the server runs."""
    manifest = ROOT_DIR / "data" / "processed" / "manifest.json"
    key = f"{manifest.stat().st_mtime_ns if manifest.exists() else 0}"
    if _LIBRARY_CACHE.get("key") != key:
        _LIBRARY_CACHE.update(key=key, value=_build_library())
    return _LIBRARY_CACHE["value"]


@app.on_event("startup")
def _warm_library_cache() -> None:
    """Build the library once in the background so the first visitor to the landing page does not wait for it."""
    import threading

    def warm() -> None:
        try:
            get_library()
        except Exception:  # noqa: BLE001 - a warm-up failure must never stop the server
            log.warning("library warm-up failed", exc_info=True)

    threading.Thread(target=warm, daemon=True).start()


def _build_library() -> list[dict[str, Any]]:
    """The race library for the landing page: /api/races joined with the
    derived whole-race tags (configs/race_tags.json) and pit-stop counts.
    Whole-race facts are for choosing a race, never shown inside a replay."""
    with connect() as con:
        tables = {row[0] for row in con.sql("SHOW TABLES").fetchall()}
        if not {"races", "laps"} <= tables:
            raise HTTPException(503, detail="Race library data is missing")
        stops = dict(con.sql("SELECT race_id, count(*) FROM pit_stops GROUP BY race_id").fetchall()) if "pit_stops" in tables else {}
        telemetry_rows = dict(con.sql("SELECT race_id, count(*) FROM telemetry GROUP BY race_id").fetchall()) if "telemetry" in tables else {}
        cars = dict(con.sql("SELECT race_id, count(DISTINCT driver) FROM laps GROUP BY race_id").fetchall())
    cfg = {r["race_id"]: r for r in load_race_list()}
    all_races = get_races()
    races_by_id = {r["race_id"]: r for r in all_races}
    why = {rid: r.get("why") for rid, r in cfg.items()}
    out = []
    for r in all_races:
        rid = r["race_id"]
        tags = RACE_TAGS.get(rid, {})
        outline = _read_json(TRACK_OUTLINE_DIR / f"{rid}.json")
        if outline is None:  # no outline of its own: the nearest season's, if the circuit has one
            outline = _borrowed_outline(rid, races_by_id)
        out.append({
            "race_id": rid, "season": r.get("season"), "round": r.get("round"),
            "event_name": r.get("event_name"), "circuit": r.get("circuit"),
            "total_laps": r.get("total_laps"), "weather_summary": r.get("weather_summary"),
            "wet": tags.get("wet"), "mixed": tags.get("mixed"),
            "sc_deployments": tags.get("sc_deployments"), "vsc_deployments": tags.get("vsc_deployments"),
            "red_flag_laps": tags.get("red_flag_laps"), "sc_heavy": tags.get("sc_heavy"),
            "pit_stops": int(stops.get(rid, 0)),
            # Library flags (Stage 2): era profile id, race or sprint, where the data came from, whether
            # per-lap telemetry summaries exist, and circuits with no earlier F1 data in the library.
            "era": cfg.get(rid, {}).get("era"), "format": cfg.get(rid, {}).get("format", "race"),
            "source": cfg.get(rid, {}).get("source", "fastf1"),
            "has_telemetry": int(telemetry_rows.get(rid, 0)) > 0,
            "new_circuit": bool(cfg.get(rid, {}).get("new_circuit", False)),
            "n_cars": int(cars.get(rid, 0)),
            "has_outline": outline is not None,
            # The curated reason from configs/races.toml; placeholder text is dropped
            # so the dashboard writes a factual line from the tags instead.
            "why": None if (why.get(rid) or "").startswith("Full-season") else why.get(rid),
            # 60-point silhouette for the list (the full outline is /api/track)
            "silhouette": outline["points"][::8] if outline else None,
        })
    return out


_BAYES = None


def _bayes_model():
    """The served Bayesian tyre model (python -m src.models.tyre_bayes), loaded once."""
    global _BAYES
    if _BAYES is None:
        from src.models import tyre_bayes
        _BAYES = tyre_bayes.load()
    return _BAYES


@app.get("/api/tyre/{race_id}/{driver}/{lap}/curves")
def get_tyre_curves(
    race_id: str,
    driver: str,
    lap: int,
    model: str = Query(default="xgboost", pattern="^(xgboost|bayes)$"),
    max_age: int = Query(default=50, ge=10, le=70),
) -> dict[str, Any]:
    """Wear curves (seconds per lap lost vs a fresh set of the same compound)
    for the three dry compounds at this race's circuit, from the served
    XGBoost model (a single line) or the Bayesian model (a line and a 90%
    range). Plus the driver's current tyre as of `lap` and the simulator's
    pit-loss constants, for the stay-out-or-stop chart."""
    from src.eras import get_era
    try:
        state = build_state_at_lap(race_id, lap)
        compound, age = state.tyres.get(driver, (None, None))
        ages = list(range(0, max_age + 1))
        curves: dict[str, list[dict[str, float]]] = {}
        if model == "bayes":
            import pandas as pd
            bayes = _bayes_model()
            for c in ("SOFT", "MEDIUM", "HARD"):
                frame = pd.DataFrame({"compound": c, "tyre_age_at_lap": ages, "circuit": state.circuit})
                mean = bayes.predict_frame(frame)
                lo, hi = bayes.predict_interval(frame, level=0.9)
                curves[c] = [{"age": a, "loss": round(float(m), 3), "lo": round(float(l), 3), "hi": round(float(h), 3)}
                             for a, m, l, h in zip(ages, mean, lo, hi)]
            seen = state.circuit in bayes.circuits
        else:
            track_temp = state.weather.get("track_temp", 30.0)
            for c in ("SOFT", "MEDIUM", "HARD"):
                curves[c] = [{"age": a, "loss": round(float(predict_tyre_degradation(c, a, state.circuit, track_temp)), 3)}
                             for a in ages]
            seen = None
        return {
            "race_id": race_id, "driver": driver, "lap": lap, "model": model, "circuit": state.circuit,
            "circuit_in_training": seen,
            "compound": compound, "age": age, "laps_left": max(0, state.total_laps - lap),
            "safety_car": state.safety_car,
            "pit_loss_s": get_era(race_id).pit_loss(race_id), "pit_loss_safety_car_s": get_era(race_id).pit_loss(race_id, True),
            "curves": curves,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"{e}; fit it with python -m src.models.tyre_bayes")
    except Exception as e:
        log.exception("Error building tyre curves for %s %s lap %d", race_id, driver, lap)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/telemetry-trace/{race_id}/{driver}/{lap}")
def get_telemetry_trace(
    race_id: str,
    driver: str,
    lap: int,
    benchmark_driver: Optional[str] = Query(default=None),
    benchmark_lap: Optional[int] = Query(default=None),
    points: int = Query(default=700, ge=100, le=3000),
) -> dict[str, Any]:
    """Speed, throttle, brake and gear over lap distance for a driver's lap
    and a benchmark lap, plus the running time gap between them. The
    benchmark defaults to the fastest lap set so far (as of `lap`, from the
    replay), never one from later in the race. Needs the FastF1 cache."""
    from src.performance.corner import _cached_session, get_corner_boundaries
    _require_car_telemetry(race_id)
    try:
        if benchmark_driver is None or benchmark_lap is None:
            fastest = get_replay_session(race_id).seek(lap).fastest_lap or {}
            if not fastest.get("driver"):
                raise HTTPException(status_code=404, detail=f"no timed lap yet at lap {lap}")
            benchmark_driver = benchmark_driver or fastest["driver"]
            benchmark_lap = benchmark_lap or int(fastest["lap"])
        if benchmark_lap > lap:
            raise HTTPException(status_code=422, detail="the benchmark lap is after the current lap")
        session = _cached_session(race_id)

        def trace(drv: str, n: int):
            laps = session.laps.pick_drivers([drv]).pick_laps([n])
            if laps.empty:
                raise HTTPException(status_code=404, detail=f"{drv} has no lap {n} in the telemetry")
            car = laps.iloc[0:1].iloc[0].get_car_data().add_distance()
            t = car["Time"].dt.total_seconds().to_numpy()
            return car["Distance"].to_numpy(), t, car

        d1, t1, c1 = trace(driver, lap)
        d2, t2, c2 = trace(benchmark_driver, benchmark_lap)
        length = float(min(d1[-1], d2[-1]))
        grid = np.linspace(0.0, length, points)

        def on_grid(d, car, col):
            return np.interp(grid, d, car[col].to_numpy(dtype=float))

        def channels(d, car):
            return {
                "speed": np.round(on_grid(d, car, "Speed"), 1).tolist(),
                "throttle": np.round(on_grid(d, car, "Throttle"), 1).tolist(),
                "brake": np.round(on_grid(d, car, "Brake"), 2).tolist(),
                "gear": np.round(on_grid(d, car, "nGear")).astype(int).tolist(),
            }

        delta = np.interp(grid, d1, t1) - np.interp(grid, d2, t2)
        corners = get_corner_boundaries(session)
        return {
            "race_id": race_id, "driver": driver, "lap": lap,
            "benchmark_driver": benchmark_driver, "benchmark_lap": int(benchmark_lap),
            "length_m": round(length, 1),
            "distance": np.round(grid, 1).tolist(),
            "lap_driver": channels(d1, c1), "lap_benchmark": channels(d2, c2),
            "delta_s": np.round(delta, 3).tolist(),
            "corners": [{"label": str(r.corner_label), "distance": round(float(r.distance), 1)}
                        for r in corners.itertuples()],
        }
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Error building telemetry trace for %s %s lap %d", race_id, driver, lap)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/reveal/{race_id}/{driver}")
def reveal_what_happened(race_id: str, driver: str, after_lap: int = Query(..., ge=0)) -> dict[str, Any]:
    """What really happened to `driver` after `after_lap`: the stops still to
    come and where they finished. The only endpoint that returns future laps;
    the dashboard calls it only from its labelled "Reveal what happened"
    control, for comparing a call with the team's real choice."""
    con = connect()
    stops = con.sql(
        "SELECT lap, compound_before, compound_after, pit_duration FROM pit_stops "
        "WHERE race_id = $r AND driver = $d AND lap > $l ORDER BY lap",
        params={"r": race_id, "d": driver, "l": after_lap},
    ).fetchall()
    last = con.sql(
        "SELECT lap_number, position FROM laps WHERE race_id = $r AND driver = $d "
        "ORDER BY lap_number DESC LIMIT 1",
        params={"r": race_id, "d": driver},
    ).fetchone()
    total = con.sql("SELECT total_laps FROM races WHERE race_id = $r", params={"r": race_id}).fetchone()
    if last is None:
        raise HTTPException(status_code=404, detail=f"no laps for {driver} in {race_id}")
    finished = total is not None and int(last[0]) >= int(total[0]) - 2
    return {
        "race_id": race_id, "driver": driver, "after_lap": after_lap,
        "stops": [{"lap": int(l), "compound_before": b, "compound_after": a,
                   "duration": None if dur is None or dur != dur else round(float(dur), 1)} for l, b, a, dur in stops],
        "last_lap": int(last[0]),
        "final_position": None if last[1] is None else int(last[1]),
        "finished": finished,
    }


class SPAStaticFiles(StaticFiles):
    """Static files with a single-page-app fallback: unknown non-API paths
    (deep links such as /2023_bahrain/race?lap=20) get index.html. Hashed
    build assets are cached for a year; index.html is always revalidated."""

    async def get_response(self, path: str, scope):
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or path.startswith("api"):
                raise
            response = await super().get_response("index.html", scope)
        response.headers["Cache-Control"] = (
            # Starlette passes OS-style paths ("assets\x.js" on Windows)
            "public, max-age=31536000, immutable"
            if path.replace("\\", "/").lstrip("/").startswith("assets/")
            else "no-cache"
        )
        return response


# Serve the built frontend (frontend/dist, from `npm run build`) if present
frontend_dist = ROOT_DIR / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", SPAStaticFiles(directory=str(frontend_dist), html=True), name="frontend")
