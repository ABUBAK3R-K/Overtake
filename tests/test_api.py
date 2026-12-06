"""Unit and integration tests for FastAPI backend endpoints."""

from fastapi.testclient import TestClient
import pytest

from src.ingestion.storage import table_exists

# A clean checkout (CI) has no ingested races: data/processed is gitignored.
needs_data = pytest.mark.skipif(not table_exists("races", "2023_bahrain"), reason="needs ingested race data")

from backend.main import app, frontend_dist

client = TestClient(app)

# frontend/dist is build output (cd frontend && npm run build), not committed.
needs_build = pytest.mark.skipif(not frontend_dist.exists(), reason="dashboard not built: cd frontend && npm run build")


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_races_endpoint():
    response = client.get("/api/races")
    assert response.status_code == 200
    races = response.json()
    assert isinstance(races, list)
    assert len(races) > 0
    assert "race_id" in races[0]


def test_liveness_and_readiness_with_missing_data(monkeypatch):
    import duckdb

    from backend import main

    monkeypatch.setattr(main, "connect", lambda: duckdb.connect())
    monkeypatch.setattr(main, "_LIBRARY_CACHE", {})
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/ready").status_code == 503
    assert client.get("/api/library").status_code == 503


def test_backtest_endpoints():
    response = client.get("/api/backtest/2023_bahrain")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if data:
        assert "driver" in data[0]
        assert "verdict" in data[0]

    response_full = client.get("/api/backtest")
    assert response_full.status_code == 200
    summary = response_full.json()
    assert "total_evaluations" in summary
    assert "success_rate_pct" in summary


@needs_build
def test_frontend_index_serving():
    response = client.get("/")
    assert response.status_code == 200
    assert "Overtake" in response.text


def test_lap_prediction_model_param_validation():
    # Invalid model name should fail with 422 Unprocessable Entity
    response = client.get("/api/lap-prediction/2023_bahrain/VER/15?model=invalid_model")
    assert response.status_code == 422


def test_replay_summary_and_events_endpoints():
    response = client.get("/api/replay/2023_bahrain/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["race_id"] == "2023_bahrain"
    assert "total_laps" in data
    assert "circuit" in data

    response_events = client.get("/api/replay/2023_bahrain/events/15")
    assert response_events.status_code == 200
    events = response_events.json()
    assert events["race_id"] == "2023_bahrain"
    assert events["lap"] == 15
    assert "pit_stops" in events
    assert "race_control" in events


def test_safety_car_risk_endpoint():
    # Test valid circuit with query parameters
    response = client.get("/api/safety-car/Monaco?lap_fraction=0.05&event_type=SAFETY_CAR")
    assert response.status_code == 200
    data = response.json()
    assert data["circuit"] == "Monaco"
    assert "sc_prob_per_lap" in data
    assert "any_sc_prob_per_lap" in data
    assert "phase_multipliers" in data
    assert "durations" in data
    assert data["queried_lap_fraction"] == 0.05
    assert data["queried_event_type"] == "SAFETY_CAR"
    assert data["current_lap_probability"] > 0.0

    # Test alias resolution (e.g. 'singapore' -> 'Marina Bay')
    response_alias = client.get("/api/safety-car/singapore")
    assert response_alias.status_code == 200
    data_alias = response_alias.json()
    assert data_alias["circuit"] == "Marina Bay"
    assert data_alias["n_races"] > 0

    # Test unknown circuit graceful fallback
    response_unknown = client.get("/api/safety-car/unseen_test_circuit?lap_fraction=0.5")
    assert response_unknown.status_code == 200
    data_unknown = response_unknown.json()
    assert "any_sc_prob_per_lap" in data_unknown
    assert 0.005 <= data_unknown["current_lap_probability"] <= 0.25






def test_replay_frames_stop_at_to_lap():
    """Spoiler boundary: the bulk endpoint returns laps from_lap..to_lap only,
    each built as of its own lap, without the cumulative histories."""
    response = client.get("/api/replay/2023_bahrain/frames?from_lap=3&to_lap=6")
    assert response.status_code == 200
    frames = response.json()["frames"]
    assert [f["lap"] for f in frames] == [3, 4, 5, 6]
    for f in frames:
        assert "pit_stops_history" not in f and "race_control_events" not in f
        assert all(p["lap"] == f["lap"] for p in f["pit_stops"])
        assert all(m["lap"] == f["lap"] for m in f["race_control"])
    assert client.get("/api/replay/2023_bahrain/frames?from_lap=9&to_lap=4").status_code == 422


@needs_data
def test_race_drivers_have_team_colours():
    response = client.get("/api/race/2023_bahrain/drivers")
    assert response.status_code == 200
    drivers = {d["driver"]: d for d in response.json()}
    assert drivers["VER"]["team"] == "Red Bull Racing"
    assert drivers["VER"]["team_color"].startswith("#")
    assert client.get("/api/race/not_a_race/drivers").status_code == 404


@needs_data
def test_track_outline_and_fallback():
    outline = client.get("/api/track/2023_bahrain").json()
    assert len(outline["points"]) == 480 and outline["corners"]
    # No telemetry in the cache for this race: the nearest season's outline,
    # labelled as borrowed.
    borrowed = client.get("/api/track/2018_bahrain").json()
    assert borrowed["race_id"] == "2018_bahrain"
    assert borrowed["borrowed_from"].endswith("_bahrain")


@needs_build
def test_spa_fallback_serves_index_but_not_for_api():
    page = client.get("/2023_bahrain/race?lap=20")
    assert page.status_code == 200
    assert "<div id=\"root\">" in page.text
    assert client.get("/api/no_such_endpoint").status_code == 404


def _sse_events(text: str) -> list[tuple[str, dict]]:
    import json as _json
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            out.append((lines["event"], _json.loads(lines["data"])))
    return out


def test_strategy_stream_reports_progress_then_the_same_result_shape():
    response = client.get("/api/strategy/2023_bahrain/20/stream?driver=VER&engine=search&sims=40")
    assert response.status_code == 200
    events = _sse_events(response.text)
    kinds = [e for e, _ in events]
    assert "progress" in kinds and kinds[-1] == "result"
    laps = [d for e, d in events if e == "progress" and d["phase"] == "simulating"]
    assert laps and all(0 <= d["done"] <= d["total"] for d in laps)
    rec = events[-1][1]
    for key in ("action", "expected_position", "candidates", "engine"):
        assert key in rec


def test_simulation_stream_fills_in_by_batch():
    response = client.get("/api/simulation/2023_bahrain/20/stream?driver=VER&sims=100&batch=50&seed=7")
    events = _sse_events(response.text)
    assert [e for e, _ in events] == ["progress", "result"]
    first, last = events[0][1], events[1][1]
    assert first["done"] == 50 and last["done"] == 100 and last["seed"] == 7
    for plan in last["plans"]:
        assert sum(plan["counts"].values()) == plan["n"] == 100
        assert sum(plan["gap_counts"]) == 100
        assert len(plan["gap_counts"]) == len(last["gap_edges"]) - 1


@needs_data
def test_tyre_curves_both_models():
    bayes = client.get("/api/tyre/2023_bahrain/VER/20/curves?model=bayes").json()
    assert set(bayes["curves"]) == {"SOFT", "MEDIUM", "HARD"}
    point = bayes["curves"]["SOFT"][10]
    assert point["lo"] <= point["loss"] <= point["hi"]
    assert bayes["compound"] and bayes["pit_loss_s"] > bayes["pit_loss_safety_car_s"] > 0
    xgb = client.get("/api/tyre/2023_bahrain/VER/20/curves?model=xgboost").json()
    assert "lo" not in xgb["curves"]["SOFT"][10]  # a point estimate: no invented range


@needs_data
def test_reveal_returns_only_what_came_after():
    r = client.get("/api/reveal/2023_bahrain/VER?after_lap=20").json()
    assert all(s["lap"] > 20 for s in r["stops"])
    assert r["final_position"] == 1 and r["finished"]


@needs_data
def test_capabilities_match_what_is_on_disk():
    from src.models.lap_time_gnn import MODEL_DIR
    caps = client.get("/api/capabilities").json()
    assert caps["gnn"] == (MODEL_DIR / "meta.json").exists()
    assert caps["bayes_tyre"] is True
