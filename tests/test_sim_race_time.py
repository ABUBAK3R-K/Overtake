"""The simulator carries cumulative race time per car; gaps are derived from it."""

from __future__ import annotations

import numpy as np

from src.simulation.monte_carlo import run_monte_carlo_batch
from src.simulation.state import RaceState


def _state(elapsed=True):
    drivers = ["AAA", "BBB", "CCC"]
    return RaceState(
        race_id="x_synthetic", lap=10,
        positions={d: i + 1 for i, d in enumerate(drivers)},
        gaps={"AAA": 0.0, "BBB": 3.0, "CCC": 9.0},
        tyres={d: ("MEDIUM", 8) for d in drivers}, safety_car=False, total_laps=20,
        circuit="Nowhere", last_lap_times={d: 90.0 for d in drivers},
        elapsed_s={"AAA": 900.0, "BBB": 903.0, "CCC": 909.0} if elapsed else {},
    )


def _run(state):
    return run_monte_carlo_batch(
        state, [{"strategy": {}}], target_driver="BBB", n_sims=200, seed=1,
        lap_time_predictor=None, return_samples=True,
    )[0]


def test_race_time_is_a_time_not_a_gap():
    r = _run(_state())
    t = np.array(r["final_race_times"])
    # 10 laps left at ~90 s on top of ~903 s so far
    assert 1750 < t.mean() < 1900
    assert r["race_time_absolute"] is True
    assert abs(r["race_time_mean_s"] - t.mean()) < 0.01


def test_gap_outputs_unchanged_by_race_time():
    with_t, without_t = _run(_state(True)), _run(_state(False))
    assert with_t["final_times"] == without_t["final_times"]
    assert with_t["final_positions"] == without_t["final_positions"]
    assert without_t["race_time_absolute"] is False


def test_race_time_never_below_gap():
    r = _run(_state())
    assert all(rt >= g for rt, g in zip(r["final_race_times"], r["final_times"]))
