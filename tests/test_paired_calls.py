"""Calls carry a paired confidence interval and say when they are a coin flip."""

from __future__ import annotations

import numpy as np

from src.simulation.state import RaceState
from src.strategy.optimizer import get_strategy_recommendation, paired_difference


def test_paired_interval_beats_unpaired_when_noise_is_shared():
    rng = np.random.default_rng(0)
    shared = rng.integers(1, 15, size=400)  # luck both plans share (safety cars etc.)
    a = shared + 0
    b = shared + (rng.random(400) < 0.15)   # B is 0.15 positions worse on average
    r = paired_difference(list(a), list(b))
    assert r["mean_diff"] < 0
    assert r["ci_95"][1] < 0 and not r["coin_flip"]   # shared luck cancelled: clearly better
    # the unpaired standard error would have been ~0.4, far wider than the effect
    assert np.std(a) / np.sqrt(400) > 0.15


def test_identical_plans_are_a_coin_flip():
    rng = np.random.default_rng(1)
    a = rng.integers(1, 10, size=300)
    noise = rng.integers(-1, 2, size=300)
    r = paired_difference(list(a), list(a + noise))
    assert r["coin_flip"] is True and r["ci_95"][0] <= 0 <= r["ci_95"][1]


def test_recommendation_reports_pairing_fields():
    drivers = ["AAA", "BBB", "CCC", "DDD"]
    state = RaceState(
        race_id="x_synthetic", lap=20, positions={d: i + 1 for i, d in enumerate(drivers)},
        gaps={"AAA": 0.0, "BBB": 2.0, "CCC": 5.0, "DDD": 8.0},
        tyres={d: ("MEDIUM", 18) for d in drivers}, safety_car=False, total_laps=50,
        circuit="Nowhere", last_lap_times={d: 90.0 for d in drivers},
    )
    rec = get_strategy_recommendation(state, target_driver="BBB", n_sims=60)
    assert rec["n_sims"] == 60
    assert isinstance(rec["coin_flip"], bool)
    decisive = rec["vs_stay_out"] or rec["vs_runner_up"]
    assert decisive["coin_flip"] == rec["coin_flip"]
    assert decisive["ci_95"][0] <= decisive["mean_diff"] <= decisive["ci_95"][1]
    if rec["coin_flip"]:
        assert "coin flip" in rec["reasoning"]
