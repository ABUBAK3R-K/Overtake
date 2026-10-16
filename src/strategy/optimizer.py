"""Strategy Optimizer Engine (Design.md Section 6.7).

Evaluates candidate pit stop strategies (pit lap windows × compound choices)
via Monte Carlo simulation and selects the optimal call.
Locked interface contract per Design.md Section 5 and overtake-15-day-sprint-plan.md Day 8.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
from src.simulation.monte_carlo import run_monte_carlo_batch
from src.simulation.state import RaceState

log = logging.getLogger("overtake.strategy.optimizer")

CANDIDATE_DRY_COMPOUNDS = ["HARD", "MEDIUM", "SOFT"]

# Simulated races per plan. Design.md 6.6 targets >= 1000 but that takes 30-60 s per call here (500: ~25 s),
# so the interactive default is 500; set OVERTAKE_SIMS=1000 (backtests, offline runs) to meet the target.
DEFAULT_SIMS = int(os.environ.get("OVERTAKE_SIMS", "500"))


def generate_candidate_strategies(
    state: RaceState,
    target_driver: str,
) -> list[dict[str, Any]]:
    """Generate plausible candidate pit strategies from current race state."""
    current_lap = state.lap
    total_laps = state.total_laps
    remaining_laps = total_laps - current_lap

    if remaining_laps <= 1:
        return [{"name": "STAY_OUT", "pit_laps": [], "compounds": []}]

    current_compound, current_age = state.tyres.get(target_driver, ("MEDIUM", 1))

    candidates: list[dict[str, Any]] = []

    # 1. Baseline: Stay out (no more pit stops)
    candidates.append({
        "name": "STAY_OUT",
        "action": "STAY OUT",
        "pit_laps": [],
        "compounds": [],
        "description": "Stay out to the end on current set",
    })

    # Available new compounds (prefer switching compounds to satisfy 2-compound rule)
    available_compounds = [c for c in CANDIDATE_DRY_COMPOUNDS if c != current_compound] or CANDIDATE_DRY_COMPOUNDS

    # 2. Pit this lap / next lap (Box Now)
    for comp in available_compounds:
        # Check if compound is viable for remaining distance
        if comp == "SOFT" and remaining_laps > 18:
            continue  # Softs won't survive
        candidates.append({
            "name": f"BOX_NOW_{comp}",
            "action": "BOX THIS LAP",
            "pit_laps": [current_lap + 1],
            "compounds": [comp],
            "description": f"Box now on Lap {current_lap + 1} for {comp}",
        })

    # 3. Pit in short window (+2 to +8 laps) if sufficient race remaining
    for offset in [3, 6, 10]:
        target_pit_lap = current_lap + offset
        if target_pit_lap < total_laps - 3:
            for comp in available_compounds:
                if comp == "SOFT" and (total_laps - target_pit_lap) > 18:
                    continue
                candidates.append({
                    "name": f"BOX_LAP_{target_pit_lap}_{comp}",
                    "action": f"BOX IN {offset} LAPS",
                    "pit_laps": [target_pit_lap],
                    "compounds": [comp],
                    "description": f"Extend stint to Lap {target_pit_lap}, then switch to {comp}",
                })

    # 4. Two-stop option if current tyre is very old and long race remains
    if remaining_laps >= 25:
        first_stop = current_lap + 1
        second_stop = current_lap + 1 + (remaining_laps // 2)
        candidates.append({
            "name": "TWO_STOP_MED_HARD",
            "action": "2-STOP AGGRESSIVE",
            "pit_laps": [first_stop, second_stop],
            "compounds": ["MEDIUM", "HARD"],
            "description": f"2-Stop strategy: Box Lap {first_stop} (MED) and Lap {second_stop} (HARD)",
        })

    return candidates


def signal_notes(state: RaceState, plan: dict[str, Any]) -> list[str]:
    """Plain-language caveats for a call that rests on weak signal (era-aware: thresholds come from the era profile).

    * compounds the tyre model cannot tell apart, when the plan involves choosing a compound;
    * a circuit the tyre model was never trained on.
    """
    notes: list[str] = []
    try:
        from src.eras import get_era
        from src.models.tyre import _default_model, predict_tyre_degradation
        era = get_era(state.race_id)
        horizon = int(era.get("weak_signal.horizon_laps", 20))
        threshold = float(era.get("weak_signal.compound_spread_s.value", 0.4))
        temp = float(state.weather.get("track_temp", 30.0)) if state.weather else 30.0
        wear = [float(predict_tyre_degradation(c, horizon, state.circuit, temp)) for c in ("SOFT", "MEDIUM", "HARD")]
        spread = max(wear) - min(wear)
        if plan.get("pit_laps") and spread < threshold:
            notes.append(
                f"The tyre model sees almost no difference between the compounds here (under {threshold:.1f} seconds "
                f"over {horizon} laps), so the choice of tyre is not what decides this call.")
        model = _default_model()
        known = getattr(model, "circuits", None)
        if known and state.circuit not in known:
            notes.append(
                f"{state.circuit} is not in the tyre model's training data, so tyre wear here is estimated from other circuits.")
    except Exception:
        log.debug("signal notes unavailable", exc_info=True)
    return notes


def describe_plan(candidate: dict[str, Any], lap: int) -> str:
    """Plain-English plan, e.g. 'stay out', 'box now for Hard', 'box on lap 31 for Medium'."""
    pit_laps = candidate.get("pit_laps") or []
    compounds = [str(c).capitalize() for c in candidate.get("compounds") or []]
    if not pit_laps:
        return "stay out"
    first = "box now" if pit_laps[0] <= lap + 1 else f"box on lap {pit_laps[0]}"
    text = f"{first} for {compounds[0]}"
    if len(pit_laps) > 1:
        text += f", then lap {pit_laps[1]} for {compounds[1]}"
    return text


def explain_choice(best: dict[str, Any], evaluated: list[dict[str, Any]], lap: int) -> str:
    """Why `best` won, in the simulator's own numbers: it against staying out
    and against the runner-up."""
    ranked = sorted(evaluated, key=lambda c: c["expected_position"])
    stay = next((c for c in evaluated if not c.get("pit_laps")), None)
    text = (f"Of {len(evaluated)} plans simulated, {describe_plan(best, lap)} finishes best "
            f"on average (P{best['expected_position']:.1f}).")
    if stay is not None and stay is not best:
        text += f" Staying out: P{stay['expected_position']:.1f}."
    runner = next((c for c in ranked if c is not best), None)
    if runner is not None and runner is not stay:
        text += f" Next best, {describe_plan(runner, lap)}: P{runner['expected_position']:.1f}."
    return text[0].upper() + text[1:]


def paired_difference(positions_a: list[int], positions_b: list[int], z: float = 1.96) -> dict[str, Any]:
    """Plan A minus plan B in finishing position, simulation by simulation.

    The batch shares its random draws across plans (common random numbers), so simulation i of
    A and of B saw the same safety cars and noise: the per-simulation difference removes that
    shared luck and its interval is much tighter than comparing two separate means. Negative
    ``mean_diff`` means A finishes ahead. ``coin_flip`` is true when the interval spans zero.
    """
    a = np.asarray(positions_a, dtype=float)
    b = np.asarray(positions_b, dtype=float)
    n = min(len(a), len(b))
    if n < 2:
        return {"mean_diff": 0.0, "ci_95": [0.0, 0.0], "n": n, "coin_flip": True}
    d = a[:n] - b[:n]
    mean = float(d.mean())
    half = z * float(d.std(ddof=1)) / np.sqrt(n)
    lo, hi = mean - half, mean + half
    return {"mean_diff": round(mean, 3), "ci_95": [round(float(lo), 3), round(float(hi), 3)], "n": n, "coin_flip": bool(lo <= 0.0 <= hi)}


def get_strategy_recommendation(
    state: RaceState,
    target_driver: str = "VER",
    n_sims: int | None = None,
    progress=None,
) -> dict[str, Any]:
    """Calculate the optimal pit/tyre strategy recommendation for target_driver
    across candidate strategies using Monte Carlo forward simulations (FR-6).

    Interface contract:
        Returns {
            'target_driver': str,
            'action': str,
            'tyre': str,
            'pit_lap': int | None,
            'expected_gain': float,
            'confidence': float,
            'expected_position': float,
            'position_std': float,
            'win_prob': float,
            'podium_prob': float,
            'points_prob': float,
            'percentiles': dict,
            'ci_95': list[float],
            'candidates': list[dict],
            'reasoning': str,
        }
    """
    n_sims = n_sims or DEFAULT_SIMS
    candidates = generate_candidate_strategies(state, target_driver)

    evaluated_candidates = []
    baseline_result = None

    # All candidates in one batched simulation (paired: same random draws)
    sim_results = run_monte_carlo_batch(
        state, [{"strategy": c} for c in candidates],
        target_driver=target_driver, n_sims=n_sims, progress=progress, return_samples=True,
    )
    samples: dict[str, list[int]] = {}
    for candidate, sim_res in zip(candidates, sim_results):
        samples[candidate["name"]] = sim_res.get("final_positions", [])
        cand_data = {
            **candidate,
            "expected_position": sim_res["expected_position"],
            "position_std": sim_res["position_std"],
            "win_prob": sim_res["win_prob"],
            "podium_prob": sim_res["podium_prob"],
            "points_prob": sim_res["points_prob"],
            "percentiles": sim_res["percentiles"],
            "ci_95": sim_res["ci_95_expected_pos"],
            "finish_prob_by_position": sim_res["finish_prob_by_position"],
            "expected_time": sim_res["expected_time"],
            "time_std": sim_res["time_std"],
        }
        evaluated_candidates.append(cand_data)
        if candidate["name"] == "STAY_OUT":
            baseline_result = cand_data

    if baseline_result is None and evaluated_candidates:
        baseline_result = evaluated_candidates[0]

    baseline_exp_pos = baseline_result["expected_position"] if baseline_result else 1.0

    # Best candidate minimizes expected position (1 is best, 20 is worst)
    best_candidate = min(
        evaluated_candidates,
        key=lambda c: c["expected_position"],
    )

    # Position gain relative to baseline (positive = positions gained)
    expected_gain = round(baseline_exp_pos - best_candidate["expected_position"], 2)

    # Confidence calculation based on podium probability or position certainty
    confidence = round(float(best_candidate["podium_prob"] if best_candidate["podium_prob"] > 0.1 else best_candidate["win_prob"]), 2)
    if confidence == 0.0:
        confidence = 0.75  # Default reasonable baseline confidence

    action = best_candidate.get("action", "STAY OUT")
    compounds = best_candidate.get("compounds", [])
    tyre = compounds[0] if compounds else state.tyres.get(target_driver, ("MEDIUM", 1))[0]
    pit_laps = best_candidate.get("pit_laps", [])
    pit_lap = pit_laps[0] if pit_laps else None

    # Paired comparison of the call against staying out and against the runner-up. A call whose
    # interval spans zero is a coin flip, whatever its point estimate says.
    best_pos = samples.get(best_candidate["name"], [])
    stay = next((c for c in evaluated_candidates if not c.get("pit_laps")), None)
    runner = next((c for c in sorted(evaluated_candidates, key=lambda c: c["expected_position"])
                   if c is not best_candidate), None)
    vs_stay = (paired_difference(best_pos, samples[stay["name"]])
               if stay is not None and stay is not best_candidate else None)
    vs_runner = (paired_difference(best_pos, samples[runner["name"]])
                 if runner is not None else None)
    decisive = vs_stay if vs_stay is not None else vs_runner
    coin_flip = bool(decisive["coin_flip"]) if decisive is not None else False

    # Reasoning built only from what was simulated
    reasoning = explain_choice(best_candidate, evaluated_candidates, state.lap)
    if coin_flip:
        reasoning += " This is a coin flip: the simulated difference is within noise."

    return {
        "target_driver": target_driver,
        "action": action,
        "tyre": tyre,
        "pit_lap": pit_lap,
        "expected_gain": expected_gain,
        "confidence": confidence,
        "expected_position": best_candidate["expected_position"],
        "position_std": best_candidate["position_std"],
        "win_prob": best_candidate["win_prob"],
        "podium_prob": best_candidate["podium_prob"],
        "points_prob": best_candidate["points_prob"],
        "percentiles": best_candidate["percentiles"],
        "ci_95": best_candidate["ci_95"],
        "reasoning": reasoning,
        "n_sims": n_sims,
        "signal_notes": signal_notes(state, best_candidate),
        "coin_flip": coin_flip,
        "vs_stay_out": vs_stay,
        "vs_runner_up": ({**vs_runner, "plan": runner["name"]} if vs_runner is not None else None),
        "candidates": evaluated_candidates,
        # The full chosen plan (a two-stop keeps both stops, unlike pit_lap/tyre).
        "strategy": {k: best_candidate.get(k) for k in ("name", "pit_laps", "compounds")},
    }
