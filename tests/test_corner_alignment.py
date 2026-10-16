"""Regression: corner time loss must not depend on per-lap distance drift or sample phase.

Bahrain 2023 lap 20 (VER vs PER) showed T13 -0.64 s / T15 +0.64 s, a mirror image the
continuous gap trace did not. FastF1's add_distance() integrates speed, so each lap's
Distance axis is slightly off; corner windows then cover different track positions in
the two laps and time moves from one corner to its neighbour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.performance.corner import analyze_corner_performance, build_corner_telemetry

TRACK_LEN = 5000.0
CORNERS = [600.0, 1500.0, 2300.0, 3100.0, 3900.0, 4600.0]


def _speed_at(pos: np.ndarray) -> np.ndarray:
    """Fast straights (~300 km/h) with a ~100 km/h dip at each corner."""
    s = np.full_like(pos, 300.0)
    for c in CORNERS:
        s -= 200.0 * np.exp(-(((pos - c) / 60.0) ** 2))
    return s


def _lap(drift: float, phase: float, hz: float = 4.0) -> pd.DataFrame:
    """The same physical lap, sampled at hz with a given start phase. ``drift`` scales the
    reported Distance axis the way integrating a biased speed signal does."""
    fine = np.arange(0, TRACK_LEN, 0.5)
    v = _speed_at(fine) / 3.6
    t_fine = np.concatenate([[0.0], np.cumsum(0.5 / v[:-1])])
    ts = np.arange(phase, t_fine[-1], 1.0 / hz)
    pos = np.interp(ts, t_fine, fine)
    return pd.DataFrame({
        "Time": pd.to_timedelta(ts, unit="s"),
        "Speed": _speed_at(pos),
        "Throttle": 50.0,
        "Brake": _speed_at(pos) < 250.0,
        "nGear": 5,
        "Distance": pos * (1.0 + drift),
    })


class _FakeLap:
    def __init__(self, df): self._df = df
    def get_car_data(self): return self
    def add_distance(self): return self._df


class _FakeLaps:
    def __init__(self, df): self.empty = False; self._lap = _FakeLap(df)
    def pick_drivers(self, _): return self
    def pick_laps(self, _): return self
    @property
    def iloc(self): return [self._lap]


class _FakeSession:
    def __init__(self, df):
        self.laps = _FakeLaps(df)
        corners = pd.DataFrame({"Number": range(1, len(CORNERS) + 1), "Letter": "", "Distance": CORNERS})
        self._info = type("Info", (), {"corners": corners})()
    def get_circuit_info(self): return self._info


def _ct(drift, phase):
    ref = TRACK_LEN * 1.0
    return build_corner_telemetry(_FakeSession(_lap(drift, phase)), "XXX", 1, reference_length=ref)


def test_identical_laps_with_distance_drift_show_no_corner_loss():
    result = analyze_corner_performance(_ct(0.015, 0.0), _ct(0.0, 0.11))
    worst = max(abs(c["time_lost_s"]) for c in result["corners"])
    assert worst < 0.02, [c["time_lost_s"] for c in result["corners"]]


def test_corner_losses_are_not_mirror_images():
    result = analyze_corner_performance(_ct(-0.02, 0.07), _ct(0.01, 0.0))
    losses = [c["time_lost_s"] for c in result["corners"]]
    assert max(abs(x) for x in losses) < 0.03, losses  # was +/-0.25 s per corner before the fix
