"""Era profiles: one loader, every numeric entry carries provenance, no stray season checks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.eras import all_eras, get_era, shrink

ROOT = Path(__file__).resolve().parents[1]


def test_seasons_resolve_to_the_right_profile():
    assert get_era(2022).id == get_era(2025).id == get_era("2024_bahrain").id == "ground_effect"
    assert get_era(2026).id == get_era("2026_malaysia_sprint").id == "reg_2026"
    assert get_era(2019).id == "ground_effect"  # pre-2022 falls back to the nearest era's priors


def test_two_eras_differ_where_it_matters():
    old, new = get_era(2025), get_era(2026)
    assert old.grid_size == 20 and new.grid_size == 22
    assert old.aid["kind"] == "drs" and new.aid["kind"] == "overtake_proximity"
    assert new.aid["era_channel"] == 1


def test_every_numeric_leaf_has_provenance():
    def walk(node, path):
        if isinstance(node, dict):
            if "value" in node:
                assert "provenance" in node, f"{path} has a value but no provenance"
                assert node["provenance"]["kind"] in {"prior", "measured"}, path
                if node["provenance"]["kind"] == "measured":
                    assert {"n", "ci95"} <= set(node["provenance"]), f"{path}: measured needs n and ci95"
            elif isinstance(node.get("provenance"), dict) and node["provenance"].get("kind") == "measured":
                assert {"n", "ci95"} <= set(node["provenance"]), f"{path}: measured needs n and ci95"
            for k, v in node.items():
                walk(v, f"{path}.{k}")
    for era in all_eras():
        walk(era.raw, era.id)


def test_pit_loss_falls_back_to_pooled_and_uses_circuit_when_present():
    era = get_era(2025)
    assert era.pit_loss("2025_nowhere") == era.pit_loss(None)            # no circuit entry: pooled
    assert era.pit_loss("2025_nowhere", safety_car=True) < era.pit_loss("2025_nowhere")
    # a measured circuit entry (needs the ingested library to have been measured) overrides the pooled value
    if "bahrain" in (era.get("pit_loss.green.circuits") or {}):
        assert era.pit_loss("2024_bahrain") == era.get("pit_loss.green.circuits.bahrain.value")


def test_shrinkage_moves_small_samples_toward_pooled():
    assert shrink(30.0, n=1, pooled=22.0, k=4) == pytest.approx(23.6)
    assert shrink(30.0, n=1000, pooled=22.0, k=4) == pytest.approx(30.0, abs=0.05)
    assert shrink(30.0, n=0, pooled=22.0, k=4) == 22.0


def test_pre_2022_priors_are_flagged_unverified():
    unverified = get_era(2026).unverified()
    assert "overtaking_aid" in unverified          # the 2026 aid's effect is not measured yet
    assert all(p.split(".")[0] in {"pit_loss", "safety_car_rates", "overtaking_aid", "grid", "points", "mandatory_compound_rule", "weak_signal"} for p in unverified)


def test_no_scattered_era_checks_in_code():
    pattern = re.compile(r"(season|year)\s*(>=|>|<=|<|==)\s*20(2[2-9])")
    offenders = []
    for base in ("src", "backend"):
        for py in (ROOT / base).rglob("*.py"):
            if py.name == "eras.py":
                continue
            for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{py.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not offenders, offenders
