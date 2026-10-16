"""Era profiles: the one place that knows how 2022-25 and 2026 differ.

Simulator, models and API read ``get_era(...)``; nothing else may branch on the season. A
profile lives in ``configs/eras/<name>.yaml`` and every numeric entry there carries provenance:

    {value: 22.0, provenance: {kind: prior, note: ...}}                      # flagged prior
    {value: 21.4, provenance: {kind: measured, n: 212, ci95: [21.1, 21.7]}}  # from our data

Per-circuit entries with few samples are shrunk toward the pooled estimate
(``shrink``): value = (n * mean + k * pooled) / (n + k), k = ``shrinkage_k`` in the profile.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ERAS_DIR = Path(__file__).resolve().parents[1] / "configs" / "eras"


@dataclass(frozen=True)
class Era:
    id: str
    name: str
    seasons: tuple[int, ...]
    raw: dict[str, Any] = field(repr=False)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, path: str, default: Any = None) -> Any:
        """Dotted lookup, e.g. ``era.get("overtaking_aid.kind")``."""
        node: Any = self.raw
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    # ── pit loss ─────────────────────────────────────────────────────────────
    def pit_loss(self, circuit: str | None, safety_car: bool = False) -> float:
        """Seconds lost to a stop at ``circuit`` (a race_id suffix such as ``bahrain``): the
        circuit's shrunk estimate when we have one, else the era's pooled value."""
        block = self.raw["pit_loss"]["safety_car" if safety_car else "green"]
        key = _circuit_key(circuit)
        entry = (block.get("circuits") or {}).get(key)
        if entry is not None:
            return float(entry["value"])
        return float(block["pooled"]["value"])

    # ── rules ────────────────────────────────────────────────────────────────
    @property
    def grid_size(self) -> int:
        return int(self.raw["grid"]["size"]["value"])

    @property
    def mandatory_compound_rule(self) -> dict[str, Any]:
        return self.raw["mandatory_compound_rule"]

    def points_for(self, position: int, sprint: bool = False) -> float:
        table = self.raw["points"]["sprint" if sprint else "race"]["value"]
        return float(table[position - 1]) if 1 <= position <= len(table) else 0.0

    @property
    def aid(self) -> dict[str, Any]:
        """Overtaking aid: ``kind``, ``gap_threshold_s`` and the GNN edge feature name."""
        return self.raw["overtaking_aid"]

    def unverified(self) -> list[str]:
        """Paths of entries still flagged as priors (what the data has not yet confirmed)."""
        out: list[str] = []

        def walk(node: Any, path: str) -> None:
            if isinstance(node, dict):
                prov = node.get("provenance")
                if isinstance(prov, dict) and prov.get("kind") == "prior":
                    out.append(path)
                for k, v in node.items():
                    if k != "provenance":
                        walk(v, f"{path}.{k}" if path else str(k))

        walk(self.raw, "")
        return out


def _circuit_key(circuit: str | None) -> str:
    """'2025_bahrain' / 'Bahrain' / 'bahrain_sprint' -> 'bahrain'."""
    if not circuit:
        return ""
    c = circuit.lower().strip()
    c = re.sub(r"^\d{4}_", "", c)
    c = re.sub(r"_sprint$", "", c)
    return c.replace(" ", "_")


def shrink(mean: float, n: int, pooled: float, k: float) -> float:
    """Empirical-Bayes style shrinkage of a small-sample mean toward the pooled estimate."""
    return (n * mean + k * pooled) / (n + k) if (n + k) > 0 else pooled


def _merge(base: dict, over: dict) -> dict:
    """Deep merge: ``over`` wins, dicts merge key by key."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@lru_cache(maxsize=None)
def _load(name: str) -> Era:
    """The hand-written profile, with ``configs/eras/measured/<name>.yaml`` (written by
    scripts/measure_eras.py) merged over it: measured entries replace the flagged priors."""
    raw = yaml.safe_load((ERAS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    measured = ERAS_DIR / "measured" / f"{name}.yaml"
    if measured.exists():
        raw = _merge(raw, yaml.safe_load(measured.read_text(encoding="utf-8")) or {})
    return Era(id=raw["id"], name=raw["name"], seasons=tuple(raw["seasons"]), raw=raw)


def all_eras() -> list[Era]:
    return [_load(p.stem) for p in sorted(ERAS_DIR.glob("*.yaml"))]


def get_era(season_or_race_id: int | str) -> Era:
    """The profile for a season (``2026``) or a race_id (``"2026_malaysia"``).

    Seasons before 2022 (the older races in the library) have no profile of their own; they
    use the ground-effect profile's priors, which is flagged by ``Era.seasons`` not listing them.
    """
    eras = all_eras()
    try:
        season = int(str(season_or_race_id)[:4]) if not isinstance(season_or_race_id, int) else season_or_race_id
    except ValueError:  # not a season-prefixed id (synthetic races in tests): the default profile
        return _load("2022_2025")
    for era in eras:
        if season in era.seasons:
            return era
    return min(eras, key=lambda e: min(e.seasons))  # pre-2022: nearest era's priors
