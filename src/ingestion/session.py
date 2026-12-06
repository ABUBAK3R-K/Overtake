"""FastF1 setup and race-session loading.

Every ingestion function takes an already-loaded FastF1 session, so the
(slow) network/cache load happens exactly once per race, here.
"""

import tomllib
from functools import lru_cache
from pathlib import Path

import fastf1

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RACES_CONFIG = REPO_ROOT / "configs" / "races.toml"
# 2025+ (OpenF1-sourced); races.toml stays the frozen 2018-2024 list.
RACES_CONFIG_OPENF1 = REPO_ROOT / "configs" / "races_2025_2026.toml"
RACE_DISTANCES = REPO_ROOT / "configs" / "race_distances.toml"
DEFAULT_RACE_DISTANCE = 57


@lru_cache(maxsize=1)
def _race_distances() -> dict:
    with RACE_DISTANCES.open("rb") as f:
        return tomllib.load(f)


def scheduled_laps(race_id: str) -> int | None:
    """Distance known before the start, independent of the historical finish."""
    distances = _race_distances()
    return distances["by_race"].get(race_id, distances["by_session"].get(race_id.partition("_")[2]))


def enable_cache() -> None:
    """Point FastF1 at data/cache/ so each race is downloaded only once.

    After the first download, loading a race works fully offline, which is
    what makes results reproducible (PRD Section 7).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))


def load_race_list() -> list[dict]:
    """The fixed race list: configs/races.toml (2018-2024, FastF1) then
    configs/races_2025_2026.toml (OpenF1) when present. Every entry carries `format`
    ("race" or "sprint"), `source` ("fastf1" or "openf1") and `new_circuit`."""
    races: list[dict] = []
    for path in (RACES_CONFIG, RACES_CONFIG_OPENF1):
        if path.exists():
            with open(path, "rb") as f:
                races += tomllib.load(f)["races"]
    for r in races:
        r.setdefault("format", "race")
        r.setdefault("source", "fastf1")
        r.setdefault("new_circuit", False)
        r.setdefault("exclude_from_models", False)
    return races


def excluded_from_models() -> set[str]:
    """race_ids kept for display but not used to train or score models (measured source-data holes)."""
    return {r["race_id"] for r in load_race_list() if r["exclude_from_models"]}


def load_race_session(season: int, round_number: int, telemetry: bool = True):
    """Load a race ("R") session with laps, telemetry, weather and messages.

    We load weather and race-control messages too even though those tables
    are ingested on the Decision-Making lane: they live in the same cached
    session, and loading them here means both lanes read one identical copy.
    """
    enable_cache()
    session = fastf1.get_session(season, round_number, "R")
    session.load(laps=True, telemetry=telemetry, weather=True, messages=True)
    return session
