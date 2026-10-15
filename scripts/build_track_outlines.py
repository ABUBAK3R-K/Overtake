"""Extract one circuit outline per race from the FastF1 cache (dashboard map).

Writes data/processed/track_outline/<race_id>.json: the X/Y trace of the
race's fastest lap, resampled to evenly spaced points by distance, rotated
the way FastF1's circuit info draws the track, and scaled into a 1000-unit
box. Corner positions come along when circuit info is available.

The fastest lap is a whole-race attribute, but only its *shape* is used:
the outline of the track is known before the race starts, so this does not
leak anything into a replay. Nothing else from the lap is stored.

Resumable: races with an outline already on disk are skipped (--force
rebuilds). Reads the local cache only; loading a session with telemetry
takes tens of seconds, so the full list runs for a while.

  python scripts/build_track_outlines.py               # every race in configs/races.toml
  python scripts/build_track_outlines.py 2023_bahrain  # specific race(s)
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.session import PROCESSED_DIR, load_race_list  # noqa: E402

import fastf1  # noqa: E402

OUT_DIR = PROCESSED_DIR / "track_outline"
N_POINTS = 480
BOX = 1000.0

log = logging.getLogger("track_outline")


def _rotate(xy: np.ndarray, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return xy @ rot


def build_outline(race: dict) -> dict:
    fastf1.Cache.enable_cache(str(ROOT / "data" / "cache"))
    session = fastf1.get_session(int(race["season"]), int(race["round"]), "R")
    session.load(laps=True, telemetry=True, weather=False, messages=False)

    # Fastest lap first; some 2018 sessions lack telemetry for that driver,
    # so fall back to the next-fastest lap that has it.
    lap, tel = None, None
    for _, candidate in session.laps.dropna(subset=["LapTime"]).sort_values("LapTime").head(15).iterrows():
        try:
            tel = candidate.get_telemetry()[["Distance", "X", "Y"]].dropna()
        except Exception:
            continue
        if len(tel) > 100:
            lap = candidate
            break
    if lap is None:
        raise RuntimeError("no lap with position data among the 15 fastest")
    tel = tel[np.isfinite(tel["Distance"])].drop_duplicates("Distance").sort_values("Distance")
    length = float(tel["Distance"].iloc[-1])

    # Evenly spaced by distance, so a fraction of the lap maps to a point index.
    grid = np.linspace(0.0, length, N_POINTS, endpoint=False)
    xy = np.column_stack([np.interp(grid, tel["Distance"], tel["X"]),
                          np.interp(grid, tel["Distance"], tel["Y"])])

    rotation, corners_raw = 0.0, None
    try:
        info = session.get_circuit_info()
        rotation = float(info.rotation)
        corners_raw = info.corners
    except Exception as exc:  # circuit info is optional; the outline is not
        log.warning("%s: no circuit info (%s)", race["race_id"], exc)

    xy = _rotate(xy, rotation)
    xy[:, 1] *= -1  # screen y grows downwards
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    scale = BOX / float((hi - lo).max())
    pad = (BOX - (hi - lo) * scale) / 2
    to_box = lambda p: (p - lo) * scale + pad  # noqa: E731

    pts = to_box(xy)
    corners = []
    if corners_raw is not None and len(corners_raw):
        cxy = _rotate(corners_raw[["X", "Y"]].to_numpy(dtype=float), rotation)
        cxy[:, 1] *= -1
        cxy = to_box(cxy)
        for (_, c), (cx, cy) in zip(corners_raw.iterrows(), cxy):
            letter = c.get("Letter") or ""
            corners.append({
                "label": f"{int(c['Number'])}{letter if isinstance(letter, str) else ''}",
                "x": round(float(cx), 1), "y": round(float(cy), 1),
                "fraction": round(float(c["Distance"]) / length, 4),
            })

    return {
        "race_id": race["race_id"],
        "circuit": race.get("circuit"),
        "length_m": round(length, 1),
        "reference": {"driver": str(lap["Driver"]), "lap": int(lap["LapNumber"])},
        "box": BOX,
        "points": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
        "corners": corners,
    }


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fastf1").setLevel(logging.WARNING)
    force = "--force" in argv
    wanted = [a for a in argv if not a.startswith("--")]
    races = [r for r in load_race_list() if not wanted or r["race_id"] in wanted]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    failed = []
    for i, race in enumerate(races, 1):
        out = OUT_DIR / f"{race['race_id']}.json"
        if out.exists() and not force:
            continue
        t0 = time.time()
        try:
            outline = build_outline(race)
        except Exception as exc:
            log.error("[%d/%d] %s failed: %s", i, len(races), race["race_id"], exc)
            failed.append(race["race_id"])
            continue
        out.write_text(json.dumps(outline, separators=(",", ":")), encoding="utf-8")
        log.info("[%d/%d] %s: %d corners, %.0fs", i, len(races), race["race_id"],
                 len(outline["corners"]), time.time() - t0)
    if failed:
        log.error("failed: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
