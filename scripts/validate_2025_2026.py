"""Validate the OpenF1-ingested races and write docs/data-quality-2025-2026.md (one row per race).

Checks per race (Stage 3 of the era upgrade):
  * drivers vs the era's grid size, laps per race, laps per driver
  * telemetry: pending (not requested yet) vs missing (requested, empty)
  * tyre data: compound constant within a stint; stint lengths add up to each driver's laps
  * pit stops: every stop lines up with a stint change; stint changes without a stop
  * lap times plausible (not faster than the best lap in the race, not absurdly slow)
  * nothing dated after the chequered flag: laps, pit stops, weather and race-control laps
    are all <= the race distance
  * the adapter's own corrections (OpenF1Session.corrections), rebuilt from the on-disk HTTP cache

Usage: python scripts/validate_2025_2026.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eras import get_era  # noqa: E402
from src.ingestion.openf1_session import OpenF1Session  # noqa: E402
from src.ingestion.run_ingestion import MANIFEST  # noqa: E402
from src.ingestion.session import load_race_list  # noqa: E402
from src.ingestion.storage import connect  # noqa: E402

OUT = ROOT / "docs" / "data-quality-2025-2026.md"


def check_race(con, race: dict, manifest: dict) -> dict:
    rid = race["race_id"]
    q = lambda t: con.sql(f"select * from {t} where race_id = '{rid}'").df()  # noqa: E731
    laps, tyres, pits, wx, rc, info = q("laps"), q("tyres"), q("pit_stops"), q("weather"), q("race_control"), q("races")
    tel = con.sql(f"select count(*) from telemetry where race_id = '{rid}'").fetchone()[0]
    total = int(info["total_laps"].iloc[0])
    expected_cars = get_era(rid).grid_size
    n_drivers = laps["driver"].nunique()
    issues: list[str] = []

    if n_drivers != expected_cars:
        issues.append(f"{n_drivers} drivers (grid is {expected_cars})")

    # compound constant within a stint
    stint = tyres.dropna(subset=["stint"]).groupby(["driver", "stint"])["compound"].nunique(dropna=True)
    mixed = int((stint > 1).sum())
    if mixed:
        issues.append(f"{mixed} stints change compound")
    no_tyre = int(tyres["compound"].isna().sum())
    no_stint = int(tyres["stint"].isna().sum())

    # stint lengths sum to each driver's laps (and to the race distance for cars on the lead lap)
    per_driver = laps.groupby("driver")["lap_number"].agg(["count", "max"])
    stint_laps = tyres.dropna(subset=["stint"]).groupby("driver").size()
    mismatch = [d for d in per_driver.index if stint_laps.get(d, 0) != per_driver.loc[d, "count"]]
    if mismatch:
        issues.append(f"stint laps != lap rows for {len(mismatch)} drivers ({', '.join(mismatch[:4])}{'...' if len(mismatch) > 4 else ''})")
    finishers = per_driver[per_driver["max"] >= total]
    short = [d for d in finishers.index if finishers.loc[d, "count"] != total]
    if short:
        issues.append(f"{len(short)} finishers have a lap count != {total}")

    # pit laps vs tyre changes
    t = tyres.dropna(subset=["stint"]).set_index(["driver", "lap_number"])["stint"]
    matched = 0
    for _, p in pits.iterrows():
        a, b = t.get((p["driver"], p["lap"])), t.get((p["driver"], p["lap"] + 1))
        if a is not None and b is not None and b != a:
            matched += 1
        elif b is None:
            matched += 1  # stop on the final lap / retirement: nothing to compare
    unmatched = len(pits) - matched
    changes = tyres.dropna(subset=["stint"]).sort_values(["driver", "lap_number"]).copy()
    changes["prev"] = changes.groupby("driver")["stint"].shift()
    changes = changes[(changes["prev"].notna()) & (changes["prev"] != changes["stint"])]
    pit_set = {(r["driver"], int(r["lap"])) for _, r in pits.iterrows()}
    stint_without_stop = sum(1 for _, r in changes.iterrows()
                             if (r["driver"], int(r["lap_number"]) - 1) not in pit_set)
    if unmatched:
        issues.append(f"{unmatched} pit stops without a stint change")
    if stint_without_stop:
        issues.append(f"{stint_without_stop} stint changes without a pit stop")

    # lap-time plausibility (green laps only, so safety-car laps are not "slow")
    lt = laps["lap_time"].dropna()
    best = lt.min() if len(lt) else float("nan")
    too_fast = int((lt < 0.97 * best).sum())  # cannot happen: it is the best by construction (guard for 0)
    green = laps[(laps["track_status"] == "1") & laps["lap_time"].notna()]
    med = green["lap_time"].median() if len(green) else float("nan")
    slow = int((green["lap_time"] > 1.5 * med).sum()) if len(green) else 0
    no_time = int(laps["lap_time"].isna().sum())
    if best < 40 or lt.max() > 600:
        issues.append(f"lap time range {best:.1f}-{lt.max():.1f}s is implausible")

    # nothing after the flag
    future = {
        "laps": int((laps["lap_number"] > total).sum()), "pit_stops": int((pits["lap"] > total).sum()),
        "weather": int((wx["lap"] > total).sum()), "race_control": int((rc["lap"] > total).sum()),
    }
    if any(future.values()):
        issues.append("rows past the race distance: " + ", ".join(f"{k}={v}" for k, v in future.items() if v))

    entry = manifest.get(rid, {})
    if tel:
        tel_state = f"{tel} rows"
    elif entry.get("telemetry_pending"):
        tel_state = "pending"
    else:
        tel_state = "missing"

    session = OpenF1Session(int(race["openf1_session_key"]))  # rebuilt from the on-disk cache, no network
    return {
        "race_id": rid, "format": race["format"], "laps": len(laps), "drivers": n_drivers, "race_laps": total,
        "telemetry": tel_state,
        "tyre_issues": f"mixed-compound stints {mixed}; laps without compound {no_tyre}; without stint {no_stint}",
        "lap_times": f"no time {no_time}; >1.5x green median {slow}",
        "pit": f"{len(pits)} stops; {unmatched} unmatched; {stint_without_stop} stint changes w/o stop",
        "corrections": "; ".join(f"{k}={v}" for k, v in session.corrections.items() if v) or "none",
        "issues": "; ".join(issues) or "none",
        "_bad": bool(issues),
    }


def main() -> None:
    con = connect()
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    races = [r for r in load_race_list() if r["source"] == "openf1"]
    rows, missing = [], []
    for race in races:
        if manifest.get(race["race_id"], {}).get("status") != "ok":
            missing.append(race["race_id"])
            continue
        rows.append(check_race(con, race, manifest))
    df = pd.DataFrame(rows)
    flagged = int(df["_bad"].sum()) if len(df) else 0
    lines = [
        "# Data quality: 2025 and 2026 (OpenF1)", "",
        f"Generated by `scripts/validate_2025_2026.py`. {len(df)} sessions checked "
        f"({int((df['format'] == 'race').sum())} races, {int((df['format'] == 'sprint').sum())} sprints); "
        f"{flagged} with at least one issue. Not ingested: {missing or 'none'}.", "",
        "Telemetry `pending` means the slow car_data download has not been requested yet, not that it is absent.", "",
        "| race | fmt | laps | drivers | race laps | telemetry | tyres | lap times | pit stops | auto-corrections | issues |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['race_id']} | {r['format']} | {r['laps']} | {r['drivers']} | {r['race_laps']} | {r['telemetry']} | "
                     f"{r['tyre_issues']} | {r['lap_times']} | {r['pit']} | {r['corrections']} | {r['issues']} |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(df)} checked, {flagged} flagged, {len(missing)} not ingested")


if __name__ == "__main__":
    main()
