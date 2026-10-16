"""Cross-check a sample of 2026 races against TracingInsights' free 2026 repository.

Compares, per (driver, lap): lap count and lap time (and compound / position as secondary
signals). TracingInsights builds its files from FastF1 plus Jolpica lap times, so it is independent
of OpenF1 but not of the F1 timing feed: agreement says our adapter reads OpenF1 correctly, not
that the timing feed itself is right. Disagreements are findings, written to
docs/crosscheck-tracinginsights.md as they are, and never smoothed over.

Usage: python scripts/crosscheck_tracinginsights.py [race_id ...]
Responses are cached under data/cache/tracinginsights/, so a re-run makes no requests.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.session import CACHE_DIR, load_race_list  # noqa: E402
from src.ingestion.storage import connect  # noqa: E402

RAW = "https://raw.githubusercontent.com/TracingInsights/2026/main"
API = "https://api.github.com/repos/TracingInsights/2026/contents"
CACHE = CACHE_DIR / "tracinginsights"
OUT = ROOT / "docs" / "crosscheck-tracinginsights.md"
SAMPLE = ["2026_australia", "2026_china", "2026_japan", "2026_monaco", "2026_hungary", "2026_singapore"]


def fetch(url: str, key: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (key.replace("/", "__").replace(" ", "_") + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    time.sleep(0.4)  # polite: unauthenticated GitHub API/raw
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    data = r.json()
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def event_dir(event_name: str, dirs: list[str]) -> str | None:
    if event_name in dirs:
        return event_name
    low = {d.lower(): d for d in dirs}
    return low.get(event_name.lower())


def compare_race(con, race: dict, dirs: list[str]) -> dict:
    rid = race["race_id"]
    ours = con.sql(f"select driver, lap_number, lap_time, position from laps where race_id = '{rid}'").df()
    tyres = con.sql(f"select driver, lap_number, compound from tyres where race_id = '{rid}'").df()
    ours = ours.merge(tyres, on=["driver", "lap_number"], how="left")
    event = con.sql(f"select event_name from races where race_id = '{rid}'").fetchone()[0]
    d = event_dir(event, dirs)
    if d is None:
        return {"race_id": rid, "status": f"no TracingInsights folder for '{event}'"}
    drivers = fetch(f"{API}/{urllib.parse.quote(d)}/Race", f"{d}_Race_list")
    theirs = []
    for item in drivers or []:
        if item["type"] != "dir":
            continue
        lt = fetch(f"{RAW}/{urllib.parse.quote(d)}/Race/{item['name']}/laptimes.json", f"{d}_{item['name']}")
        if lt:
            theirs.append(pd.DataFrame({
                "driver": lt["drv"], "lap_number": lt["lap"], "ti_time": lt["time"],
                "ti_compound": lt["compound"], "ti_pos": lt["pos"],
            }))
    if not theirs:
        return {"race_id": rid, "status": "no laptimes.json found"}
    ti = pd.concat(theirs, ignore_index=True)
    ti["ti_time"] = pd.to_numeric(ti["ti_time"], errors="coerce")
    j = ours.merge(ti, on=["driver", "lap_number"], how="outer", indicator=True)
    both = j[j["_merge"] == "both"]
    diff = (both["lap_time"] - both["ti_time"]).abs().dropna()
    laps_ours = ours.groupby("driver").size()
    laps_ti = ti.groupby("driver").size()
    count_diff = {dr: int(laps_ours.get(dr, 0) - laps_ti.get(dr, 0)) for dr in set(laps_ours.index) | set(laps_ti.index)
                  if laps_ours.get(dr, 0) != laps_ti.get(dr, 0)}
    return {
        "race_id": rid, "status": "ok", "folder": d,
        "drivers_ours": int(ours["driver"].nunique()), "drivers_ti": int(ti["driver"].nunique()),
        "laps_ours": len(ours), "laps_ti": len(ti),
        "laps_only_ours": int((j["_merge"] == "left_only").sum()), "laps_only_ti": int((j["_merge"] == "right_only").sum()),
        "drivers_with_lap_count_diff": count_diff,
        "lap_time_exact_pct": round(float((diff < 0.0015).mean() * 100), 1) if len(diff) else None,
        "lap_time_within_0.1s_pct": round(float((diff < 0.1).mean() * 100), 1) if len(diff) else None,
        "lap_time_max_abs_diff_s": round(float(diff.max()), 3) if len(diff) else None,
        "compound_agree_pct": round(float((both["compound"].fillna("?") == both["ti_compound"].fillna("?")).mean() * 100), 1),
        "position_agree_pct": round(float((both["position"] == both["ti_pos"]).mean() * 100), 1),
    }


def main() -> None:
    wanted = sys.argv[1:] or SAMPLE
    races = {r["race_id"]: r for r in load_race_list()}
    listing = fetch(API, "root_listing")
    dirs = [x["name"] for x in listing if x["type"] == "dir"]
    con = connect()
    results = [compare_race(con, races[w], dirs) for w in wanted if w in races]
    lines = ["# Cross-check against TracingInsights (2026)", "",
             "Generated by `scripts/crosscheck_tracinginsights.py`. TracingInsights is FastF1 + Jolpica based; "
             "it is independent of OpenF1 but shares the F1 timing feed. Disagreements below are reported as found.", ""]
    for r in results:
        lines += [f"## {r['race_id']}", ""]
        if r["status"] != "ok":
            lines += [f"- {r['status']}", ""]
            continue
        for k, v in r.items():
            if k not in ("race_id", "status"):
                lines.append(f"- {k}: {v}")
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
