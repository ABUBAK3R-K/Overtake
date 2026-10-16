"""configs/season_meta.json: drivers, teams, colours and car numbers per season.

2025-2026 come from OpenF1's drivers endpoint (one call per ingested session, cached by the
ingestion run). 2018-2024 come from the ingested laps tables (driver + team; no numbers, since
FastF1's tables here do not keep them) with colours from configs/team_colors.json. It also adds
the 2025/2026 teams to configs/team_colors.json (additive; FastF1 3.6+ changed its plotting
helpers, so we do not read colours from FastF1 for new seasons).

Usage: python scripts/build_season_meta.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion import openf1_client as of1  # noqa: E402
from src.ingestion.session import load_race_list  # noqa: E402
from src.ingestion.storage import connect  # noqa: E402

META = ROOT / "configs" / "season_meta.json"
COLORS = ROOT / "configs" / "team_colors.json"


def main() -> None:
    colors = json.loads(COLORS.read_text(encoding="utf-8"))
    meta: dict[str, dict] = {}

    # 2018-2024: from the ingested laps tables.
    con = connect()
    laps = con.sql(
        "select substr(race_id, 1, 4) as season, driver, team, count(distinct race_id) as races "
        "from laps group by 1, 2, 3 order by 1, 2"
    ).df()
    for season, grp in laps.groupby("season"):
        if int(season) >= 2025:
            continue
        teams: dict[str, dict] = defaultdict(lambda: {"drivers": []})
        for _, r in grp.iterrows():
            teams[r["team"]]["drivers"].append(r["driver"])
        for team, t in teams.items():
            t["color"] = colors.get(str(season), {}).get(team)
        meta[str(season)] = {
            "source": "ingested laps tables",
            "n_drivers": int(grp["driver"].nunique()), "n_teams": len(teams),
            "teams": dict(teams),
        }

    # 2025-2026: OpenF1 drivers endpoint, per ingested session.
    for season in (2025, 2026):
        drivers: dict[str, dict] = {}
        for race in (r for r in load_race_list() if r["season"] == season and r["source"] == "openf1"):
            for d in of1.get("drivers", session_key=race["openf1_session_key"]):
                code = d["name_acronym"]
                entry = drivers.setdefault(code, {
                    "number": d["driver_number"], "name": d["full_name"], "team": d["team_name"],
                    "team_color": "#" + d["team_colour"] if d.get("team_colour") else None, "races": 0,
                })
                entry["races"] += 1
                entry["team"], entry["number"] = d["team_name"], d["driver_number"]  # latest wins (mid-season moves)
                if d.get("team_colour"):
                    entry["team_color"] = "#" + d["team_colour"]
        teams = defaultdict(lambda: {"drivers": [], "color": None})
        for code, d in drivers.items():
            teams[d["team"]]["drivers"].append(code)
            teams[d["team"]]["color"] = d["team_color"]
        meta[str(season)] = {
            "source": "OpenF1 drivers endpoint",
            "n_drivers": len(drivers), "n_teams": len(teams),
            "drivers": drivers, "teams": dict(teams),
        }
        colors[str(season)] = {team: t["color"] for team, t in sorted(teams.items()) if t["color"]}

    META.write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
    COLORS.write_text(json.dumps(colors, indent=1, sort_keys=True), encoding="utf-8")
    for s, m in sorted(meta.items()):
        print(s, f"{m['n_drivers']} drivers, {m['n_teams']} teams")


if __name__ == "__main__":
    main()
