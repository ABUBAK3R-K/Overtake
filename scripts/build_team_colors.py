"""Write configs/team_colors.json: season -> team name (as in the laps table) -> hex.

Colours come from FastF1's own per-season constants (the "official" colour),
matched to the team names the ingested laps carry. The dashboard uses them as
the selected driver's accent; contrast adjustments happen in the frontend.

  python scripts/build_team_colors.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import fastf1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.storage import connect  # noqa: E402

OUT = ROOT / "configs" / "team_colors.json"


def main() -> int:
    constants = json.loads((Path(fastf1.__file__).parent / "plotting" / "constants.json").read_text())
    rows = connect().sql(
        "SELECT DISTINCT CAST(substr(race_id, 1, 4) AS INT) AS season, team FROM laps WHERE team IS NOT NULL ORDER BY 1, 2"
    ).fetchall()

    out: dict[str, dict[str, str]] = {}
    missing = []
    for season, team in rows:
        teams = constants[str(season)]["teams"]
        name = team.lower()
        match = next((k for k, v in teams.items() if v["short_name"].lower() == name), None)
        if match is None:  # longest key contained in the name, e.g. "red bull" in "red bull racing"
            hits = sorted((k for k in teams if k in name), key=len, reverse=True)
            match = hits[0] if hits else None
        if match is None:
            missing.append(f"{season} {team}")
            continue
        out.setdefault(str(season), {})[team] = teams[match]["colors"]["official"]

    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {sum(len(v) for v in out.values())} team-seasons")
    if missing:
        print("no colour for:", ", ".join(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
