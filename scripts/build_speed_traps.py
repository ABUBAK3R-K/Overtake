"""Side table data/processed/speed_traps/<race_id>.parquet from the OpenF1 laps cache (2025+).

Columns: race_id, driver, lap_number, i1, i2, st (km/h at intermediate 1, intermediate 2 and the speed
trap). Used only by the experimental energy-proxy features (src/evaluation/era_laptime.py); the main
tables and their manifest are untouched. Resumable: needs no network once ingestion has cached the laps.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.openf1_session import OpenF1Session  # noqa: E402
from src.ingestion.session import PROCESSED_DIR, load_race_list  # noqa: E402


def main() -> None:
    out = PROCESSED_DIR / "speed_traps"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in load_race_list():
        if r["source"] != "openf1":
            continue
        laps = OpenF1Session(int(r["openf1_session_key"])).laps
        df = laps[["Driver", "LapNumber", "SpeedI1", "SpeedI2", "SpeedST"]].rename(
            columns={"Driver": "driver", "LapNumber": "lap_number", "SpeedI1": "i1", "SpeedI2": "i2", "SpeedST": "st"})
        df.insert(0, "race_id", r["race_id"])
        df["lap_number"] = df["lap_number"].astype("int64")
        df.to_parquet(out / f"{r['race_id']}.parquet", index=False)
        n += 1
    print(f"wrote {n} speed-trap tables to {out}")


if __name__ == "__main__":
    main()
