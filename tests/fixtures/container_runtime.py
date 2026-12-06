"""Create one synthetic race and a small pace checkpoint for Docker CI."""

from pathlib import Path

import pandas as pd

from src.ingestion.storage import connect, write_table
from src.models.lap_time import LapTimeModel, build_training_rows
from src.models.tyre import load_lap_frame


def seed_runtime(root: Path) -> None:
    processed = root / "data" / "processed"
    checkpoint = root / "data" / "models" / "lap_time"
    if any(processed.glob("*/*.parquet")) or checkpoint.exists():
        raise FileExistsError("Create the CI fixture in an empty data directory.")
    race_id = "2023_bahrain"
    races = pd.DataFrame([{
        "race_id": race_id, "circuit": "Sakhir", "season": 2023, "round": 1,
        "event_name": "Synthetic Bahrain CI fixture", "total_laps": 57, "weather_summary": "dry",
    }])
    laps = pd.DataFrame([
        {
            "race_id": race_id, "driver": driver, "lap_number": lap,
            "lap_time": 95 - 0.025 * lap + 0.08 * grid + 0.07 * (lap % 4),
            "position": grid, "gap_to_leader": (grid - 1) * (1 + 0.08 * lap),
            "pit_flag": lap == 24, "pit_out_flag": lap == 25, "track_status": "1",
            "is_accurate": True,
        }
        for lap in range(1, 58)
        for grid, driver in enumerate(("VER", "LEC"), start=1)
    ])
    tyres = laps[["race_id", "driver", "lap_number"]].assign(
        compound=["MEDIUM" if lap <= 24 else "HARD" for lap in laps["lap_number"]],
        stint=[1 if lap <= 24 else 2 for lap in laps["lap_number"]],
        tyre_age_at_lap=[lap if lap <= 24 else lap - 24 for lap in laps["lap_number"]],
    )
    empty_events = pd.DataFrame({
        "race_id": pd.Series(dtype="str"), "lap": pd.Series(dtype="int"),
    })
    for name, frame in {
        "races": races, "laps": laps, "tyres": tyres, "pit_stops": empty_events,
        "telemetry": empty_events, "race_control": empty_events, "weather": empty_events,
    }.items():
        write_table(frame, name, race_id, base_dir=processed)

    with connect(processed) as con:
        training = build_training_rows(load_lap_frame(con))
    LapTimeModel(params={"n_estimators": 8, "max_depth": 2, "n_jobs": 1, "random_state": 42}).fit(
        training
    ).save(checkpoint)


if __name__ == "__main__":
    seed_runtime(Path.cwd())
