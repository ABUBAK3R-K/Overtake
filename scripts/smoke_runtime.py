"""Exercise the packaged replay and strategy workflow through its HTTP API."""

import argparse
import json
import math
from urllib.request import urlopen


def smoke(get, race: str, driver: str, lap: int) -> None:
    assert get("/api/ready")["status"] == "ready"
    library = get("/api/library")
    assert any(row["race_id"] == race for row in library), f"{race} missing from the library"

    frame = get(f"/api/replay/{race}/{lap}")
    assert frame["lap"] == lap and driver in frame["positions"], "race lap or driver missing"
    forecast = get(f"/api/lap-prediction/{race}/{driver}/{lap}")["predicted_next_lap_time"]
    assert math.isfinite(forecast) and forecast > 0, "pace checkpoint did not produce a prediction"
    call = get(f"/api/strategy/{race}/{lap}?driver={driver}&engine=search&sims=20")
    assert call["engine"] == "search" and call["target_driver"] == driver
    assert call["n_sims"] == 20 and call["candidates"], "strategy call returned no simulated plans"
    assert math.isfinite(call["expected_position"]), "strategy call returned an invalid position"
    print(f"Verified library ({len(library)} sessions), replay, pace and search for {race}/{driver}/lap {lap}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", nargs="?", default="http://127.0.0.1:8000")
    parser.add_argument("--race", default="2023_bahrain")
    parser.add_argument("--driver", default="VER")
    parser.add_argument("--lap", type=int, default=50)
    args = parser.parse_args()

    def get(path: str):
        with urlopen(args.base_url.rstrip("/") + path, timeout=120) as response:
            return json.load(response)

    smoke(get, args.race, args.driver, args.lap)
