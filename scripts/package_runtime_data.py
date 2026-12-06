"""Build a reproducible ZIP of the data and checkpoints used by Overtake."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
TABLES = ("races", "laps", "tyres", "weather", "race_control", "pit_stops", "telemetry")
REQUIRED_MODELS = (
    "lap_time/booster.json",
    "lap_time/meta.json",
    "tyre/routed.json",
    "tyre/agnostic/booster_all.json",
    "tyre/agnostic/meta.json",
    "tyre/known/booster_all.json",
    "tyre/known/meta.json",
)
OPTIONAL_MODELS = (
    "tyre/bayes.npz",
    "tyre/test_report.json",
    "lap_time/test_report.json",
    "lap_time_gnn/meta.json",
    "lap_time_gnn/network.pt",
    "rl/ppo_policy.zip",
    "rl/policy_meta.json",
    "backtest/dataset_report.json",
    "backtest/fair_checkpoint.jsonl",
)


def pack(output: Path) -> None:
    processed = ROOT / "data" / "processed"
    models = ROOT / "data" / "models"
    race_files = sorted((processed / "races").glob("*.parquet"))
    if not race_files:
        raise FileNotFoundError("No processed races. Ingest race data before packaging it.")

    required = [processed / table / race.name for race in race_files for table in TABLES]
    required.extend(models / name for name in REQUIRED_MODELS)
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Runtime data is incomplete: " + ", ".join(missing[:10]))

    extras = [processed / "manifest.json"]
    extras.extend((processed / "track_outline").glob("*.json"))
    extras.extend((processed / "speed_traps").glob("*.parquet"))
    extras.extend(models / name for name in OPTIONAL_MODELS)
    files = sorted(set(required).union(path for path in extras if path.is_file()))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "runtime.zip"
        with ZipFile(staged, "w") as archive:
            manifest = {}
            for path in files:
                name = path.relative_to(ROOT).as_posix()
                content = path.read_bytes()
                archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
                manifest[name] = hashlib.sha256(content).hexdigest()
            metadata = {"format": 1, "sessions": len(race_files), "sha256": manifest}
            archive.writestr(
                ZipInfo("data/runtime-manifest.json"),
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                compress_type=ZIP_DEFLATED,
            )
        staged.replace(output)
    print(f"{output} · {len(race_files)} sessions · SHA-256 {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Versioned output ZIP path")
    args = parser.parse_args()
    pack(args.output)
