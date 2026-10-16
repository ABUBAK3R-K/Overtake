"""Re-derive race_control.event_type from the stored message/category/flag columns.

The classifier used to label every "CHEQUERED FLAG" message RED_FLAG. The stored columns are
enough to recompute the label, so this fixes the existing tables in place without re-ingesting
(re-ingesting 112 FastF1 races needs the live-timing archive, which now answers 401).
Idempotent. Prints how many labels changed per season.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.race_control import _classify_event_type  # noqa: E402
from src.ingestion.session import PROCESSED_DIR  # noqa: E402


def main() -> None:
    changed: Counter = Counter()
    for path in sorted((PROCESSED_DIR / "race_control").glob("*.parquet")):
        df = pd.read_parquet(path)
        if df.empty:
            continue
        new = [_classify_event_type(m, c, f) for m, c, f in zip(df["message"], df["category"], df["flag"])]
        diff = int((df["event_type"] != pd.Series(new, index=df.index)).sum())
        if diff:
            df["event_type"] = new
            df.to_parquet(path, index=False)
            changed[path.stem[:4]] += diff
    print("relabelled:", dict(sorted(changed.items())) or "nothing")


if __name__ == "__main__":
    main()
