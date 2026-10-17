"""Stage 5.3: does the era-aware GNN beat the baseline lap-time model, in BOTH eras?

Protocol (a GNN is far too slow to retrain for every walk-forward block, so one time-ordered cut per era):
  * 2025 cut:  test = the last 12 non-cold 2025 Grand Prix; train = every race run before the first of them.
  * 2026 cut:  test = the last 6 non-cold 2026 Grand Prix; train = every race run before the first of them
               (all of 2025 and the early 2026 races, so the 2026 edge channel is actually learned).
  * Cold start: Sepang and Madrid, scored by the 2026-cut models; their circuits are in no training set.
The GNN, the XGBoost lap-time model (same training races) and persistence (reference pace) are scored on exactly
the same held-out laps: next-lap targets (horizon 1) that exist for all three. Intervals resample races.

The UI toggle stays disabled (no checkpoint is saved) unless the GNN beats the baseline in both eras.
Results are cached per cut under data/cache/era_gnn/.

Usage: python scripts/run_era_gnn.py [--epochs 8] [--fresh]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import era_eval as E  # noqa: E402
from src.evaluation import era_laptime as L  # noqa: E402
from src.ingestion.session import load_race_list  # noqa: E402
from src.models.lap_time import safety_car_ratio  # noqa: E402
from src.models.lap_time_era import EraLapTimeModel  # noqa: E402
from src.models.lap_time_gnn import LapTimeGNNModel  # noqa: E402
from src.models.tyre import load_lap_frame  # noqa: E402
from src.preprocessing.graph import build_race_graph  # noqa: E402

CACHE = ROOT / "data" / "cache" / "era_gnn"
DOC = ROOT / "docs" / "era-gnn-results.md"
log = logging.getLogger("era_gnn")


def gnn_predictions(model: LapTimeGNNModel, laps: pd.DataFrame, race_ids: list[str]) -> pd.DataFrame:
    """Next-lap prediction for every driver at every lap of the given races, from the graph as of that lap."""
    parts = []
    for rid in race_ids:
        r_df = laps[laps["race_id"] == rid]
        if r_df.empty:
            continue
        actual = r_df.set_index(["driver", "lap_number"])["lap_time"]
        for lap in range(2, int(r_df["lap_number"].max())):
            graph = build_race_graph(r_df, current_lap=lap)
            if graph.n_nodes < 2:
                continue
            for d, pred in model.predict_graph(graph).items():
                key = (d, lap + 1)
                if key in actual.index and pd.notna(actual[key]):
                    parts.append((rid, d, lap + 1, float(pred), float(actual[key])))
    return pd.DataFrame(parts, columns=["race_id", "driver", "lap_number", "gnn", "lap_time_gnn"])


def run_cut(name: str, laps, rows, train_ids: list[str], test_ids: list[str], epochs: int, fresh: bool) -> pd.DataFrame:
    path = CACHE / f"{name}.parquet"
    if path.exists() and not fresh:
        print(f"{name}: cached", flush=True)
        return pd.read_parquet(path)
    t0 = time.time()
    train_laps = laps[laps["race_id"].isin(train_ids)]
    gnn = LapTimeGNNModel(hidden_dim=48, edge_dim=24, num_layers=2, sc_ratio=safety_car_ratio(train_laps))
    gnn.fit(train_laps, epochs=epochs, verbose=True)
    print(f"{name}: GNN trained on {len(train_ids)} races in {time.time() - t0:.0f}s", flush=True)
    g = gnn_predictions(gnn, laps, test_ids)

    train_rows = rows[rows["race_id"].isin(train_ids)]
    xgb = EraLapTimeModel(["era_code"] if rows.loc[rows.race_id.isin(train_ids), "era_code"].nunique() > 1 else None).fit(train_rows)
    h1 = rows[rows["race_id"].isin(test_ids) & (rows["horizon"] == 1)].copy()
    h1["xgb"] = xgb.predict_rows(h1)
    h1["persistence"] = h1["ref_pace"]
    both = g.merge(h1[["race_id", "driver", "lap_number", "xgb", "persistence", "lap_time", "circuit", "compound"]],
                   on=["race_id", "driver", "lap_number"], how="inner")
    both["cut"] = name
    both.to_parquet(path, index=False)
    print(f"{name}: {len(both)} identical held-out laps in {len(test_ids)} races ({time.time() - t0:.0f}s)", flush=True)
    return both


def score(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    out = {}
    races = df["race_id"].unique()
    by_race = {r: g for r, g in df.groupby("race_id")}
    for m in ("persistence", "xgb", "gnn"):
        err = (df[m] - df["lap_time"]).abs()
        point = {"mae": float(err.mean()), "rmse": float(np.sqrt(((df[m] - df["lap_time"]) ** 2).mean()))}
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(races, size=len(races), replace=True)
            e = np.concatenate([(by_race[r][m] - by_race[r]["lap_time"]).abs().to_numpy() for r in pick])
            boots.append(e.mean())
        out[m] = {**point, "mae_ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))}
    # paired: GNN minus XGBoost per race, so the comparison is on the same races
    diffs = []
    for r in races:
        g = by_race[r]
        diffs.append(((g["gnn"] - g["lap_time"]).abs() - (g["xgb"] - g["lap_time"]).abs()).mean())
    diffs = np.array(diffs)
    boots = [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(n_boot)]
    out["gnn_minus_xgb"] = {"mean": float(diffs.mean()), "ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
                            "races_gnn_better": int((diffs < 0).sum()), "races": int(len(diffs))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    CACHE.mkdir(parents=True, exist_ok=True)

    meta = {r["race_id"]: r for r in load_race_list()}
    order = E.race_order()
    laps = load_lap_frame()
    laps = laps[laps["race_id"].isin(meta) & ~laps["race_id"].map(lambda r: bool(meta[r].get("exclude_from_models")))]
    rows = L.laptime_rows()
    cold_circ = set(laps.loc[laps["race_id"].isin(E.COLD_RACES), "circuit"])
    usable = sorted([r for r in laps["race_id"].unique() if r in order], key=order.get)
    circuit = laps.drop_duplicates("race_id").set_index("race_id")["circuit"]
    train_pool = [r for r in usable if circuit[r] not in cold_circ]
    gps = lambda season: [r for r in train_pool if meta[r]["season"] == season and meta[r]["format"] == "race"]  # noqa: E731

    cuts = {}
    t25, t26 = gps(2025)[-12:], gps(2026)[-6:]
    cuts["2025"] = ([r for r in train_pool if order[r] < order[t25[0]]], t25)
    cuts["2026"] = ([r for r in train_pool if order[r] < order[t26[0]]], t26)
    # The 2026-cut model also scores the cold-start races: one training serves both (their circuits are in no training set).
    cold_ids = [r for r in E.COLD_RACES if r in order]
    cuts["2026"] = (cuts["2026"][0], cuts["2026"][1] + cold_ids)
    results = {}
    for name, (train_ids, test_ids) in cuts.items():
        results[name] = run_cut(name, laps, rows, train_ids, test_ids, args.epochs, args.fresh)
    both26 = results["2026"]
    results["cold"] = both26[both26["race_id"].isin(cold_ids)]
    results["2026"] = both26[~both26["race_id"].isin(cold_ids)]

    lines = ["# Era-aware GNN versus the baseline lap-time model", "",
             "Generated by `scripts/run_era_gnn.py`. One time-ordered cut per era (a GNN cannot be retrained for every "
             "walk-forward block): the GNN, the XGBoost baseline and persistence are scored on exactly the same held-out "
             "next-lap targets. Seconds; intervals resample races. The GNN uses the era profile's overtaking-aid edge "
             "feature (`aid_range` plus `era_channel`). The UI toggle stays disabled unless the GNN beats the baseline in "
             "both eras.", ""]
    verdict = {}
    for name, label in (("2025", "2025 (ground-effect era)"), ("2026", "2026 regulations"), ("cold", "Cold starts: Sepang and Madrid")):
        df = results[name]
        if df.empty:
            continue
        s = score(df, n_boot=500)
        verdict[name] = s["gnn_minus_xgb"]
        races = ", ".join(sorted(df["race_id"].unique()))
        lines += [f"## {label}", "", f"{len(df)} laps in {df['race_id'].nunique()} races ({races}).", "",
                  "| model | MAE (95% CI) | RMSE |", "|---|---|---|"]
        for m in ("persistence", "xgb", "gnn"):
            lo, hi = s[m]["mae_ci"]
            lines.append(f"| {m} | {s[m]['mae']:.3f} ({lo:.3f}-{hi:.3f}) | {s[m]['rmse']:.3f} |")
        d = s["gnn_minus_xgb"]
        lines += ["", f"GNN minus XGBoost, paired by race: {d['mean']:+.3f} s MAE (95% CI {d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}); "
                      f"the GNN is better in {d['races_gnn_better']} of {d['races']} races.", ""]
    beats = all(v["ci"][1] < 0 for k, v in verdict.items() if k in ("2025", "2026"))
    lines += ["## Verdict", "",
              ("The GNN beats the baseline in both eras: the toggle may be enabled after training a served checkpoint."
               if beats else
               "The GNN does NOT beat the baseline in both eras (paired interval below zero required in each). "
               "The toggle stays disabled and no checkpoint is saved."), ""]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
