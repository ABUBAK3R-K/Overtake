"""Stage 6: are the simulator's win and podium probabilities calibrated? Reliability diagram + Brier score per era.

For each race, at fixed fractions of the distance, the leading drivers' REAL remaining plan (the pit stops they
actually made after that lap) is simulated forward from the replay state as of that lap (as_of_lap only), giving
P(win) and P(podium) for that driver. Those are compared with what happened. A model that says 30% should be
right about 30% of the time.

Caveats, stated up front: the same car appears at several laps of one race and those outcomes are not independent,
so intervals resample RACES; the simulator's rivals use its pit heuristic, not their real plans; and "win" is rare
among drivers at the top of the order, so the podium reliability is the better-measured of the two.

Resumable: rows are appended to data/models/backtest/calibration.jsonl and finished races are skipped.

Usage: python scripts/run_calibration.py --seasons 2024 2025 2026 [--sims 200] [--workers 3]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eras import get_era  # noqa: E402
from src.evaluation.backtest import real_strategy  # noqa: E402
from src.ingestion.session import load_race_list  # noqa: E402
from src.ingestion.storage import connect  # noqa: E402
from src.models.lap_time import make_lap_time_predictor  # noqa: E402
from src.simulation.monte_carlo import run_monte_carlo  # noqa: E402
from src.simulation.replay import build_state_at_lap  # noqa: E402

OUT = ROOT / "data" / "models" / "backtest" / "calibration.jsonl"
DOC = ROOT / "docs" / "calibration.md"
FRACTIONS = (0.3, 0.6)
TOP_N = 5


def _race(race_id: str, sims: int) -> list[dict]:
    logging.disable(logging.WARNING)
    con = connect()
    rows: list[dict] = []
    final = con.sql(
        "select driver, position from laps where race_id = ? and lap_number = "
        "(select max(lap_number) from laps where race_id = ?)", params=[race_id, race_id]).df()
    finish = {}
    last = con.sql("select driver, arg_max(position, lap_number) p from laps where race_id = ? and position is not null group by 1",
                   params=[race_id]).df()
    finish = dict(zip(last["driver"], last["p"].astype(int)))
    total = int(con.sql("select total_laps from races where race_id = ?", params=[race_id]).fetchone()[0])
    for frac in FRACTIONS:
        lap = int(round(total * frac))
        state = build_state_at_lap(race_id, lap, con=con)
        if state.safety_car or state.status in ("RED_FLAG",):
            continue  # a neutralised lap is a poor moment to ask "who wins from here"
        top = [d for d, p in sorted(state.positions.items(), key=lambda kv: kv[1]) if d not in state.retired][:TOP_N]
        try:
            predictor = make_lap_time_predictor(race_id, lap)
        except Exception:
            predictor = None
        for d in top:
            if d not in finish:
                continue
            plan = real_strategy(race_id, d, lap, con)
            if "unscorable" in plan:
                continue
            res = run_monte_carlo(state, strategy=plan, target_driver=d, n_sims=sims, lap_time_predictor=predictor,
                                  seed=17 + lap)
            rows.append({"race_id": race_id, "driver": d, "lap": lap, "frac": frac, "pos_at_lap": state.positions[d],
                         "p_win": res["win_prob"], "p_podium": res["podium_prob"], "exp_pos": res["expected_position"],
                         "won": int(finish[d] == 1), "podium": int(finish[d] <= 3), "finish": finish[d]})
    rows.append({"race_id": race_id, "race_done": True})
    return rows


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability(p: np.ndarray, y: np.ndarray, bins=(0, .05, .15, .3, .5, .7, .9, 1.0001)) -> list[dict]:
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            out.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(m.sum()), "mean_predicted": round(float(p[m].mean()), 3),
                        "observed": round(float(y[m].mean()), 3)})
    return out


def boot_brier(df, col: str, ycol: str, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    races = df["race_id"].unique()
    groups = {r: g for r, g in df.groupby("race_id")}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(races, size=len(races), replace=True)
        g = np.concatenate([groups[r][col].to_numpy() for r in pick]); y = np.concatenate([groups[r][ycol].to_numpy() for r in pick])
        vals.append(brier(g, y))
    return brier(df[col].to_numpy(), df[ycol].to_numpy()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def report() -> None:
    import pandas as pd
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame([r for r in rows if "p_win" in r])
    df["era"] = df["race_id"].map(lambda r: get_era(r).id)
    lines = ["# Calibration of simulated win and podium probabilities", "",
             "Generated by `scripts/run_calibration.py`. Each row is a leading driver at ~30% or ~60% of the distance, "
             "simulated forward on their real remaining plan. Brier score: lower is better; the reference is always "
             "predicting the base rate. Intervals resample races.", ""]
    for era, g in df.groupby("era"):
        lines += [f"## {get_era(g['race_id'].iloc[0]).name}: {len(g)} driver-states in {g['race_id'].nunique()} races", ""]
        for label, col, ycol in (("Podium", "p_podium", "podium"), ("Win", "p_win", "won")):
            b, lo, hi = boot_brier(g, col, ycol)
            base = float(g[ycol].mean())
            ref = brier(np.full(len(g), base), g[ycol].to_numpy())
            lines += [f"**{label}**: Brier {b:.3f} ({lo:.3f} to {hi:.3f}); base-rate reference {ref:.3f} (base rate {base:.1%}); "
                      f"mean predicted {g[col].mean():.1%}.", "",
                      "| predicted bin | n | mean predicted | observed |", "|---|---|---|---|"]
            for r in reliability(g[col].to_numpy(), g[ycol].to_numpy()):
                lines.append(f"| {r['bin']} | {r['n']} | {r['mean_predicted']:.1%} | {r['observed']:.1%} |")
            lines.append("")
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", type=int, nargs="+", default=[2024, 2025, 2026])
    ap.add_argument("--stride", type=int, nargs="+", default=None, help="per-season stride, aligned with --seasons (default 1 each)")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        done = set()
        if OUT.exists():
            done = {json.loads(l)["race_id"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip() and '"race_done"' in l}
        strides = dict(zip(args.seasons, args.stride or [1] * len(args.seasons)))
        by_season: dict[int, list[str]] = {}
        for r in load_race_list():
            if r["format"] == "race" and not r["exclude_from_models"] and r["season"] in strides:
                by_season.setdefault(r["season"], []).append(r["race_id"])
        todo = [rid for season, ids in by_season.items() for rid in ids[:: strides[season]] if rid not in done]
        print(f"{len(done)} races done; {len(todo)} to go", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool, OUT.open("a", encoding="utf-8") as f:
            futs = {pool.submit(_race, rid, args.sims): rid for rid in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    new = fut.result()
                except Exception as exc:  # noqa: BLE001 — leave the race undone so a rerun retries it
                    print(f"[{n}/{len(todo)}] {futs[fut]} FAILED: {exc!r}", flush=True)
                    continue
                for r in new:
                    f.write(json.dumps(r, default=float) + "\n")
                f.flush()
                print(f"[{n}/{len(todo)}] {futs[fut]}: {len(new) - 1} states ({time.time() - t0:.0f}s)", flush=True)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
