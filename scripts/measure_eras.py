"""Measure each era from the ingested data (Stage 4). Nothing here is imported from articles.

Writes configs/eras/measured/<era>.yaml (merged over the hand-written profile by src/eras.py) and
docs/era-findings.md. Races only: sprints are excluded from every strategy statistic.

Methods (each is deliberately simple, so its limits can be stated):
  * Pit loss: for a stop on lap L, (t[L] - field[L]) + (t[L+1] - field[L+1]) - 2 * pace_offset, where
    field[k] is the median lap time of cars that did not pit on lap k and pace_offset is the driver's
    median gap to that field on clean green laps. Green stops need both laps green; SC/VSC stops need
    a SC/VSC on either lap; red-flag laps and values outside 5-60 s (penalties, damage) are dropped.
    It includes the fresh-tyre gain on the out-lap, which is not separable from lap times alone.
  * SC/VSC: share of races with at least one deployment (Wilson interval), deployments per race.
  * Degradation: seconds per lap of tyre age, within driver-stints (driver x stint fixed effects) on
    clean green laps, after subtracting the field median for that lap (fuel burn and track evolution
    are common to the field). One slope per (race, compound); era figures are means over races with
    bootstrap-over-races intervals.
  * Rule check: share of dry-race finishers who used two or more dry compounds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eras import ERAS_DIR, get_era, shrink  # noqa: E402
from src.ingestion import openf1_client as of1  # noqa: E402
from src.ingestion.session import load_race_list  # noqa: E402
from src.ingestion.storage import connect  # noqa: E402

DOC = ROOT / "docs" / "era-findings.md"
RNG = np.random.default_rng(20261016)
ERA_FILES = {"ground_effect": "2022_2025", "reg_2026": "2026"}
COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
MIN_STOPS_FOR_CIRCUIT = 3


def circuit_of(race_id: str) -> str:
    return race_id[5:]


def mean_ci(x: np.ndarray, boot: int = 2000) -> tuple[float, list[float]]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), [float("nan"), float("nan")]
    if len(x) == 1:
        return float(x[0]), [float(x[0]), float(x[0])]
    means = RNG.choice(x, size=(boot, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, c - h)), float(min(1, c + h))]


def load(con, races: list[dict]):
    ids = "','".join(r["race_id"] for r in races)
    laps = con.sql(f"select * from laps where race_id in ('{ids}')").df()
    tyres = con.sql(f"select race_id, driver, lap_number, stint, compound, tyre_age_at_lap from tyres where race_id in ('{ids}')").df()
    pits = con.sql(f"select race_id, driver, lap from pit_stops where race_id in ('{ids}')").df()
    rc = con.sql(f"select race_id, lap, event_type, message from race_control where race_id in ('{ids}')").df()
    info = con.sql(f"select race_id, total_laps from races where race_id in ('{ids}')").df().set_index("race_id")["total_laps"]
    return laps, tyres, pits, rc, info


# ── pit loss ─────────────────────────────────────────────────────────────────
def pit_losses(race_id: str, laps: pd.DataFrame, pits: pd.DataFrame) -> pd.DataFrame:
    laps = laps.copy()
    laps["pit_any"] = laps["pit_flag"] | laps["pit_out_flag"]
    clean = laps[~laps["pit_any"] & laps["lap_time"].notna() & (laps["lap_number"] > 1)]
    field = clean.groupby("lap_number")["lap_time"].median()
    green_clean = clean[clean["track_status"].isin(["1", "2"])]
    rel = green_clean["lap_time"] - green_clean["lap_number"].map(field)
    offset = rel.groupby(green_clean["driver"]).median()
    t = laps.set_index(["driver", "lap_number"])
    rows = []
    for _, p in pits.iterrows():
        d, L = p["driver"], int(p["lap"])
        if L <= 1 or (d, L) not in t.index or (d, L + 1) not in t.index:
            continue
        a, b = t.loc[(d, L)], t.loc[(d, L + 1)]
        if pd.isna(a["lap_time"]) or pd.isna(b["lap_time"]) or L not in field.index or (L + 1) not in field.index:
            continue
        st = f"{a['track_status']}{b['track_status']}"
        if "5" in st:
            continue
        sa, sb = set(str(a["track_status"])), set(str(b["track_status"]))
        neutral = {"4", "6", "7", "2"}  # a stop is a neutralised-race stop only if BOTH laps were fully neutralised
        if sa <= neutral and sb <= neutral and (sa & {"4", "6", "7"}) and (sb & {"4", "6", "7"}):
            kind = "vsc" if not ((sa | sb) & {"4"}) else "sc"
        elif set(st) <= {"1", "2"}:
            kind = "green"
        else:
            kind = None  # partly neutralised laps mix two regimes; left out rather than averaged in
        if kind is None:
            continue
        loss = (a["lap_time"] - field[L]) + (b["lap_time"] - field[L + 1]) - 2 * offset.get(d, 0.0)
        rows.append({"race_id": race_id, "driver": d, "lap": L, "kind": kind, "loss": float(loss)})
    return pd.DataFrame(rows)


# ── degradation ──────────────────────────────────────────────────────────────
def degradation_slopes(race_id: str, laps: pd.DataFrame, tyres: pd.DataFrame) -> list[dict]:
    df = laps.merge(tyres, on=["driver", "lap_number"], suffixes=("", "_t"))
    df = df[(df["track_status"] == "1") & ~df["pit_flag"] & ~df["pit_out_flag"] & df["lap_time"].notna()
            & (df["lap_number"] > 1) & df["is_accurate"] & df["compound"].isin(COMPOUNDS) & df["tyre_age_at_lap"].notna()]
    if df.empty:
        return []
    df["y"] = df["lap_time"] - df.groupby("lap_number")["lap_time"].transform("median")
    out = []
    for comp, g in df.groupby("compound"):
        g = g.copy()
        g["key"] = g["driver"] + "_" + g["stint"].astype(str)
        g = g[g.groupby("key")["y"].transform("size") >= 6]
        if g["key"].nunique() < 3:
            continue
        x = g["tyre_age_at_lap"].astype(float) - g.groupby("key")["tyre_age_at_lap"].transform("mean")
        y = g["y"] - g.groupby("key")["y"].transform("mean")
        slope = float((x * y).sum() / (x * x).sum())
        out.append({"race_id": race_id, "compound": comp, "slope": slope, "n_laps": len(g), "n_stints": g["key"].nunique()})
    return out


def era_of(race_id: str) -> str:
    return get_era(race_id).id


def main() -> None:
    con = connect()
    races = [r for r in load_race_list() if r["format"] == "race" and r["season"] >= 2022]
    laps, tyres, pits, rc, info = load(con, races)
    by_era: dict[str, list[str]] = {}
    for r in races:
        by_era.setdefault(era_of(r["race_id"]), []).append(r["race_id"])

    # wet races are excluded from dry-compound statistics
    wet = {rid for rid, g in tyres.groupby("race_id") if g["compound"].isin(["INTERMEDIATE", "WET"]).mean() > 0.05}

    doc = ["# Era findings", "",
           "Generated by `scripts/measure_eras.py` from the ingested tables. Sprints are excluded. "
           "Intervals are 95% bootstrap over the unit named in each section.", ""]
    measured: dict[str, dict] = {}

    for era_id, rids in by_era.items():
        name = ERA_FILES[era_id]
        era = get_era(rids[0])
        k = float(era["shrinkage_k"])
        doc += [f"## {era.name} ({len(rids)} races)", ""]
        out: dict = {}

        # (a) pit loss
        pl = pd.concat([pit_losses(r, laps[laps.race_id == r], pits[pits.race_id == r]) for r in rids], ignore_index=True)
        raw_n = len(pl)
        pl = pl[(pl["loss"] > 5) & (pl["loss"] < 60)]
        doc += [f"### Pit loss", "", f"{len(pl)} usable stops of {raw_n} (others: red flag, penalties, damage or outside 5-60 s).", "",
                "| stops | n | mean s | 95% CI |", "|---|---|---|---|"]
        out["pit_loss"] = {}
        for kind, label in (("green", "green"), (("sc", "vsc"), "safety_car")):
            sub = pl[pl["kind"].isin(kind if isinstance(kind, tuple) else (kind,))]
            if label == "safety_car":
                # Stops in one safety-car period share conditions and the loss is heavy-tailed and bimodal (cars
                # held in the pit lane, a period ending mid-lap), so the unit is the RACE: the median stop loss per
                # race, averaged over races, with the interval taken over races.
                per = sub.groupby("race_id")["loss"].agg(["median", "count"])
                per = per[per["count"] >= 2]
                units, weights = per["median"].to_numpy(), per["count"].to_numpy()
                pooled, ci = mean_ci(units)
                n_units = len(units)
                doc.append(f"| {label} (mean of per-race medians) | {len(sub)} stops in {n_units} races | {pooled:.2f} | {ci[0]:.2f} to {ci[1]:.2f} |")
                for part in ("sc", "vsc"):
                    q = sub[sub["kind"] == part]
                    pr = q.groupby("race_id")["loss"].agg(["median", "count"])
                    pr = pr[pr["count"] >= 2]
                    if len(pr):
                        m_, c_ = mean_ci(pr["median"].to_numpy())
                        doc.append(f"| &nbsp;&nbsp;of which {part} | {len(q)} stops in {len(pr)} races | {m_:.2f} | {c_[0]:.2f} to {c_[1]:.2f} |")
                doc.append(f"| &nbsp;&nbsp;stop-level spread | 10th / 50th / 90th pct | {sub['loss'].quantile(.1):.1f} / {sub['loss'].median():.1f} / {sub['loss'].quantile(.9):.1f} | |")
                by_circ = {c: g for c, g in per.join(sub.groupby("race_id")["loss"].size().rename("n_stops")).groupby(per.index.map(circuit_of))}
                circuits = {}
                for c, g in by_circ.items():
                    if len(g) < 2:
                        continue
                    m, cci = mean_ci(g["median"].to_numpy(), boot=1000)
                    circuits[c] = {"value": round(shrink(m, len(g), pooled, k), 2), "raw": round(m, 2),
                                   "provenance": {"kind": "measured", "n": int(len(g)), "ci95": [round(cci[0], 2), round(cci[1], 2)],
                                                  "note": f"n = races; mean of per-race median SC/VSC stop loss, shrunk k={k:g}; weakly identified"}}
                # Not adopted: heavy-tailed and weakly identified (stop-level 10th-90th percentile spans ~10-45 s), so the
                # simulator keeps its flagged prior for safety-car stops. Kept here so the number is visible, with its n and CI.
                out["pit_loss"][label] = {
                    "measured_unadopted": {"value": round(pooled, 2),
                                           "provenance": {"kind": "measured", "n": int(n_units), "ci95": [round(ci[0], 2), round(ci[1], 2)],
                                                          "note": "n = races; mean of per-race median SC/VSC stop loss; NOT used by the simulator (weakly identified)"}}}
                continue
            pooled, ci = mean_ci(sub["loss"].to_numpy())
            doc.append(f"| {label} (pooled) | {len(sub)} | {pooled:.2f} | {ci[0]:.2f} to {ci[1]:.2f} |")
            circuits = {}
            for c, g in sub.groupby(sub["race_id"].map(circuit_of)):
                if len(g) < MIN_STOPS_FOR_CIRCUIT:
                    continue
                m, cci = mean_ci(g["loss"].to_numpy(), boot=1000)
                circuits[c] = {
                    "value": round(shrink(m, len(g), pooled, k), 2), "raw": round(m, 2),
                    "provenance": {"kind": "measured", "n": int(len(g)), "ci95": [round(cci[0], 2), round(cci[1], 2)],
                                   "note": f"shrunk toward the era pooled mean with k={k:g}"},
                }
            out["pit_loss"][label] = {
                "pooled": {"value": round(pooled, 2),
                           "provenance": {"kind": "measured", "n": int(len(sub)), "ci95": [round(ci[0], 2), round(ci[1], 2)]}},
                "circuits": circuits,
            }
        doc.append("")

        # (b) safety car / VSC rates
        sc_rows = []
        for r in rids:
            ev = rc[(rc.race_id == r)]
            msg = ev["message"].fillna("").str.upper()
            vsc_n = int(msg.str.contains(r"(?:VIRTUAL SAFETY CAR|VSC) DEPLOYED").sum())  # 2026 wording: "VSC DEPLOYED"
            sc_rows.append({"race_id": r,
                            "sc": int(msg.str.contains("SAFETY CAR DEPLOYED").sum()) - int(msg.str.contains("VIRTUAL SAFETY CAR DEPLOYED").sum()),
                            "vsc": vsc_n})
        sc = pd.DataFrame(sc_rows)
        n_races = len(sc)
        p_sc, p_vsc = float((sc["sc"] > 0).mean()), float((sc["vsc"] > 0).mean())
        ci_sc, ci_vsc = wilson(int((sc["sc"] > 0).sum()), n_races), wilson(int((sc["vsc"] > 0).sum()), n_races)
        doc += ["### Safety car and VSC", "",
                f"- Races with at least one safety car: {p_sc:.0%} ({ci_sc[0]:.0%} to {ci_sc[1]:.0%}), "
                f"{sc['sc'].mean():.2f} deployments per race.",
                f"- Races with at least one VSC: {p_vsc:.0%} ({ci_vsc[0]:.0%} to {ci_vsc[1]:.0%}), "
                f"{sc['vsc'].mean():.2f} deployments per race.", ""]
        circ = {}
        for c, g in sc.groupby(sc["race_id"].map(circuit_of)):
            n = len(g)
            circ[c] = {"value": round(shrink(float((g["sc"] > 0).mean()), n, p_sc, k), 3), "raw": round(float((g["sc"] > 0).mean()), 3),
                       "provenance": {"kind": "measured", "n": int(n), "ci95": [round(x, 3) for x in wilson(int((g["sc"] > 0).sum()), n)],
                                      "note": f"P(at least one SC) per race, shrunk with k={k:g}"}}
        out["safety_car_rates"] = {
            "pooled_sc": {"value": round(p_sc, 3), "provenance": {"kind": "measured", "n": n_races, "ci95": [round(x, 3) for x in ci_sc]}},
            "pooled_vsc": {"value": round(p_vsc, 3), "provenance": {"kind": "measured", "n": n_races, "ci95": [round(x, 3) for x in ci_vsc]}},
            "circuits": circ,
        }

        # (c) degradation per compound
        sl = pd.DataFrame([s for r in rids if r not in wet for s in degradation_slopes(r, laps[laps.race_id == r], tyres[tyres.race_id == r])])
        doc += ["### Degradation (seconds per lap of tyre age, dry races, clean green laps)", "",
                f"{sl['race_id'].nunique() if len(sl) else 0} dry races; intervals bootstrap over races.", "",
                "| compound | races | mean s/lap | 95% CI |", "|---|---|---|---|"]
        era_slope = {}
        for comp in COMPOUNDS:
            x = sl[sl.compound == comp]["slope"].to_numpy() if len(sl) else np.array([])
            m, ci = mean_ci(x)
            era_slope[comp] = (m, ci, len(x))
            doc.append(f"| {comp.title()} | {len(x)} | {m:.4f} | {ci[0]:.4f} to {ci[1]:.4f} |")
        doc.append("")

        if len(sl):
            wide = sl.pivot(index="race_id", columns="compound", values="slope").dropna()
            rng = (wide.max(axis=1) - wide.min(axis=1)).to_numpy()
            rmean, rci = mean_ci(rng)
            hard_best = float(((wide["HARD"] < wide["MEDIUM"]) & (wide["HARD"] < wide["SOFT"])).mean()) if len(wide) else float("nan")
            # circuit vs compound: share of variance in per-(race, compound) slopes explained by each
            sl["circuit"] = sl["race_id"].map(circuit_of)
            def eps2(col: str) -> float:
                """Bias-adjusted share of variance explained by a grouping (epsilon-squared). Raw eta-squared is
                inflated when groups are many and small (most circuits appear in 1-3 races here)."""
                y = sl["slope"].to_numpy()
                g = sl.groupby(col)["slope"]
                k_, n_ = g.ngroups, len(y)
                sst = ((y - y.mean()) ** 2).sum()
                ssb = (g.transform("mean").to_numpy() - y.mean()) ** 2
                ssb = ssb.sum()
                msw = (sst - ssb) / max(n_ - k_, 1)
                return float(max((ssb - (k_ - 1) * msw) / sst, 0.0)) if sst > 0 else float("nan")
            eta_c, eta_k = eps2("circuit"), eps2("compound")
            doc += [f"- Spread between the best and worst compound within a race: mean {rmean:.4f} s/lap per lap of age "
                    f"({rci[0]:.4f} to {rci[1]:.4f}) over {len(wide)} races.",
                    f"- Races where the hard degrades least of the three: {hard_best:.0%} of {len(wide)}.",
                    f"- Share of variance in per-(race, compound) slopes explained (bias-adjusted epsilon-squared): circuit {eta_c:.0%}, compound {eta_k:.0%}.", ""]
            out["_degradation"] = {"slope_by_compound": {c: {"mean": era_slope[c][0], "ci95": era_slope[c][1], "n_races": era_slope[c][2]} for c in COMPOUNDS},
                                   "within_race_spread": {"mean": rmean, "ci95": rci, "n_races": int(len(wide))},
                                   "hard_least_degrading_share": hard_best, "eta_circuit": eta_c, "eta_compound": eta_k}

        # (d) strategy mix
        finals = laps.groupby(["race_id", "driver"])["lap_number"].max().reset_index()
        stops = pits.groupby(["race_id", "driver"]).size().rename("stops").reset_index()
        fin = finals.merge(stops, how="left", on=["race_id", "driver"]).fillna({"stops": 0})
        fin = fin[fin["race_id"].isin(rids)]
        fin = fin[fin["lap_number"] >= fin["race_id"].map(info) * 0.9]
        dist = fin["stops"].value_counts(normalize=True).sort_index()
        winners = laps[(laps.race_id.isin(rids))].sort_values(["race_id", "lap_number", "position"]).groupby("race_id").tail(0)
        last = laps[laps.race_id.isin(rids)].merge(info.rename("tl"), left_on="race_id", right_index=True)
        last = last[last["lap_number"] == last["tl"]]
        win = last[last["position"] == 1][["race_id", "driver"]].merge(stops, how="left", on=["race_id", "driver"]).fillna({"stops": 0})
        one_stop_wins = float((win["stops"] == 1).mean()) if len(win) else float("nan")
        doc += ["### Strategy mix", "",
                "| stops (classified finishers) | share |", "|---|---|"] + [f"| {int(s)} | {v:.0%} |" for s, v in dist.items()] + [
                "", f"- Mean stops per classified finisher: {fin['stops'].mean():.2f}.",
                f"- Races won by a one-stopper: {one_stop_wins:.0%} of {len(win)} races.", ""]
        out["_strategy_mix"] = {"stops_share": {int(s): float(v) for s, v in dist.items()},
                                "mean_stops": float(fin["stops"].mean()), "one_stop_win_share": one_stop_wins, "n_races": int(len(win))}

        # rule check: >= 2 distinct dry compounds among classified finishers of dry races. A finisher with laps of
        # unknown compound (a tyre change missing from the source) cannot be checked, so it is counted separately
        # instead of as a violation.
        dry = [r for r in rids if r not in wet]
        t = tyres[tyres.race_id.isin(dry)]
        known = t[t.compound.isin(COMPOUNDS)].groupby(["race_id", "driver"])["compound"].nunique().rename("n_known")
        unk = t[t.compound.isna()].groupby(["race_id", "driver"]).size().rename("n_unknown")
        fin2 = fin[fin.race_id.isin(dry)].merge(known.reset_index(), how="left", on=["race_id", "driver"]).merge(
            unk.reset_index(), how="left", on=["race_id", "driver"]).fillna({"n_known": 0, "n_unknown": 0})
        ok = int((fin2["n_known"] >= 2).sum())
        unverifiable = int(((fin2["n_known"] < 2) & (fin2["n_unknown"] > 0)).sum())
        violating = int(((fin2["n_known"] < 2) & (fin2["n_unknown"] == 0)).sum())
        checked = ok + violating
        comply = ok / checked if checked else float("nan")
        ci_rule = wilson(ok, checked)
        doc += ["### Mandatory-compound rule (measured)", "",
                f"Of {len(fin2)} classified finishers in {len(dry)} dry races: {ok} used two or more dry compounds, "
                f"{violating} used only one, and {unverifiable} cannot be checked (laps of unknown compound in the source). "
                f"Compliance among the {checked} checkable finishers: {comply:.1%} ({ci_rule[0]:.1%} to {ci_rule[1]:.1%}).", ""]
        out["mandatory_compound_rule"] = {
            "min_distinct_dry_compounds": 2,
            "status": "verified_from_data" if ci_rule[1] >= 0.98 and comply >= 0.98 else "NOT_confirmed_by_data",
            "provenance": {"kind": "measured", "n": int(checked), "ci95": [round(x, 4) for x in ci_rule],
                           "note": f"{ok} of {checked} checkable classified dry-race finishers used >= 2 dry compounds; {unverifiable} unverifiable"},
        }
        measured[name] = out

    # points check from OpenF1 session_result (cached by ingestion; no new requests for these)
    doc += ["## Points check (OpenF1 session_result)", ""]
    for era_id, rids in by_era.items():
        if era_id != "reg_2026" and not any(r.startswith("2025") for r in rids):
            continue
        table = list(get_era(rids[0])["points"]["race"]["value"])
        n = hits = 0
        for r in (x for x in load_race_list() if x["race_id"] in rids and x["source"] == "openf1" and x["format"] == "race"):
            for row in of1.get("session_result", session_key=r["openf1_session_key"]):
                if not row.get("position") or row.get("dnf") or row.get("dsq") or row.get("dns") or row.get("points") is None:
                    continue
                pos = int(row["position"])
                expected = table[pos - 1] if pos <= len(table) else 0.0
                n += 1
                hits += float(row["points"]) == expected  # fastest-lap point and penalties can differ
        if n:
            ci = wilson(hits, n)
            doc.append(f"- {get_era(rids[0]).name}: {hits}/{n} classified results ({hits / n:.1%}; {ci[0]:.1%} to {ci[1]:.1%}) scored exactly "
                       f"the table {[int(x) for x in table]} (OpenF1 session_result, 2025+ only here).")
            measured[ERA_FILES[era_id]]["points"] = {"race": {"value": table, "provenance": {
                "kind": "measured", "n": int(n), "ci95": [round(ci[0], 4), round(ci[1], 4)],
                "note": "share of classified OpenF1 results (2025+) whose points equal this table"}}}
    doc.append("")

    for name, out in measured.items():
        extras = {k: out.pop(k) for k in [k for k in out if k.startswith("_")]}
        target = ERAS_DIR / "measured"
        target.mkdir(exist_ok=True)
        (target / f"{name}.yaml").write_text(
            "# Generated by scripts/measure_eras.py; merged over ../" + name + ".yaml by src/eras.py. Do not edit.\n"
            + yaml.safe_dump(out, sort_keys=True, default_flow_style=False), encoding="utf-8")
        (target / f"{name}.stats.json").write_text(json.dumps(extras, indent=1, default=float), encoding="utf-8")
    DOC.write_text("\n".join(doc) + "\n", encoding="utf-8")
    print("\n".join(doc))


if __name__ == "__main__":
    main()
