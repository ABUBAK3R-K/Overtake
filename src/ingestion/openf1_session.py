"""An OpenF1-backed stand-in for a loaded FastF1 race session.

FastF1 can no longer download new sessions (F1's live-timing archive answers 401), so 2025 and
2026 come from OpenF1. This module builds an object with the attributes the existing table
builders read (``laps``, ``weather_data``, ``race_control_messages``, ``event``, ``total_laps``,
``t0_date``, ``car_data``) in FastF1's column names and units, so every builder, the schema
and the leakage guard stay exactly as they are.

Times: ``t0_date`` is the session's scheduled start (naive UTC). ``LapStartTime``/``Time``/
``PitInTime``/``PitOutTime`` and weather ``Time`` are timedeltas since ``t0_date``;
race-control ``Time`` is an absolute naive-UTC timestamp, as in FastF1.

What is derived rather than given (each is checked against FastF1-ingested 2024 races in
``scripts/check_openf1_fidelity.py``):
* ``Position``: last position event at or before the lap's end.
* ``TrackStatus``: FastF1-style codes ("1" green, "2" yellow, "4" SC, "5" red, "6" VSC) built
  from race-control messages over the lap's time window.
* ``TyreLife``/``FreshTyre``: from the stints endpoint (age at stint start + laps run).
* ``IsAccurate``: a lap time exists, it is not lap 1 or an in/out lap, and the track was green.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from src.ingestion import openf1_client as of1

log = logging.getLogger("overtake.ingestion.openf1_session")

# OpenF1 location -> the name FastF1 used for the same circuit, so a track is one circuit across all seasons
# (the circuit-aware models key on this name). Checked for every ingested slug; only Miami differed.
CIRCUIT_ALIASES = {"Miami Gardens": "Miami"}

UNKNOWN_COMPOUNDS = {"UNKNOWN", "TEST_UNKNOWN", "", "NONE", None}


def _ts(series: pd.Series) -> pd.Series:
    """ISO strings (UTC offset) -> naive UTC timestamps."""
    return pd.to_datetime(series, utc=True, format="ISO8601").dt.tz_localize(None)


def _td(seconds: pd.Series | None) -> pd.Series:
    return pd.to_timedelta(seconds, unit="s")


class OpenF1Session:
    """Duck-typed FastF1 session for one race or sprint."""

    def __init__(self, session_key: int, load_telemetry: bool = False):
        info = of1.get("sessions", session_key=session_key)[0]
        meeting = of1.get("meetings", meeting_key=info["meeting_key"])[0]
        self.session_key = session_key
        self.corrections: dict[str, int] = {}  # what the adapter filled in or dropped, for the data-quality report
        self.event = {"EventName": meeting["meeting_name"], "Location": CIRCUIT_ALIASES.get(info["location"], info["location"])}
        self.t0_date = pd.Timestamp(info["date_start"]).tz_convert("UTC").tz_localize(None)
        self.session_end = pd.Timestamp(info["date_end"]).tz_convert("UTC").tz_localize(None)

        drivers = pd.DataFrame(of1.get("drivers", session_key=session_key))
        self._drivers = drivers.drop_duplicates("driver_number").set_index("driver_number")
        result = of1.get("session_result", session_key=session_key)
        laps_run = [r.get("number_of_laps") for r in result if r.get("number_of_laps")]
        self.total_laps = int(max(laps_run)) if laps_run else None

        self.race_control_messages = self._race_control()
        self.weather_data = self._weather()
        self.laps = self._laps()
        self._car_data: dict[str, pd.DataFrame] | None = None
        self._load_telemetry = load_telemetry
        if self.total_laps is None and not self.laps.empty:
            self.total_laps = int(self.laps["LapNumber"].max())

    # ── race control, weather ────────────────────────────────────────────────
    def _race_control(self) -> pd.DataFrame:
        rows = of1.get("race_control", session_key=self.session_key)
        if not rows:
            return pd.DataFrame(columns=["Time", "Category", "Message", "Status", "Flag", "Scope", "Sector", "Lap"])
        df = pd.DataFrame(rows)
        return pd.DataFrame({
            "Time": _ts(df["date"]),
            "Category": df["category"],
            "Message": df["message"],
            "Status": None,
            "Flag": df["flag"],
            "Scope": df["scope"],
            "Sector": df["sector"],
            "Lap": df["lap_number"],
        }).sort_values("Time").reset_index(drop=True)

    def _weather(self) -> pd.DataFrame:
        rows = of1.get("weather", session_key=self.session_key)
        if not rows:
            return pd.DataFrame(columns=["Time", "AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed", "Rainfall"])
        df = pd.DataFrame(rows)
        return pd.DataFrame({
            "Time": _ts(df["date"]) - self.t0_date,
            "AirTemp": df["air_temperature"],
            "TrackTemp": df["track_temperature"],
            "Humidity": df["humidity"],
            "Pressure": df["pressure"],
            "WindSpeed": df["wind_speed"],
            "Rainfall": df["rainfall"].fillna(0).astype(float) > 0,
        }).sort_values("Time").reset_index(drop=True)

    # ── track status from race control ──────────────────────────────────────
    def _status_windows(self) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
        """(code, start, end) intervals during which a condition was in force."""
        end_of_session = self.session_end + pd.Timedelta(hours=1)
        out: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
        sc_start = vsc_start = red_start = None
        yellow: dict[str, pd.Timestamp] = {}
        for _, m in self.race_control_messages.iterrows():
            t, msg = m["Time"], str(m["Message"] or "").upper()
            flag, scope, sector = str(m["Flag"] or "").upper(), str(m["Scope"] or ""), m["Sector"]
            # 2022-25 messages say "VIRTUAL SAFETY CAR DEPLOYED/ENDING"; 2026 says "VSC DEPLOYED/ENDING".
            if "VIRTUAL SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg:
                vsc_start = t
            elif ("VIRTUAL SAFETY CAR ENDING" in msg or "VSC ENDING" in msg) and vsc_start is not None:
                out.append(("6", vsc_start, t)); vsc_start = None
            elif ("SAFETY CAR DEPLOYED" in msg or "SAFETY CAR LIGHTS ON" in msg) and "VIRTUAL" not in msg:
                sc_start = t if sc_start is None else sc_start
            elif "SAFETY CAR IN THIS LAP" in msg and sc_start is not None:
                out.append(("4", sc_start, t + pd.Timedelta(minutes=2))); sc_start = None
            elif ("STANDING START" in msg or "RACE START" in msg) and sc_start is not None and red_start is None:
                out.append(("4", sc_start, t)); sc_start = None  # lights on before the start, or a restart behind the car
            elif ((flag == "RED" and scope in ("Track", "")) or ("RED FLAG" in msg and "CHEQUERED" not in msg)) and red_start is None:
                # Some red flags arrive as "RED FLAG - RACE SUSPENDED" with no flag field.
                red_start = t
            elif red_start is not None and ("PIT EXIT OPEN" in msg or "RACE WILL RESUME" in msg or "GREEN LIGHT" in msg
                                            or "RACE WILL RESTART" in msg or "STANDING START" in msg
                                            or "SESSION STARTED" in msg or "SAFETY CAR LIGHTS ON" in msg):
                out.append(("5", red_start, t)); red_start = None
                if "SAFETY CAR LIGHTS ON" in msg:
                    sc_start = t
            elif flag in ("YELLOW", "DOUBLE YELLOW"):
                key = f"{scope}:{sector}"
                yellow.setdefault(key, t)
            elif flag in ("CLEAR", "GREEN") and scope in ("Sector", "Track"):
                key = f"{scope}:{sector}"
                if key in yellow:
                    out.append(("2", yellow.pop(key), t))
        for code, start in (("4", sc_start), ("6", vsc_start), ("5", red_start)):
            if start is not None:
                out.append((code, start, end_of_session))
        out += [("2", s, end_of_session) for s in yellow.values()]
        return out

    def _repair_merged_laps(self, L: pd.DataFrame) -> pd.DataFrame:
        """OpenF1 sometimes folds two laps into one row for most of the field (2026 Australia: "lap 1" runs
        from the start to the end of the second lap, with no duration), so every later lap is numbered one too
        low. Pit and stint records keep the true numbering (checked against TracingInsights and the official
        result). Detect it field-wide: no duration, and the next lap starts more than 1.7 median laps later.
        Repair: shift later lap rows up by one and insert the missing lap with no time (its time is unknown)."""
        L = L.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
        gap = (L.groupby("driver_number")["start"].shift(-1) - L["start"]).dt.total_seconds()
        typical = L["lap_duration"].median()
        merged = L["lap_duration"].isna() & (gap > 1.7 * typical)
        share = merged.groupby(L["lap_number"]).mean()
        size = L.groupby("lap_number").size()
        for k in sorted(share[(share >= 0.5) & (size.reindex(share.index) >= 10)].index, reverse=True):
            drivers = L.loc[merged & (L["lap_number"] == k), "driver_number"]
            first = L["driver_number"].isin(drivers) & (L["lap_number"] == k)
            later = L["driver_number"].isin(drivers) & (L["lap_number"] > k)
            L.loc[later, "lap_number"] += 1
            filler = L[first].copy()
            filler["lap_number"] = k + 1
            filler["lap_duration"] = np.nan
            for col in ("duration_sector_1", "duration_sector_2", "duration_sector_3"):
                filler[col] = np.nan
            filler["is_pit_out_lap"] = False
            # the unknown split of the merged window: the first lap gets the slower, standing-start share
            first_len = 1.1 * typical
            filler["start"] = L.loc[first, "start"].to_numpy() + pd.to_timedelta(first_len, unit="s")
            L = pd.concat([L, filler], ignore_index=True).sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
            self.corrections["field_wide_merged_lap_repaired"] = self.corrections.get("field_wide_merged_lap_repaired", 0) + int(len(filler))
        return L

    # ── laps ─────────────────────────────────────────────────────────────────
    def _laps(self) -> pd.DataFrame:
        raw = of1.get("laps", session_key=self.session_key)
        if not raw:
            raise RuntimeError(f"OpenF1 session {self.session_key} has no laps")
        L = pd.DataFrame(raw)
        L["start"] = _ts(L["date_start"]) if L["date_start"].notna().any() else pd.NaT
        L = L.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

        L = self._repair_merged_laps(L)

        # A missing lap start is the previous lap's start + duration (when both are known).
        prev_end = L.groupby("driver_number")["start"].shift() + _td(L.groupby("driver_number")["lap_duration"].shift())
        self.corrections["lap_start_filled_from_previous_lap"] = int((L["start"].isna() & prev_end.notna()).sum())
        L["start"] = L["start"].fillna(prev_end)
        nxt_start = L.groupby("driver_number")["start"].shift(-1)
        L["end"] = L["start"] + _td(L["lap_duration"])
        L["end"] = L["end"].fillna(nxt_start)

        L["Driver"] = L["driver_number"].map(self._drivers["name_acronym"])
        L["Team"] = L["driver_number"].map(self._drivers["team_name"])
        self.corrections["laps_dropped_unknown_driver"] = int(L["Driver"].isna().sum())
        L = L[L["Driver"].notna()].copy()

        # Position at lap end.
        pos = pd.DataFrame(of1.get("position", session_key=self.session_key))
        L["Position"] = np.nan
        if not pos.empty:
            pos["date"] = _ts(pos["date"])
            pos = pos.sort_values("date")
            parts = []
            for num, grp in L.groupby("driver_number"):
                p = pos[pos["driver_number"] == num][["date", "position"]]
                g = grp.sort_values("end")
                if p.empty or g["end"].notna().sum() == 0:
                    parts.append(grp); continue
                m = pd.merge_asof(g.dropna(subset=["end"]).assign(_k=lambda d: d["end"]), p,
                                  left_on="_k", right_on="date", direction="backward")
                m.index = g.dropna(subset=["end"]).index
                g.loc[m.index, "Position"] = m["position"].to_numpy()
                parts.append(g)
            L = pd.concat(parts).sort_values(["driver_number", "lap_number"])

        # Pit stops: in-lap gets PitInTime; the lap after gets PitOutTime = in + lane time.
        pit = pd.DataFrame(of1.get("pit", session_key=self.session_key))
        L["PitInTime"] = pd.Series(pd.NaT, index=L.index, dtype="timedelta64[ns]")
        L["PitOutTime"] = pd.Series(pd.NaT, index=L.index, dtype="timedelta64[ns]")
        if not pit.empty:
            lane = pit["lane_duration"] if "lane_duration" in pit else pit["pit_duration"]
            pit = pit.assign(_in=_ts(pit["date"]) - self.t0_date, _lane=lane.astype(float))
            for _, p in pit.iterrows():
                sel = (L["driver_number"] == p["driver_number"]) & (L["lap_number"] == p["lap_number"])
                L.loc[sel, "PitInTime"] = p["_in"]
                nxt = (L["driver_number"] == p["driver_number"]) & (L["lap_number"] == p["lap_number"] + 1)
                if pd.notna(p["_lane"]):
                    L.loc[nxt, "PitOutTime"] = p["_in"] + pd.Timedelta(seconds=float(p["_lane"]))
        L["PitInTime"] = pd.to_timedelta(L["PitInTime"])
        L["PitOutTime"] = pd.to_timedelta(L["PitOutTime"])
        # Out-laps flagged by the source but without a measured lane time still count as out-laps.
        self.corrections["pit_out_laps_without_lane_time"] = int(
            (L["is_pit_out_lap"].fillna(False).astype(bool) & L["PitOutTime"].isna()).sum())
        L.loc[L["is_pit_out_lap"].fillna(False).astype(bool) & L["PitOutTime"].isna(), "PitOutTime"] = (
            L["start"] - self.t0_date)

        # Tyres from stints. OpenF1 is inconsistent about stint boundaries: sometimes a stint ends on the
        # pit in-lap and the next starts the lap after (disjoint), sometimes both name the in-lap (shared).
        # A pit in-lap is run on the OLD set, so a lap claimed by two stints goes to the earlier one when
        # the pit endpoint lists a stop on that lap, else to the later one.
        st = pd.DataFrame(of1.get("stints", session_key=self.session_key))
        pit_laps = {(int(r.driver_number), int(r.lap_number)) for r in pit.itertuples()} if not pit.empty else set()
        L["Stint"], L["Compound"], L["TyreLife"], L["FreshTyre"] = np.nan, None, np.nan, True
        corr = self.corrections
        if not st.empty:
            for num, grp in L.groupby("driver_number"):
                stints = st[st["driver_number"] == num].sort_values("stint_number").to_dict("records")
                if not stints:
                    continue
                last_end = max((x["lap_end"] if pd.notna(x["lap_end"]) else 10_000) for x in stints)
                for idx, lap in zip(grp.index, grp["lap_number"]):
                    hit = [x for x in stints if x["lap_start"] <= lap <= (x["lap_end"] if pd.notna(x["lap_end"]) else 10_000)]
                    if not hit:
                        if lap > last_end and lap - last_end <= 2:  # trailing lap(s) after the final recorded stint
                            hit = [stints[-1]]
                            corr["laps_assigned_to_last_stint"] = corr.get("laps_assigned_to_last_stint", 0) + 1
                        else:
                            corr["laps_without_stint"] = corr.get("laps_without_stint", 0) + 1
                            continue
                    x = hit[0] if (len(hit) > 1 and (int(num), int(lap)) in pit_laps) else hit[-1]
                    age0 = int(x["tyre_age_at_start"]) if pd.notna(x["tyre_age_at_start"]) else 0
                    comp = str(x["compound"]).upper() if x["compound"] is not None else None
                    L.at[idx, "Stint"] = x["stint_number"]
                    L.at[idx, "Compound"] = None if comp in UNKNOWN_COMPOUNDS else comp
                    if comp in UNKNOWN_COMPOUNDS:
                        corr["laps_with_unknown_compound"] = corr.get("laps_with_unknown_compound", 0) + 1
                    L.at[idx, "TyreLife"] = age0 + (lap - x["lap_start"]) + 1
                    L.at[idx, "FreshTyre"] = age0 == 0

            # A pit in-lap is run on the old set whichever way the stints data draws its boundary (some races
            # start the new stint on the in-lap itself). A stint cannot begin on an in-lap: copy the lap before.
            for (num, plap) in sorted(pit_laps):
                cur = L.index[(L["driver_number"] == num) & (L["lap_number"] == plap)]
                prv = L.index[(L["driver_number"] == num) & (L["lap_number"] == plap - 1)]
                if len(cur) and len(prv) and pd.notna(L.at[prv[0], "Stint"]) and L.at[cur[0], "Stint"] != L.at[prv[0], "Stint"]:
                    for col in ("Stint", "Compound", "FreshTyre"):
                        L.at[cur[0], col] = L.at[prv[0], col]
                    L.at[cur[0], "TyreLife"] = L.at[prv[0], "TyreLife"] + 1
                    corr["in_laps_kept_on_old_stint"] = corr.get("in_laps_kept_on_old_stint", 0) + 1

            # A recorded stop whose tyre change is missing from the stints data (same stint before and after):
            # the new set's compound and age are unknown, so they are left empty rather than guessed.
            for (num, plap) in sorted(pit_laps):
                a = L[(L["driver_number"] == num) & (L["lap_number"] == plap)]
                b = L[(L["driver_number"] == num) & (L["lap_number"] == plap + 1)]
                if a.empty or b.empty or pd.isna(a["Stint"].iloc[0]) or pd.isna(b["Stint"].iloc[0]):
                    continue
                if a["Stint"].iloc[0] == b["Stint"].iloc[0]:
                    after = (L["driver_number"] == num) & (L["lap_number"] > plap) & (L["Stint"] == a["Stint"].iloc[0])
                    L.loc[after, "Stint"] = a["Stint"].iloc[0] + 0.5  # renumbered below
                    L.loc[after, "Compound"] = None
                    L.loc[after, "TyreLife"] = np.nan
                    corr["laps_after_unrecorded_tyre_change"] = corr.get("laps_after_unrecorded_tyre_change", 0) + int(after.sum())
                    corr["pit_stops_without_recorded_tyre_change"] = corr.get("pit_stops_without_recorded_tyre_change", 0) + 1
            L["Stint"] = L.groupby("driver_number")["Stint"].transform(lambda c: c.rank(method="dense"))

        # Track status per lap window.
        windows = self._status_windows()
        codes = []
        for s, e in zip(L["start"], L["end"]):
            active = []
            if pd.notna(s) and pd.notna(e):
                for code, ws, we in windows:
                    if ws < e and we > s and code not in active:
                        active.append(code)
            codes.append("".join(sorted(active, key=lambda c: {"5": 0, "4": 1, "6": 2, "2": 3}[c])) or "1")
        L["TrackStatus"] = codes

        # Neutralisation the race-control messages did not announce (a start behind the safety car in the rain, a restart):
        # when the whole field is far slower than the race's usual lap, the lap is not a racing lap whatever the messages say.
        field_med = L.groupby("lap_number")["lap_duration"].transform("median")
        field_n = L.groupby("lap_number")["lap_duration"].transform("count")
        slow = (field_med > 1.35 * L["lap_duration"].median()) & (field_n >= 8)
        unannounced = slow & ~L["TrackStatus"].str.contains("[456]")
        self.corrections["laps_marked_neutralised_from_field_pace"] = int(unannounced.sum())
        L.loc[unannounced, "TrackStatus"] = "4" + L.loc[unannounced, "TrackStatus"].replace("1", "")

        accurate = (
            L["lap_duration"].notna() & (L["lap_number"] > 1)
            & L["PitInTime"].isna() & L["PitOutTime"].isna() & (L["TrackStatus"] == "1")
        )
        # A stopped car's "lap" (the source has 1000+ s laps with no flag) is not a racing lap: FastF1's flag would
        # exclude it, and left in it poisons the wear targets (a 124 s target in 2026 before this rule).
        too_slow = L["lap_duration"] > 1.5 * L["lap_duration"].median()
        self.corrections["laps_marked_inaccurate_stopped_car"] = int((accurate & too_slow).sum())
        accurate = accurate & ~too_slow
        if self.total_laps is not None:
            past = L["lap_number"] > self.total_laps
            self.corrections["laps_past_race_distance_dropped"] = int(past.sum())
            L, accurate = L[~past], accurate[~past]
        out = pd.DataFrame({
            "Driver": L["Driver"], "DriverNumber": L["driver_number"].astype(str), "Team": L["Team"],
            "LapNumber": L["lap_number"].astype(float),
            "LapStartTime": L["start"] - self.t0_date, "Time": L["end"] - self.t0_date,
            "LapTime": _td(L["lap_duration"]),
            "Sector1Time": _td(L["duration_sector_1"]), "Sector2Time": _td(L["duration_sector_2"]),
            "Sector3Time": _td(L["duration_sector_3"]),
            "Position": L["Position"], "PitInTime": L["PitInTime"], "PitOutTime": L["PitOutTime"],
            "TrackStatus": L["TrackStatus"], "Stint": L["Stint"], "Compound": L["Compound"],
            "TyreLife": L["TyreLife"], "FreshTyre": L["FreshTyre"].astype(bool),
            "IsAccurate": accurate,
            # speed traps (km/h) at intermediate 1, intermediate 2 and the speed-trap line, FastF1's names;
            # not part of the main tables (see scripts/build_speed_traps.py)
            "SpeedI1": L["i1_speed"].astype(float), "SpeedI2": L["i2_speed"].astype(float),
            "SpeedST": L["st_speed"].astype(float),
        })
        return out.reset_index(drop=True)

    # ── telemetry (large; fetched only when asked) ───────────────────────────
    @property
    def car_data(self) -> dict[str, pd.DataFrame]:
        if not self._load_telemetry:
            raise AttributeError("telemetry not loaded for this session")
        if self._car_data is None:
            self._car_data = self._fetch_car_data()
        return self._car_data

    def _fetch_car_data(self) -> dict[str, pd.DataFrame]:
        lo = (self.laps["LapStartTime"].min() + self.t0_date - pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
        hi = (self.laps["Time"].max() + self.t0_date + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
        out: dict[str, pd.DataFrame] = {}
        for num in sorted(self.laps["DriverNumber"].unique(), key=int):
            rows = of1.get("car_data", session_key=self.session_key, driver_number=int(num),
                           **{"date>": lo, "date<": hi})
            if not rows:
                continue
            df = pd.DataFrame(rows)
            out[num] = pd.DataFrame({
                "SessionTime": _ts(df["date"]) - self.t0_date,
                "Speed": df["speed"], "Throttle": df["throttle"],
                "Brake": df["brake"].astype(float) > 0, "DRS": df["drs"], "nGear": df["n_gear"],
            })
        return out
