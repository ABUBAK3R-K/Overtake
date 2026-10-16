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
        self.event = {"EventName": meeting["meeting_name"], "Location": info["location"]}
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
            if "VIRTUAL SAFETY CAR DEPLOYED" in msg:
                vsc_start = t
            elif "VIRTUAL SAFETY CAR ENDING" in msg and vsc_start is not None:
                out.append(("6", vsc_start, t)); vsc_start = None
            elif "SAFETY CAR DEPLOYED" in msg and "VIRTUAL" not in msg:
                sc_start = t
            elif "SAFETY CAR IN THIS LAP" in msg and sc_start is not None:
                out.append(("4", sc_start, t + pd.Timedelta(minutes=2))); sc_start = None
            elif flag == "RED" and scope in ("Track", "") and red_start is None:
                red_start = t
            elif red_start is not None and ("PIT EXIT OPEN" in msg or "RACE WILL RESUME" in msg
                                            or "GREEN LIGHT" in msg or "RACE WILL RESTART" in msg):
                out.append(("5", red_start, t)); red_start = None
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

    # ── laps ─────────────────────────────────────────────────────────────────
    def _laps(self) -> pd.DataFrame:
        raw = of1.get("laps", session_key=self.session_key)
        if not raw:
            raise RuntimeError(f"OpenF1 session {self.session_key} has no laps")
        L = pd.DataFrame(raw)
        L["start"] = _ts(L["date_start"]) if L["date_start"].notna().any() else pd.NaT
        L = L.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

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

        # Tyres from stints.
        st = pd.DataFrame(of1.get("stints", session_key=self.session_key))
        L["Stint"], L["Compound"], L["TyreLife"], L["FreshTyre"] = np.nan, None, np.nan, True
        if not st.empty:
            for _, s in st.iterrows():
                end = s["lap_end"] if pd.notna(s["lap_end"]) else 10_000
                sel = ((L["driver_number"] == s["driver_number"]) & (L["lap_number"] >= s["lap_start"])
                       & (L["lap_number"] <= end))
                age0 = int(s["tyre_age_at_start"]) if pd.notna(s["tyre_age_at_start"]) else 0
                comp = str(s["compound"]).upper() if s["compound"] is not None else None
                L.loc[sel, "Stint"] = s["stint_number"]
                L.loc[sel, "Compound"] = None if comp in UNKNOWN_COMPOUNDS else comp
                if comp in UNKNOWN_COMPOUNDS:
                    self.corrections["laps_with_unknown_compound"] = self.corrections.get("laps_with_unknown_compound", 0) + int(sel.sum())
                L.loc[sel, "TyreLife"] = age0 + (L.loc[sel, "lap_number"] - s["lap_start"]) + 1
                L.loc[sel, "FreshTyre"] = age0 == 0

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

        accurate = (
            L["lap_duration"].notna() & (L["lap_number"] > 1)
            & L["PitInTime"].isna() & L["PitOutTime"].isna() & (L["TrackStatus"] == "1")
        )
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
