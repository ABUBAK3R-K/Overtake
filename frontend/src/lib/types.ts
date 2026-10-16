// Shapes returned by backend/main.py. Only the fields the UI reads are typed.

export type Compound = "SOFT" | "MEDIUM" | "HARD" | "INTERMEDIATE" | "WET" | string;
export type Engine = "search" | "gametheory" | "rl";
export type PaceModel = "baseline" | "gnn";
export type ViewId = "race" | "strategy" | "simulation" | "tyre" | "driver" | "model";

export interface Race {
  race_id: string;
  season: number;
  round: number;
  event_name: string;
  circuit: string;
  total_laps: number;
  weather_summary?: string;
}

export interface PitStop {
  driver: string;
  lap: number;
  duration?: number | null;
  compound_before?: string;
  compound_after?: string;
}

export interface RaceControlMessage {
  lap: number;
  event_type: string;
  message: string;
  category?: string;
}

export type TrackStatus = "RACING" | "SAFETY_CAR" | "VIRTUAL_SAFETY_CAR" | "RED_FLAG" | string;

/** One lap of /api/replay/{race}/frames: RaceState as of the end of `lap`. */
export interface Frame {
  race_id: string;
  lap: number;
  total_laps: number;
  circuit: string;
  positions: Record<string, number>;
  gaps: Record<string, number>;
  intervals: Record<string, number>;
  tyres: Record<string, [Compound, number]>;
  safety_car: boolean;
  status: TrackStatus;
  weather: { track_temp?: number; air_temp?: number; is_wet?: boolean; rainfall?: boolean };
  last_lap_times: Record<string, number>;
  pit_stops_count: Record<string, number>;
  retired: Record<string, string>;
  fastest_lap: { driver?: string; lap?: number; lap_time?: number } | null;
  pit_stops: PitStop[];
  race_control: RaceControlMessage[];
}

export interface DriverInfo {
  driver: string;
  team: string;
  team_color: string | null;
}

export interface TrackOutline {
  race_id: string;
  circuit: string;
  length_m: number;
  box: number;
  points: [number, number][];
  corners: { label: string; x: number; y: number; fraction: number }[];
  /** Set when this race had no telemetry and the outline comes from another season. */
  borrowed_from?: string;
}

export interface Candidate {
  name: string;
  action?: string;
  pit_laps: number[];
  compounds: Compound[];
  description?: string;
  expected_position: number;
  position_std?: number;
  expected_time?: number;
  win_prob?: number;
  podium_prob?: number;
  points_prob?: number;
  ci_95?: [number, number];
  finish_prob_by_position?: Record<string, number>;
  policy_prob?: number;
  rival_response?: string;
  vs_rival_options?: Record<string, number>;
}

/** Plan A minus plan B in finishing position, per simulated race (negative = A finishes ahead). */
export interface PairedDifference {
  mean_diff: number;
  ci_95: [number, number];
  n: number;
  coin_flip: boolean;
}

export interface StrategyRec {
  target_driver: string;
  engine: Engine;
  action: string;
  tyre: Compound | null;
  pit_lap: number | null;
  expected_gain: number;
  confidence: number;
  expected_position: number;
  position_std?: number;
  win_prob: number;
  podium_prob: number;
  points_prob?: number;
  reasoning?: string;
  /** Simulated races per plan, and whether the call is within simulation noise (paired 95% interval spans zero). */
  n_sims?: number;
  coin_flip?: boolean;
  vs_stay_out?: PairedDifference | null;
  vs_runner_up?: (PairedDifference & { plan: string }) | null;
  /** Plain-language caveats when the call rests on weak signal (near-equal compounds, unseen circuit). */
  signal_notes?: string[];
  strategy?: { name: string; pit_laps: number[]; compounds: Compound[] };
  candidates?: Candidate[];
  rival_driver?: string;
}

export interface LapPrediction {
  predicted_next_lap_time: number;
  previous_lap_time: number | null;
  predicted_delta: number;
  model: PaceModel;
}
