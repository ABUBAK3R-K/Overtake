import { keepPreviousData, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { api, ApiError } from "./api";
import { progressKey, streamQuery, useStreamProgress } from "./stream";
import type { DriverInfo, Engine, Frame, LapPrediction, PaceModel, Race, StrategyRec, TrackOutline } from "./types";

const forever = { staleTime: Infinity, gcTime: 30 * 60_000 } as const;

export const useRaces = () =>
  useQuery({ queryKey: ["races"], queryFn: ({ signal }) => api<Race[]>("/api/races", signal), ...forever });

export const useDrivers = (raceId: string) =>
  useQuery({
    queryKey: ["drivers", raceId],
    queryFn: ({ signal }) => api<DriverInfo[]>(`/api/race/${raceId}/drivers`, signal),
    ...forever,
  });

export const useTrack = (raceId: string) =>
  useQuery({
    queryKey: ["track", raceId],
    queryFn: ({ signal }) => api<TrackOutline>(`/api/track/${raceId}`, signal),
    retry: (n, err) => !(err instanceof ApiError && err.status === 404) && n < 2,
    ...forever,
  });

// ---------------------------------------------------------------------------
// Lap frames. Spoiler boundary (docs/ui-design-plan.md §7): every request here
// is for laps <= the lap the user is on. Nothing is fetched ahead.

const frameKey = (raceId: string, lap: number) => ["frame", raceId, lap] as const;
type FramesResponse = { total_laps: number; frames: Frame[] };

const fetchFrames = (raceId: string, from: number, to: number, signal?: AbortSignal) =>
  api<FramesResponse>(`/api/replay/${raceId}/frames?from_lap=${from}&to_lap=${to}`, signal);

/** The frame for the current lap. Keeps showing the previous lap's frame
 *  while the new one loads, so scrubbing never blanks the screen. */
export function useFrame(raceId: string, lap: number) {
  return useQuery({
    queryKey: frameKey(raceId, lap),
    queryFn: async ({ signal }) => (await fetchFrames(raceId, lap, lap, signal)).frames[0],
    placeholderData: (prev) => (prev && prev.race_id === raceId ? prev : undefined),
    enabled: lap >= 1,
    ...forever,
  });
}

/** Fill in every lap before the current one that is not cached yet (deep
 *  links, jumps forward), in one request, after the cursor settles. */
export function useBackfillFrames(raceId: string, lap: number) {
  const qc = useQueryClient();
  useEffect(() => {
    const run = async () => {
      let first = 0;
      for (let l = 1; l < lap; l++) {
        if (!qc.getQueryData(frameKey(raceId, l))) {
          first = l;
          break;
        }
      }
      if (!first) return;
      try {
        const res = await fetchFrames(raceId, first, lap - 1);
        for (const f of res.frames) qc.setQueryData(frameKey(raceId, f.lap), f);
      } catch {
        /* the timeline shows gaps; the current lap still works */
      }
    };
    // After the cursor settles, and when the browser is idle: the backfill re-renders the timeline and charts, and
    // doing that during the first load is main-thread time the current lap does not need.
    const w = window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number; cancelIdleCallback?: (id: number) => void };
    let idle: number | undefined;
    const timer = window.setTimeout(() => {
      if (w.requestIdleCallback) idle = w.requestIdleCallback(() => void run(), { timeout: 2000 });
      else void run();
    }, 200);
    return () => {
      window.clearTimeout(timer);
      if (idle !== undefined) w.cancelIdleCallback?.(idle);
    };
  }, [qc, raceId, lap]);
}

/** Cached frames for laps 1..lap, read-only (never triggers a fetch). */
export function useFramesUpTo(raceId: string, lap: number): (Frame | undefined)[] {
  return useQueries({
    queries: Array.from({ length: Math.max(0, lap) }, (_, i) => ({
      queryKey: frameKey(raceId, i + 1),
      queryFn: () => Promise.reject(new Error("read-only")),
      enabled: false,
      ...forever,
    })),
    combine: (results) => results.map((r) => r.data as Frame | undefined),
  });
}

// ---------------------------------------------------------------------------

export const strategyKey = (raceId: string, lap: number, driver: string, engine: Engine) =>
  ["strategy", raceId, lap, driver, engine] as const;

export const CALL_SIMS = 200;

export interface StrategyProgress {
  phase: "loading_policy" | "preparing" | "simulating";
  done: number;
  total: number;
}

/** A recommendation from one engine, streamed so the UI can show real
 *  progress (laps simulated) while it is computed. Shared cache: the call,
 *  the Strategy view and the engine comparison all read the same entry. */
export function useStrategy(raceId: string, lap: number, driver: string | null, engine: Engine, enabled: boolean) {
  const queryKey = strategyKey(raceId, lap, driver ?? "", engine);
  const q = useQuery({
    queryKey,
    queryFn: ({ signal }) =>
      streamQuery<StrategyRec>(
        `/api/strategy/${raceId}/${lap}/stream?driver=${driver}&engine=${engine}&sims=${CALL_SIMS}`,
        progressKey(queryKey),
        signal,
      ),
    enabled: enabled && !!driver,
    retry: false,
    ...forever,
  });
  const progress = useStreamProgress((s) => s[progressKey(queryKey)]) as StrategyProgress | undefined;
  return { ...q, progress };
}

export function useLapPrediction(raceId: string, lap: number, driver: string | null, model: PaceModel, enabled = true) {
  return useQuery({
    queryKey: ["lap-prediction", raceId, lap, driver, model],
    queryFn: ({ signal }) => api<LapPrediction>(`/api/lap-prediction/${raceId}/${driver}/${lap}?model=${model}`, signal),
    enabled: enabled && !!driver,
    retry: false,
    placeholderData: keepPreviousData,
    ...forever,
  });
}

export interface Capabilities {
  gnn: boolean;
  gnn_reason: string | null;
  bayes_tyre: boolean;
  fastf1_cache: boolean;
}

export const useCapabilities = () =>
  useQuery({ queryKey: ["capabilities"], queryFn: ({ signal }) => api<Capabilities>("/api/capabilities", signal), ...forever });

/** Whether a trained GNN is on the server, from /api/capabilities (no failing probe request). */
export function useGnnAvailable() {
  const { data } = useCapabilities();
  if (!data) return { available: false, reason: "Checking whether a GNN is available…" };
  return { available: data.gnn, reason: data.gnn_reason ?? "" };
}

// ---------------------------------------------------------------------------
// Tyre, safety car, telemetry, evaluation, library, reveal

export interface CurvePoint {
  age: number;
  loss: number;
  lo?: number;
  hi?: number;
}

export interface TyreCurves {
  model: "xgboost" | "bayes";
  circuit: string;
  circuit_in_training: boolean | null;
  compound: string | null;
  age: number | null;
  laps_left: number;
  safety_car: boolean;
  pit_loss_s: number;
  pit_loss_safety_car_s: number;
  curves: Record<"SOFT" | "MEDIUM" | "HARD", CurvePoint[]>;
}

export const useTyreCurves = (raceId: string, driver: string | null, lap: number, model: "xgboost" | "bayes", enabled = true) =>
  useQuery({
    queryKey: ["tyre-curves", raceId, driver, lap, model],
    // The served model is clamped at 40 laps of tyre age (configs/models.toml max_age); beyond that it is flat by construction.
    queryFn: ({ signal }) => api<TyreCurves>(`/api/tyre/${raceId}/${driver}/${lap}/curves?model=${model}&max_age=40`, signal),
    enabled: enabled && !!driver,
    placeholderData: keepPreviousData,
    ...forever,
  });

export interface TyreShap {
  compound: string;
  current_age: number;
  current_pace_loss_seconds: number;
  shap?: Record<string, number>;
}

export const useTyreShap = (raceId: string, driver: string | null, lap: number) =>
  useQuery({
    queryKey: ["tyre-shap", raceId, driver, lap],
    queryFn: ({ signal }) => api<TyreShap>(`/api/tyre/${raceId}/${driver}/${lap}?include_shap=true&horizon=1`, signal),
    enabled: !!driver,
    placeholderData: keepPreviousData,
    ...forever,
  });

export interface SafetyCarProfile {
  any_sc_prob_per_lap: number;
  phase_multipliers: { max_lap_fraction: number; multiplier: number; phase_name: string }[];
  n_races: number;
}

export const useSafetyCarProfile = (circuit: string | undefined) =>
  useQuery({
    queryKey: ["sc-profile", circuit],
    queryFn: ({ signal }) => api<SafetyCarProfile>(`/api/safety-car/${encodeURIComponent(circuit!)}`, signal),
    enabled: !!circuit,
    ...forever,
  });

/** Chance of at least one SC/VSC in the next `n` laps, as the simulator models it. */
export function scChanceNext(profile: SafetyCarProfile | undefined, lap: number, total: number, n = 10) {
  if (!profile || !total) return undefined;
  let none = 1;
  for (let l = lap + 1; l <= Math.min(total, lap + n); l++) {
    const f = l / total;
    const m = profile.phase_multipliers.find((x) => f <= x.max_lap_fraction)?.multiplier ?? 1;
    none *= 1 - Math.min(1, profile.any_sc_prob_per_lap * m);
  }
  return 1 - none;
}

export interface Reveal {
  stops: { lap: number; compound_before: string; compound_after: string; duration: number | null }[];
  last_lap: number;
  final_position: number | null;
  finished: boolean;
}

/** The only query allowed past the current lap: called from "Reveal what happened" only. */
export const useReveal = (raceId: string, driver: string | null, lap: number, enabled: boolean) =>
  useQuery({
    queryKey: ["reveal", raceId, driver, lap],
    queryFn: ({ signal }) => api<Reveal>(`/api/reveal/${raceId}/${driver}?after_lap=${lap}`, signal),
    enabled: enabled && !!driver,
    ...forever,
  });

export interface TelemetryTrace {
  driver: string;
  lap: number;
  benchmark_driver: string;
  benchmark_lap: number;
  length_m: number;
  distance: number[];
  lap_driver: { speed: number[]; throttle: number[]; brake: number[]; gear: number[] };
  lap_benchmark: { speed: number[]; throttle: number[]; brake: number[]; gear: number[] };
  delta_s: number[];
  corners: { label: string; distance: number }[];
}

export const useTelemetryTrace = (raceId: string, driver: string | null, lap: number, enabled: boolean) =>
  useQuery({
    queryKey: ["trace", raceId, driver, lap],
    queryFn: ({ signal }) => api<TelemetryTrace>(`/api/telemetry-trace/${raceId}/${driver}/${lap}`, signal),
    enabled: enabled && !!driver,
    retry: false,
    ...forever,
  });

export interface CornerRow {
  corner_number: number;
  corner_label: string | number;
  time_lost_s: number;
  min_speed_delta_kmh?: number;
  throttle_delta_pct?: number;
  brake_point_delta_m?: number;
  gear_driver?: number;
  gear_benchmark?: number;
}

export interface CornerAnalysis {
  corners: CornerRow[];
  total_time_lost_s: number;
  benchmark_driver: string;
  benchmark_lap: number;
}

export const useCornerAnalysis = (raceId: string, driver: string | null, lap: number, enabled: boolean) =>
  useQuery({
    queryKey: ["corners", raceId, driver, lap],
    queryFn: ({ signal }) => api<CornerAnalysis>(`/api/corner-analysis/${raceId}/${driver}/${lap}`, signal),
    enabled: enabled && !!driver,
    retry: false,
    ...forever,
  });

export const useEvalModels = () =>
  useQuery({ queryKey: ["eval-models"], queryFn: ({ signal }) => api<Record<string, any>>("/api/evaluation/models", signal), ...forever });

export const useBacktestReport = () =>
  useQuery({ queryKey: ["eval-backtest"], queryFn: ({ signal }) => api<Record<string, any>>("/api/evaluation/backtest", signal), ...forever });

export interface LibraryRace {
  race_id: string;
  season: number;
  round: number;
  event_name: string;
  circuit: string;
  total_laps: number;
  weather_summary?: string;
  wet?: boolean;
  mixed?: boolean;
  sc_deployments?: number;
  vsc_deployments?: number;
  red_flag_laps?: number;
  sc_heavy?: boolean;
  pit_stops: number;
  has_outline: boolean;
  /** Era profile id ("pre_2022", "ground_effect", "reg_2026"), "race" or "sprint", data source. */
  era?: string;
  format?: "race" | "sprint";
  source?: "fastf1" | "openf1";
  has_telemetry?: boolean;
  new_circuit?: boolean;
  n_cars?: number;
  why?: string;
  silhouette?: [number, number][];
}

export const useLibrary = () =>
  useQuery({ queryKey: ["library"], queryFn: ({ signal }) => api<LibraryRace[]>("/api/library", signal), ...forever });

// ---------------------------------------------------------------------------
// Monte Carlo for every plan, streamed batch by batch

export interface SimPlan {
  name: string;
  pit_laps: number[];
  compounds: string[];
  counts: Record<string, number>;
  n: number;
  expected_position: number;
  position_std: number;
  win_prob: number;
  p2_prob: number;
  p3_prob: number;
  podium_prob: number;
  points_prob: number;
  gap_median: number;
  gap_counts: number[];
}

export interface SimResult {
  driver: string;
  seed: number;
  batch: number;
  done: number;
  total: number;
  n_cars: number;
  gap_edges: number[];
  plans: SimPlan[];
}

export function useSimulation(raceId: string, lap: number, driver: string | null, sims: number, seed: number, enabled: boolean) {
  const queryKey = ["simulation", raceId, lap, driver, sims, seed] as const;
  const q = useQuery({
    queryKey,
    queryFn: ({ signal }) =>
      streamQuery<SimResult>(
        `/api/simulation/${raceId}/${lap}/stream?driver=${driver}&sims=${sims}&seed=${seed}&batch=100`,
        progressKey(queryKey),
        signal,
      ),
    enabled: enabled && !!driver,
    retry: false,
    ...forever,
  });
  const partial = useStreamProgress((s) => s[progressKey(queryKey)]) as SimResult | undefined;
  return { ...q, partial };
}
