import { create } from "zustand";
import type { Engine, PaceModel, ViewId } from "@/lib/types";

export const VIEWS: { id: ViewId; label: string; key: string }[] = [
  { id: "race", label: "Race", key: "1" },
  { id: "strategy", label: "Strategy", key: "2" },
  { id: "simulation", label: "Simulation", key: "3" },
  { id: "tyre", label: "Tyre", key: "4" },
  { id: "driver", label: "Driver", key: "5" },
  { id: "model", label: "Model", key: "6" },
];

export const ENGINES: { id: Engine; label: string; gist: string }[] = [
  { id: "search", label: "Search", gist: "Simulates every plan and picks the best" },
  { id: "gametheory", label: "Game theory", gist: "Assumes the car ahead answers our move as well as it can" },
  { id: "rl", label: "RL", gist: "A policy trained by trial and error in the simulator" },
];

export const SPEEDS = [1, 2, 5] as const;
export type Theme = "dark" | "light";

export interface ReplayState {
  raceId: string;
  view: ViewId;
  lap: number;
  totalLaps: number;
  driver: string | null;
  engine: Engine;
  model: PaceModel;
  playing: boolean;
  speed: (typeof SPEEDS)[number];
  theme: Theme;

  hydrate: (p: Partial<Pick<ReplayState, "raceId" | "view" | "lap" | "driver" | "engine" | "model">>) => void;
  setLap: (lap: number) => void;
  stepLap: (delta: number) => void;
  setTotalLaps: (n: number) => void;
  setDriver: (d: string) => void;
  setView: (v: ViewId) => void;
  setEngine: (e: Engine) => void;
  setModel: (m: PaceModel) => void;
  setRace: (raceId: string) => void;
  setPlaying: (on: boolean) => void;
  setSpeed: (s: (typeof SPEEDS)[number]) => void;
  setTheme: (t: Theme) => void;
}

function readTheme(): Theme {
  try {
    return localStorage.getItem("overtake-theme") === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

export const useReplay = create<ReplayState>()((set, get) => ({
  raceId: "2023_bahrain",
  view: "race",
  lap: 1,
  totalLaps: 0,
  driver: null,
  engine: "search",
  model: "baseline",
  playing: false,
  speed: 1,
  theme: readTheme(),

  hydrate: (p) => set((s) => ({ ...s, ...p })),
  setLap: (lap) => {
    const { totalLaps } = get();
    const max = totalLaps || lap;
    set({ lap: Math.max(1, Math.min(max, Math.round(lap))) });
  },
  stepLap: (delta) => get().setLap(get().lap + delta),
  setTotalLaps: (totalLaps) => set((s) => ({ totalLaps, lap: Math.min(s.lap, totalLaps || s.lap) })),
  setDriver: (driver) => set({ driver }),
  setView: (view) => set({ view }),
  setEngine: (engine) => set({ engine }),
  setModel: (model) => set({ model }),
  setRace: (raceId) => set({ raceId, lap: 1, totalLaps: 0, playing: false }),
  setPlaying: (playing) => set({ playing }),
  setSpeed: (speed) => set({ speed }),
  setTheme: (theme) => {
    try {
      localStorage.setItem("overtake-theme", theme);
    } catch {
      /* storage blocked: theme still applies for this visit */
    }
    document.documentElement.dataset.theme = theme;
    set({ theme });
  },
}));

// Read-only handle for the spoiler-boundary test (scripts/verify.mjs) and for debugging.
(window as unknown as { __overtake: typeof useReplay }).__overtake = useReplay;
