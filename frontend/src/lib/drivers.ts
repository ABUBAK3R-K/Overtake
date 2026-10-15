import { useMemo } from "react";
import { useReplay } from "@/state/store";
import { CALL_BG, legibleOn, PANEL } from "./accent";
import { useDrivers } from "./queries";

export interface DriverColor {
  team: string;
  /** The team colour adjusted to 3:1 on this theme's panel. */
  color: string;
  /** The same, adjusted for the call board. */
  onCall: string;
}

const NEUTRAL = { dark: "#97aab7", light: "#4a5e6b" };

export function useDriverColors(raceId: string): Record<string, DriverColor> {
  const { data } = useDrivers(raceId);
  const theme = useReplay((s) => s.theme);
  return useMemo(() => {
    const out: Record<string, DriverColor> = {};
    for (const d of data ?? []) {
      const raw = d.team_color ?? NEUTRAL[theme];
      out[d.driver] = {
        team: d.team,
        color: legibleOn(raw, PANEL[theme], 3),
        onCall: legibleOn(raw, CALL_BG[theme], 3),
      };
    }
    return out;
  }, [data, theme]);
}

export const neutralAccent = (theme: "dark" | "light") => NEUTRAL[theme];
