import type { Compound } from "./types";

const COMPOUND_NAMES: Record<string, { one: string; many: string; letter: string }> = {
  SOFT: { one: "Soft", many: "softs", letter: "S" },
  MEDIUM: { one: "Medium", many: "mediums", letter: "M" },
  HARD: { one: "Hard", many: "hards", letter: "H" },
  INTERMEDIATE: { one: "Intermediate", many: "intermediates", letter: "I" },
  WET: { one: "Wet", many: "wets", letter: "W" },
};

export const compoundInfo = (c: Compound | null | undefined) =>
  COMPOUND_NAMES[String(c ?? "").toUpperCase()] ?? { one: "Unknown", many: "unknown tyres", letter: "?" };

export const fixed = (v: number | null | undefined, digits = 1) =>
  v == null || Number.isNaN(v) ? "–" : v.toFixed(digits);

export const signed = (v: number | null | undefined, digits = 1) =>
  v == null || Number.isNaN(v) ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits)}`;

export const pct = (p: number | null | undefined) => (p == null ? "–" : `${Math.round(p * 100)}%`);

/** 92.381 -> "1:32.381" */
export function lapTime(s: number | null | undefined) {
  if (s == null || !Number.isFinite(s)) return "–";
  const m = Math.floor(s / 60);
  const rest = s - m * 60;
  return `${m}:${rest.toFixed(3).padStart(6, "0")}`;
}

/** "Race control" messages arrive in caps; show them in sentence case. */
export function sentenceCase(s: string) {
  const lower = s.toLowerCase();
  return lower.charAt(0).toUpperCase() + lower.slice(1);
}

export const ordinalPos = (p: number) => `P${p}`;
