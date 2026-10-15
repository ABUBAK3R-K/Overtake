// Stay out or stop, from tyre wear alone. Shared by the Strategy view ("what
// the engine weighed") and the Tyre view (crossover chart, "laps of useful
// life left"), so the two never disagree. The engines simulate much more
// (traffic, safety cars, the cars around); this is the wear arithmetic only.
import type { CurvePoint, TyreCurves } from "./queries";

const DRY = ["SOFT", "MEDIUM", "HARD"] as const;

const lossAt = (curve: CurvePoint[], age: number) =>
  curve[Math.min(curve.length - 1, Math.max(0, Math.round(age)))]?.loss ?? 0;

export interface WearPicture {
  current: string;
  age: number;
  lapsLeft: number;
  pitLoss: number;
  /** seconds lost to wear on the current set, laps 1..h from now */
  stayCost: number[];
  /** best fresh dry compound to the flag, and its cumulative wear */
  fresh: { compound: string; cost: number[] };
  /** first h at which staying out has cost more than stopping now; null if never before the flag */
  crossover: number | null;
  lossNow: number;
}

export function wearPicture(c: TyreCurves | undefined): WearPicture | null {
  if (!c || !c.compound || c.age == null) return null;
  const current = c.compound.toUpperCase();
  const curve = c.curves[current as (typeof DRY)[number]];
  if (!curve) return null; // intermediates and wets are not modelled
  const L = c.laps_left;
  const pitLoss = c.safety_car ? c.pit_loss_safety_car_s : c.pit_loss_s;
  const cumulative = (cv: CurvePoint[], startAge: number) => {
    const out: number[] = [0];
    for (let h = 1; h <= L; h++) out.push(out[h - 1] + lossAt(cv, startAge + h));
    return out;
  };
  const stayCost = cumulative(curve, c.age);
  const fresh = DRY.map((k) => ({ compound: k as string, cost: cumulative(c.curves[k], 0) })).sort(
    (a, b) => a.cost[L] - b.cost[L],
  )[0];
  let crossover: number | null = null;
  for (let h = 1; h <= L; h++) {
    if (stayCost[h] > pitLoss + fresh.cost[h]) {
      crossover = h;
      break;
    }
  }
  return { current, age: c.age, lapsLeft: L, pitLoss, stayCost, fresh, crossover, lossNow: lossAt(curve, c.age) };
}
