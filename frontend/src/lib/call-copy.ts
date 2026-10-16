import { compoundInfo, fixed } from "./format";
import { CALL_SIMS } from "./queries";
import type { Candidate, Compound, StrategyRec } from "./types";

const many = (c: Compound | undefined) => compoundInfo(c).many;
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** "boxing now for hards", "staying out", "two stops, lap 21 then lap 39" */
export function planPhrase(c: Pick<Candidate, "pit_laps" | "compounds">, lap: number) {
  const pits = c.pit_laps ?? [];
  if (!pits.length) return "staying out";
  if (pits.length > 1)
    return `two stops, lap ${pits[0]} for ${many(c.compounds[0])} then lap ${pits[1]} for ${many(c.compounds[1])}`;
  return pits[0] - lap <= 1 ? `boxing now for ${many(c.compounds[0])}` : `boxing on lap ${pits[0]} for ${many(c.compounds[0])}`;
}

export interface Confidence {
  level: 1 | 2 | 3;
  label: "Close call" | "Leaning" | "Clear call";
  sentence: string;
}

export interface CallCopy {
  headline: string;
  detail: string;
  expectedPosition: number;
  /** The plan against the alternative, in results per 100 simulated races. */
  vs: { label: string; value: number | null };
  chance: { label: string; value: number | undefined };
  confidence: Confidence;
  /** Caveats from the server when the call rests on weak signal. */
  notes: string[];
}

/** Which result matters for a driver expected around `pos`. The simulator
 *  measures finishing positions, not race time, so plans are compared on these. */
function stake(pos: number) {
  if (pos <= 2.5) return { key: "win_prob" as const, noun: "wins", chance: "chance of winning" };
  if (pos <= 4.5) return { key: "podium_prob" as const, noun: "podiums", chance: "chance of a podium" };
  return { key: "points_prob" as const, noun: "points finishes", chance: "chance of points" };
}

const isStay = (c: Pick<Candidate, "pit_laps">) => !(c.pit_laps ?? []).length;

function chosenCandidate(rec: StrategyRec): Candidate | undefined {
  const name = rec.strategy?.name;
  return rec.candidates?.find((c) => c.name === name);
}

function confidenceFor(rec: StrategyRec, lap: number): Confidence {
  const sorted = [...(rec.candidates ?? [])].sort((a, b) => a.expected_position - b.expected_position);
  if (rec.engine === "rl") {
    const p = rec.confidence ?? 0;
    const best = sorted[0];
    const chosen = chosenCandidate(rec);
    const agree = best && chosen && best.name === chosen.name;
    const level: Confidence["level"] = p >= 0.7 ? 3 : p >= 0.45 ? 2 : 1;
    return {
      level,
      label: (["Close call", "Leaning", "Clear call"] as const)[level - 1],
      sentence:
        `The policy gives this choice ${Math.round(p * 100)}%. ` +
        (agree || !best
          ? "Simulating its options agrees it is the best of them."
          : `Simulating its options ranks ${planPhrase(best, lap)} higher.`),
    };
  }
  const [a, b] = sorted;
  if (!a || !b) return { level: 1, label: "Close call", sentence: "Only one plan was simulated." };
  // The server compares plans race by race on shared random draws and says when the gap is within noise.
  if (rec.coin_flip) {
    const d = rec.vs_stay_out ?? rec.vs_runner_up;
    const against = rec.vs_stay_out ? "staying out" : planPhrase(b, lap);
    return {
      level: 1,
      label: "Close call",
      sentence: d
        ? `This is a coin flip against ${against}: the simulated difference, ${fixed(Math.abs(d.mean_diff), 2)} places, is within the noise of ${d.n} simulated races.`
        : "The simulated difference is within the noise.",
    };
  }
  // Game theory spends sims // 5 per (plan, rival reply) pair: see backend/main.py.
  const n = rec.engine === "gametheory" ? Math.max(20, CALL_SIMS / 5) : CALL_SIMS;
  const diff = b.expected_position - a.expected_position;
  const se = Math.sqrt(((a.position_std ?? 1) ** 2 + (b.position_std ?? 1) ** 2) / n) || 1;
  const z = diff / se;
  const places = `${fixed(diff, diff < 0.1 ? 2 : 1)} ${diff === 1 ? "place" : "places"}`;
  if (z >= 3 && diff >= 0.25)
    return { level: 3, label: "Clear call", sentence: `The next-best plan, ${planPhrase(b, lap)}, finishes about ${places} worse.` };
  if (z >= 1.5)
    return { level: 2, label: "Leaning", sentence: `${cap(planPhrase(b, lap))} is close behind, about ${places} worse.` };
  return { level: 1, label: "Close call", sentence: `${cap(planPhrase(b, lap))} is within ${places}. Either would do.` };
}

/** The radio message: what to do, in the words an engineer would use. */
export function buildCall(rec: StrategyRec, lap: number, currentCompound?: Compound): CallCopy {
  const chosen = chosenCandidate(rec);
  const plan = chosen ?? { pit_laps: rec.strategy?.pit_laps ?? [], compounds: rec.strategy?.compounds ?? [] };
  const pits = plan.pit_laps ?? [];
  const stay = rec.candidates?.find(isStay);
  const bestStop = [...(rec.candidates ?? [])].filter((c) => !isStay(c)).sort((x, y) => x.expected_position - y.expected_position)[0];

  let headline: string;
  if (!pits.length) {
    headline = currentCompound ? `Stay out. These ${many(currentCompound)} can make the flag.` : "Stay out to the flag.";
  } else {
    const first = pits[0] - lap <= 1 ? `Box this lap. ${cap(many(plan.compounds[0]))}.` : `Stay out for now. Box on lap ${pits[0]} for ${many(plan.compounds[0])}.`;
    headline = pits.length > 1 ? `${first} Then lap ${pits[1]} for ${many(plan.compounds[1])}.` : first;
  }

  const pos = rec.expected_position;
  const where = `Expect to finish around P${Math.max(1, Math.round(pos))}`;
  const st = stake(pos);
  const per100 = (c?: Candidate) => (c?.[st.key] != null ? Math.round((c[st.key] as number) * 100) : null);
  const mine = per100(chosen ?? undefined) ?? (rec[st.key] != null ? Math.round(rec[st.key]! * 100) : null);
  let detail: string;
  let vs: CallCopy["vs"];
  if (pits.length) {
    const other = per100(stay);
    vs = { label: `${st.noun} in 100 vs staying out`, value: mine != null && other != null ? mine - other : null };
    detail =
      mine != null && other != null
        ? `${where}. ${cap(st.noun)} in ${mine} of 100 simulated races; staying out, ${other}.`
        : `${where}.`;
  } else {
    const other = per100(bestStop);
    vs = { label: `${st.noun} in 100 vs the best stop`, value: mine != null && other != null ? mine - other : null };
    detail =
      bestStop && mine != null && other != null
        ? `${where}. ${cap(st.noun)} in ${mine} of 100 simulated races; ${planPhrase(bestStop, lap)}, ${other}.`
        : `${where}.`;
  }

  const chance = { label: st.chance, value: rec[st.key] };

  return { headline, detail, expectedPosition: pos, vs, chance, confidence: confidenceFor(rec, lap), notes: rec.signal_notes ?? [] };
}
