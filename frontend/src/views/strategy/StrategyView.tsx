import { useMemo, useState } from "react";
import { LapAxis, planStints, StintBar } from "@/components/f1/StintBar";
import { Segmented } from "@/components/Segmented";
import { Term } from "@/components/Term";
import { Meter, Progress, RevealBanner, RevealToggle, Section, ViewHeader } from "@/components/ViewParts";
import { buildCall, planPhrase } from "@/lib/call-copy";
import { compoundInfo, fixed, pct } from "@/lib/format";
import { scChanceNext, useFrame, useReveal, useSafetyCarProfile, useStrategy, useTyreCurves } from "@/lib/queries";
import type { Candidate, Engine, Frame, StrategyRec } from "@/lib/types";
import { cn } from "@/lib/utils";
import { wearPicture, type WearPicture } from "@/lib/wear";
import { ENGINES, useReplay } from "@/state/store";
import { CallPanel, progressText } from "../race/CallPanel";

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export default function StrategyView() {
  const { raceId, lap, driver, engine, setEngine, playing, totalLaps } = useReplay();
  const { data: frame } = useFrame(raceId, lap);
  const ready = !playing && !!frame && frame.lap === lap;
  const q = useStrategy(raceId, lap, driver, engine, ready);
  const [reveal, setReveal] = useState(false);
  const real = useReveal(raceId, driver, lap, reveal);
  const curves = useTyreCurves(raceId, driver, lap, "xgboost", ready);
  const wear = wearPicture(curves.data);
  const sc = useSafetyCarProfile(frame?.circuit);
  const scChance = scChanceNext(sc.data, lap, totalLaps);
  const lens = ENGINES.find((e) => e.id === engine)!;

  return (
    <div className="pb-8">
      <ViewHeader
        title={driver ? `Every plan the engine weighed for ${driver} on lap ${lap}` : "Every plan the engine weighed"}
        sub="Each plan runs the rest of the race many times. Switching engine changes how the best plan is chosen, not what is shown."
      >
        <RevealToggle on={reveal} onChange={setReveal} />
      </ViewHeader>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-gantry px-4 py-3 md:px-6">
        <Segmented
          label="Strategy engine"
          value={engine}
          onChange={setEngine}
          options={ENGINES.map((e) => ({ value: e.id, label: e.label }))}
        />
        <p className="text-text-2">{lens.gist}.</p>
      </div>
      {reveal && <RevealBanner lap={lap} />}

      <div className="grid gap-0 border-b border-gantry lg:grid-cols-[minmax(20rem,26rem)_1fr]">
        <CallPanel frame={frame} compact className="lg:border-r lg:border-gantry" />
        <Why rec={q.data} frame={frame} lap={lap} wear={wear} scChance={scChance} />
      </div>

      <Plans rec={q.data} frame={frame} lap={lap} total={totalLaps} engine={engine} progress={q.progress} reveal={reveal ? real.data : undefined} revealError={reveal && real.isError} />

      <EngineComparison ready={ready} />
    </div>
  );
}

function Why({ rec, frame, lap, wear, scChance }: { rec?: StrategyRec; frame?: Frame; lap: number; wear: WearPicture | null; scChance?: number }) {
  if (!rec || !frame) {
    return (
      <div className="px-4 py-5 md:px-6">
        <h2 className="t-section mb-2">Why this call</h2>
        <p className="text-text-2">The reasons appear once the engine has made its call for this lap.</p>
      </div>
    );
  }
  const copy = buildCall(rec, lap, frame.tyres[rec.target_driver]?.[0]);
  const L = wear?.lapsLeft ?? 0;
  const stay = wear ? wear.stayCost[L] : undefined;
  const fresh = wear ? wear.fresh.cost[L] : undefined;
  const bars = wear
    ? [
        { label: `Wear if these ${compoundInfo(wear.current).many} go to the flag`, value: stay! },
        { label: `Wear on a fresh set of ${compoundInfo(wear.fresh.compound).many} to the flag`, value: fresh! },
        { label: <><Term term="pitLoss">Time lost</Term> in the pit lane</>, value: wear.pitLoss },
      ]
    : [];
  const max = Math.max(1, ...bars.map((b) => b.value));
  const changes: string[] = [];
  if (scChance != null && scChance >= 0.05 && !frame.safety_car)
    changes.push(`A safety car would cut the cost of a stop to 12.5 seconds. The chance of one in the next 10 laps is about ${pct(scChance)}.`);
  if (wear && wear.crossover && !(rec.strategy?.pit_laps ?? []).length)
    changes.push(`From wear alone, staying out starts to cost more than a stop after about ${wear.crossover} more laps.`);
  if (copy.confidence.level === 1) changes.push("The top plans are close, so a small change in pace could swap them.");

  return (
    <div className="px-4 py-5 md:px-6">
      <h2 className="t-section mb-2">Why this call</h2>
      <p className="t-voice">{voice(rec, frame, lap, wear)}</p>

      {wear && (
        <figure className="mt-5 max-w-xl">
          <figcaption className="mb-2 t-small text-text-2">
            What the engine weighed, from wear alone. It also simulates the cars around, which these bars do not show.
          </figcaption>
          <dl className="flex flex-col gap-2">
            {bars.map((b, i) => (
              <div key={i} className="grid grid-cols-[minmax(0,15rem)_1fr_4rem] items-center gap-3">
                <dt className="text-[13.5px]">{b.label}</dt>
                <dd className="h-2.5 bg-gantry/60">
                  <div className="h-full bg-text-2" style={{ width: `${(b.value / max) * 100}%` }} />
                </dd>
                <dd className="t-condensed text-right">{fixed(b.value, 1)} s</dd>
              </div>
            ))}
            {scChance != null && (
              <div className="grid grid-cols-[minmax(0,15rem)_1fr_4rem] items-center gap-3">
                <dt className="text-[13.5px]">
                  Chance of a <Term term="safetyCar">safety car</Term> in the next 10 laps
                </dt>
                <dd className="h-2.5 bg-gantry/60">
                  <div className="h-full bg-flag-yellow" style={{ width: `${Math.min(100, scChance * 100)}%` }} />
                </dd>
                <dd className="t-condensed text-right">{pct(scChance)}</dd>
              </div>
            )}
          </dl>
        </figure>
      )}

      <div className="mt-5 flex items-start gap-3">
        <Meter level={copy.confidence.level} className="mt-1" />
        <div>
          <p>
            <span className="font-semibold">{copy.confidence.label}.</span> <span className="text-text-2">{copy.confidence.sentence}</span>
          </p>
          {copy.notes.map((n) => (
            <p key={n} className="mt-2 text-text-2">
              {n}
            </p>
          ))}
          {changes.length > 0 && (
            <>
              <p className="mt-3 font-semibold">What would change it</p>
              <ul className="mt-1 list-disc space-y-1 pl-5 text-text-2">
                {changes.map((c) => (
                  <li key={c}>{c}</li>
                ))}
              </ul>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/** The strategist's explanation, written from the numbers on screen. */
function voice(rec: StrategyRec, frame: Frame, lap: number, wear: WearPicture | null) {
  const d = rec.target_driver;
  const parts: string[] = [];
  if (wear) {
    const tyres = compoundInfo(wear.current).many;
    parts.push(
      `${d}'s ${tyres} are ${wear.age} laps old and losing about ${fixed(wear.lossNow, 1)} seconds a lap to wear.`,
    );
    const L = wear.lapsLeft;
    const stay = wear.stayCost[L];
    const stop = wear.pitLoss + wear.fresh.cost[L];
    const fresh = compoundInfo(wear.fresh.compound).many;
    parts.push(
      Math.abs(stay - stop) < 2
        ? `On wear alone it is level: ${fixed(stay, 1)} seconds to the flag on these tyres, ${fixed(stop, 1)} for a stop and fresh ${fresh}.`
        : stay > stop
          ? `Kept to the flag, they would cost ${fixed(stay, 0)} seconds; stopping for ${fresh} costs ${fixed(stop, 0)} including the pit lane.`
          : `Even run to the flag they cost ${fixed(stay, 0)} seconds, less than the ${fixed(stop, 0)} a stop would take.`,
    );
  }
  const pits = rec.strategy?.pit_laps ?? [];
  const pos = frame.positions[d];
  parts.push(
    pits.length
      ? `Simulating the cars around ${d} too, the engine finds ${planPhrase(rec.strategy!, lap)} gives the best finish${pos ? ` from P${pos}` : ""}.`
      : `Simulating the cars around ${d} too, the engine finds staying out keeps the best finish${pos ? ` from P${pos}` : ""}.`,
  );
  return parts.join(" ");
}

function Plans({
  rec,
  frame,
  lap,
  total,
  engine,
  progress,
  reveal,
  revealError,
}: {
  rec?: StrategyRec;
  frame?: Frame;
  lap: number;
  total: number;
  engine: Engine;
  progress?: { phase: "loading_policy" | "preparing" | "simulating"; done: number; total: number };
  reveal?: import("@/lib/queries").Reveal;
  revealError?: boolean;
}) {
  const cands = useMemo(() => [...(rec?.candidates ?? [])].sort((a, b) => a.expected_position - b.expected_position), [rec]);
  const current = rec && frame ? frame.tyres[rec.target_driver]?.[0] : undefined;
  const from = lap + 1;
  const best = cands[0]?.expected_position ?? 0;
  const chosen = rec?.strategy?.name;
  const grid = "grid grid-cols-[1.5rem_minmax(0,1fr)_4rem] md:grid-cols-[1.5rem_minmax(11rem,15rem)_minmax(0,1fr)_4rem_4.5rem_6rem] items-center gap-x-3";

  return (
    <Section
      title="Plans, best first"
      aside={rec ? `Expected finishing position from ${rec.engine === "gametheory" ? "40" : "200"} simulated races per plan${rec.engine === "gametheory" ? " and rival reply" : ""}` : undefined}
    >
      {!rec ? (
        <div className="max-w-md">
          <Progress
            frac={progress?.phase === "simulating" && progress.total ? progress.done / progress.total : 0}
            label={`${ENGINES.find((e) => e.id === engine)?.label}: ${progressText(progress, lap).toLowerCase()}`}
          />
        </div>
      ) : (
        <div className="flex flex-col">
          <div className={cn(grid, "border-b border-gantry pb-1.5 t-small text-text-2")}>
            <span />
            <span>Plan</span>
            <LapAxis fromLap={from} toLap={total} className="hidden md:block" />
            <span className="text-right">Finish</span>
            <span className="hidden text-right md:block">vs best</span>
            <span className="hidden text-right md:block">{engine === "gametheory" ? "Rival answers" : engine === "rl" ? "Policy" : "Podium"}</span>
          </div>
          <ol>
            {cands.map((c, i) => (
              <PlanRow key={c.name} c={c} i={i} grid={grid} lap={lap} total={total} current={current} best={best} picked={c.name === chosen} engine={engine} rival={rec.rival_driver} />
            ))}
            {reveal && (
              <li className={cn(grid, "border-t border-text py-2.5")}>
                <span />
                <span className="font-semibold">What the team did</span>
                <StintBar
                  fromLap={from}
                  toLap={total}
                  hatched
                  stints={planStints(from, Math.min(total, reveal.last_lap), current, reveal.stops.map((s) => s.lap), reveal.stops.map((s) => s.compound_after))}
                  className="hidden md:flex"
                />
                <span className="t-condensed text-right font-semibold">{reveal.final_position ? `P${reveal.final_position}` : "–"}</span>
                <span className="hidden text-right t-small text-text-2 md:block">{reveal.finished ? "real finish" : `out on lap ${reveal.last_lap}`}</span>
                <span className="hidden md:block" />
              </li>
            )}
            {revealError && <li className="py-2 text-text-2">What happened could not be loaded.</li>}
          </ol>
        </div>
      )}
    </Section>
  );
}

function PlanRow({ c, i, grid, lap, total, current, best, picked, engine, rival }: {
  c: Candidate; i: number; grid: string; lap: number; total: number; current?: string; best: number; picked: boolean; engine: Engine; rival?: string;
}) {
  const diff = c.expected_position - best;
  const extra =
    engine === "gametheory"
      ? c.rival_response
        ? `${rival ?? "Rival"}: ${c.rival_response === "STAY_OUT" ? "stays out" : c.rival_response.replace(/^BOX_(NOW|LAP_(\d+))_(\w+)$/, (_m, _n, l, k) => (l ? `lap ${l}, ` : "now, ") + compoundInfo(k).many)}`
        : "–"
      : engine === "rl"
        ? pct(c.policy_prob)
        : pct(c.podium_prob);
  return (
    <li
      className={cn(grid, "relative border-t border-gantry/70 py-2.5 first:border-t-0", picked && "bg-raised/60")}
      aria-current={picked || undefined}
    >
      {picked && <span aria-hidden className="absolute inset-y-1 left-0 w-[3px] bg-drv" />}
      <span className="t-condensed text-right text-text-2">{i + 1}</span>
      <span className={cn(picked && "font-semibold")}>
        {cap(planPhrase(c, lap))}
        {picked && <span className="ml-2 t-small text-text-2">the call</span>}
      </span>
      <StintBar fromLap={lap + 1} toLap={total} stints={planStints(lap + 1, total, current, c.pit_laps, c.compounds)} className="hidden md:flex" />
      <span className="t-condensed text-right font-semibold">P{fixed(c.expected_position, 1)}</span>
      <span className="t-condensed hidden text-right text-text-2 md:block">{i === 0 ? "best" : `−${fixed(diff, diff < 0.1 ? 2 : 1)}`}</span>
      <span className="hidden truncate text-right text-text-2 md:block">{extra}</span>
    </li>
  );
}

/** How the three engines call the same moment. They run one after another so
 *  the server is not asked for three heavy simulations at once. */
function EngineComparison({ ready }: { ready: boolean }) {
  const { raceId, lap, driver, engine } = useReplay();
  const order: Engine[] = [engine, ...ENGINES.map((e) => e.id).filter((e) => e !== engine)];
  const q0 = useStrategy(raceId, lap, driver, order[0], ready);
  const q1 = useStrategy(raceId, lap, driver, order[1], ready && !q0.isFetching && (q0.isSuccess || q0.isError));
  const q2 = useStrategy(raceId, lap, driver, order[2], ready && !q1.isFetching && (q1.isSuccess || q1.isError));
  const byEngine = { [order[0]]: q0, [order[1]]: q1, [order[2]]: q2 } as Record<Engine, typeof q0>;
  const { data: frame } = useFrame(raceId, lap);

  return (
    <Section title="How the three engines see it right now" aside="Same lap, same driver, three ways of choosing">
      <div className="grid gap-px overflow-hidden rounded-[3px] border border-gantry bg-gantry md:grid-cols-3">
        {ENGINES.map((e) => {
          const q = byEngine[e.id];
          const copy = q.data && frame ? buildCall(q.data, lap, frame.tyres[q.data.target_driver]?.[0]) : null;
          return (
            <div key={e.id} className={cn("flex flex-col gap-2 bg-tarmac p-4", e.id === engine && "bg-pitwall")}>
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="font-semibold">{e.label}</h3>
                {e.id === engine && <span className="t-small text-text-2">the lens you are using</span>}
              </div>
              {copy && q.data ? (
                <>
                  <p className="font-serif text-[19px] leading-snug" style={{ fontVariationSettings: '"opsz" 20' }}>
                    {copy.headline}
                  </p>
                  <p className="text-text-2">
                    Expected P{fixed(q.data.expected_position, 1)}, {copy.chance.label} {pct(copy.chance.value)}.
                  </p>
                  <p className="flex items-center gap-2 t-small text-text-2">
                    <Meter level={copy.confidence.level} /> {copy.confidence.label}
                  </p>
                </>
              ) : q.isError ? (
                <p className="text-text-2">No answer: {(q.error as Error).message}</p>
              ) : q.isFetching ? (
                <Progress
                  frac={q.progress?.phase === "simulating" && q.progress.total ? q.progress.done / q.progress.total : 0}
                  label={progressText(q.progress, lap)}
                />
              ) : (
                <p className="text-text-2">{ready ? "Waiting for the engine before it." : "Pause the replay to compare the engines."}</p>
              )}
            </div>
          );
        })}
      </div>
    </Section>
  );
}
