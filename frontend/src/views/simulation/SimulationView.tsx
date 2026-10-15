import { useQueryClient } from "@tanstack/react-query";
import { AxisBottom } from "@visx/axis";
import { scaleLinear } from "d3-scale";
import { Shuffle } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { Segmented } from "@/components/Segmented";
import { Term } from "@/components/Term";
import { Progress, Section, ViewHeader } from "@/components/ViewParts";
import { planPhrase } from "@/lib/call-copy";
import { fixed, pct } from "@/lib/format";
import { strategyKey, useFrame, useSimulation, type SimPlan, type SimResult } from "@/lib/queries";
import type { StrategyRec } from "@/lib/types";
import { useWidth } from "@/lib/use-width";
import { cn } from "@/lib/utils";
import { ENGINES, useReplay } from "@/state/store";

const COUNTS = [500, 1000, 2000, 5000] as const;
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export default function SimulationView() {
  const { raceId, lap, driver, playing } = useReplay();
  const { data: frame } = useFrame(raceId, lap);
  const [sims, setSims] = useState<number>(1000);
  const [seed, setSeed] = useState(42);
  const [seedText, setSeedText] = useState("42");
  const ready = !playing && !!frame && frame.lap === lap;
  const sim = useSimulation(raceId, lap, driver, sims, seed, ready);
  const data: SimResult | undefined = sim.data ?? sim.partial;
  const running = sim.isFetching;

  const applySeed = (v: number) => {
    setSeed(v);
    setSeedText(String(v));
  };

  return (
    <div className="pb-8">
      <ViewHeader
        title={driver ? `Where ${driver} could finish from lap ${lap}` : "Where the driver could finish"}
        sub={
          <>
            Every plan is run to the flag many times with random safety cars, pace and rival stops: a{" "}
            <Term term="monteCarlo">Monte Carlo simulation</Term>. The shape shows the risk, not just the average.
          </>
        }
      />
      <div className="flex flex-wrap items-end gap-x-5 gap-y-3 border-b border-gantry px-4 py-3 md:px-6">
        <label className="flex flex-col gap-1">
          <span className="t-small text-text-2">Simulations per plan</span>
          <Segmented
            label="Simulations per plan"
            value={String(sims)}
            onChange={(v) => setSims(Number(v))}
            options={COUNTS.map((c) => ({ value: String(c), label: c.toLocaleString("en-GB") }))}
          />
        </label>
        <form
          className="flex items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            const v = Number(seedText);
            if (Number.isInteger(v) && v >= 0) applySeed(v);
            else setSeedText(String(seed));
          }}
        >
          <label className="flex flex-col gap-1">
            <span className="t-small text-text-2">Random seed</span>
            <input
              inputMode="numeric"
              value={seedText}
              onChange={(e) => setSeedText(e.target.value.replace(/[^0-9]/g, ""))}
              onBlur={(e) => e.currentTarget.form?.requestSubmit()}
              className="t-condensed h-8 w-24 rounded-[6px] border border-edge/60 bg-transparent px-2 text-[14px]"
            />
          </label>
          <button
            type="button"
            onClick={() => applySeed(Math.floor(Math.random() * 100000))}
            className="inline-flex h-8 items-center gap-1.5 rounded-[6px] border border-edge/60 px-2.5 hover:bg-raised"
          >
            <Shuffle className="size-4" /> New seed
          </button>
        </form>
        <button
          type="button"
          disabled={running || !ready}
          onClick={() => (sim.data ? applySeed(Math.floor(Math.random() * 100000)) : sim.refetch())}
          className="h-8 rounded-[6px] bg-primary px-3.5 font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
        >
          {running
            ? `Running ${sims.toLocaleString("en-GB")} simulations`
            : sim.data
              ? `Run ${sims.toLocaleString("en-GB")} with a new seed`
              : `Run ${sims.toLocaleString("en-GB")} simulations`}
        </button>
        <p className="t-small text-text-2 md:ml-auto">
          Seed {seed}, batches of 100. The same seed gives the same results.
        </p>
      </div>

      {!ready && !data ? (
        <p className="px-4 py-8 text-text-2 md:px-6">Pause the replay to simulate from this lap.</p>
      ) : sim.isError && !data ? (
        <div className="px-4 py-8 md:px-6">
          <p className="font-semibold">The simulation stopped.</p>
          <p className="text-text-2">{(sim.error as Error).message}</p>
        </div>
      ) : (
        <>
          <div className="border-b border-gantry px-4 py-3 md:px-6">
            <Progress
              frac={data ? data.done / data.total : 0}
              label={
                data
                  ? `${data.done.toLocaleString("en-GB")} of ${data.total.toLocaleString("en-GB")} simulations per plan${running ? ", filling in as batches finish" : ""}`
                  : "Preparing the pace model and the first batch"
              }
            />
          </div>
          {data && <Results data={data} lap={lap} />}
        </>
      )}
    </div>
  );
}

function useEnginePicks(lap: number) {
  const qc = useQueryClient();
  const { raceId, driver } = useReplay();
  const out: Record<string, string[]> = {};
  for (const e of ENGINES) {
    const rec = qc.getQueryData<StrategyRec>(strategyKey(raceId, lap, driver ?? "", e.id));
    const name = rec?.strategy?.name;
    if (name) (out[name] ??= []).push(e.label);
  }
  return out;
}

function Results({ data, lap }: { data: SimResult; lap: number }) {
  // Keep the first batch's order while batches arrive, so rows do not jump.
  const order = useRef<string[] | null>(null);
  if (!order.current || order.current.length !== data.plans.length) {
    order.current = [...data.plans].sort((a, b) => a.expected_position - b.expected_position).map((p) => p.name);
  }
  const plans = order.current.map((n) => data.plans.find((p) => p.name === n)!).filter(Boolean);
  const best = [...data.plans].sort((a, b) => a.expected_position - b.expected_position)[0];
  const stay = data.plans.find((p) => !p.pit_laps.length);
  const picks = useEnginePicks(lap);
  const maxP = Math.max(0.01, ...data.plans.flatMap((p) => Object.values(p.counts).map((c) => c / Math.max(1, p.n))));

  return (
    <>
      <Section title="Finishing position, plan by plan" aside={`Bars share one scale: taller means more of the ${data.done.toLocaleString("en-GB")} races finished there`}>
        <p className="mb-4 max-w-[70ch]">
          {cap(planPhrase(best, lap))} finishes on the podium in {pct(best.podium_prob)} of simulated races
          {stay && stay.name !== best.name && <>; staying out does in {pct(stay.podium_prob)}</>}.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[44rem] border-collapse">
            <caption className="sr-only">
              Chance of each finishing position for every plan, with win, second and third place probabilities.
            </caption>
            <thead>
              <tr className="t-small text-text-2">
                <th scope="col" className="w-[15rem] pb-1 text-left font-medium">Plan</th>
                <th scope="col" className="pb-1 text-left font-medium">
                  <PosAxis n={data.n_cars} />
                </th>
                <th scope="col" className="w-16 pb-1 text-right font-medium">Average</th>
                <th scope="col" className="w-14 pb-1 text-right font-medium">Win</th>
                <th scope="col" className="w-14 pb-1 text-right font-medium">P2</th>
                <th scope="col" className="w-14 pb-1 text-right font-medium">P3</th>
              </tr>
            </thead>
            <tbody>
              {plans.map((p) => (
                <Ridge key={p.name} p={p} lap={lap} nCars={data.n_cars} maxP={maxP} best={p.name === best.name} picks={picks[p.name]} />
              ))}
            </tbody>
          </table>
        </div>
      </Section>
      <Section title="Gap to the winner at the flag" aside="Best plan against staying out. Zero means the driver won.">
        <TimeChart data={data} best={best} stay={stay} lap={lap} />
      </Section>
    </>
  );
}

function PosAxis({ n }: { n: number }) {
  const ticks = [1, 5, 10, 15, 20].filter((t) => t <= n);
  return (
    <div className="relative h-4">
      {ticks.map((t) => (
        <span key={t} className="t-condensed absolute -translate-x-1/2" style={{ left: `${((t - 0.5) / n) * 100}%` }}>
          P{t}
        </span>
      ))}
    </div>
  );
}

function Ridge({ p, lap, nCars, maxP, best, picks }: { p: SimPlan; lap: number; nCars: number; maxP: number; best: boolean; picks?: string[] }) {
  const H = 34;
  return (
    <tr className={cn("border-t border-gantry/70", best && "bg-raised/50")}>
      <th scope="row" className="py-2 pr-3 text-left align-bottom font-normal">
        <span className={cn(best && "font-semibold")}>{cap(planPhrase(p, lap))}</span>
        {picks && <span className="block t-small text-text-2">Called by {picks.join(" and ")}</span>}
      </th>
      <td className="py-2 align-bottom">
        <svg viewBox={`0 0 ${nCars * 10} ${H}`} preserveAspectRatio="none" className="block h-[34px] w-full" aria-hidden>
          <line x1="0" x2={nCars * 10} y1={H - 0.5} y2={H - 0.5} stroke="var(--gantry)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
          {Array.from({ length: nCars }, (_, i) => {
            const prob = (p.counts[String(i + 1)] ?? 0) / Math.max(1, p.n);
            return (
              <rect
                key={i}
                x={i * 10 + 1}
                y={0}
                width={8}
                height={H}
                className="origin-bottom transition-transform duration-300 ease-out [transform-box:fill-box] motion-reduce:transition-none"
                style={{ transform: `scaleY(${prob / maxP})` }}
                fill={best ? "var(--drv)" : "var(--text-2)"}
                fillOpacity={best ? 1 : 0.55}
              />
            );
          })}
        </svg>
      </td>
      <td className="t-condensed py-2 text-right align-bottom font-semibold">P{fixed(p.expected_position, 1)}</td>
      <td className="t-condensed py-2 text-right align-bottom">{pct(p.win_prob)}</td>
      <td className="t-condensed py-2 text-right align-bottom">{pct(p.p2_prob)}</td>
      <td className="t-condensed py-2 text-right align-bottom">{pct(p.p3_prob)}</td>
    </tr>
  );
}

function TimeChart({ data, best, stay, lap }: { data: SimResult; best: SimPlan; stay?: SimPlan; lap: number }) {
  const [box, measured] = useWidth<HTMLElement>(760);
  const W = Math.min(900, measured);
  const H = 180;
  const M = { l: 8, r: 8, t: 10, b: 30 };
  // The simulator tracks each car's gap to the leader, not absolute race time.
  const edges = data.gap_edges.map((e) => Math.max(0, e));
  const series = useMemo(
    () => [best, ...(stay && stay.name !== best.name ? [stay] : [])].map((p) => ({ p, share: p.gap_counts.map((c) => c / Math.max(1, p.n)) })),
    [best, stay],
  );
  const x = scaleLinear().domain([edges[0], edges[edges.length - 1]]).range([M.l, W - M.r]);
  const yMax = Math.max(0.01, ...series.flatMap((s) => s.share));
  const y = scaleLinear().domain([0, yMax]).range([H - M.b, M.t]);
  const step = (share: number[]) =>
    share.map((v, i) => `${i ? "L" : "M"}${x(edges[i])} ${y(v)}H${x(edges[i + 1])}`).join("") ;
  const both = [best, stay].filter(Boolean) as SimPlan[];
  const winsMostly = both.every((p) => p.gap_median < 0.5);

  return (
    <figure ref={box}>
      <p className="mb-3 max-w-[70ch]">
        {winsMostly
          ? `In most simulated races ${data.driver} wins with either plan, so the typical gap to the winner is zero; the tail shows the races lost.`
          : `Typical gap to the winner: ${fixed(best.gap_median, 1)} seconds with ${planPhrase(best, lap)}${stay && stay.name !== best.name ? `, ${fixed(stay.gap_median, 1)} staying out` : ""}.`}
      </p>
      <svg width={W} height={H} className="block" role="img" aria-label="Distribution of the gap to the winner at the flag, best plan against staying out">
        {series.map((s, i) => (
          <path
            key={s.p.name}
            d={step(s.share)}
            fill="none"
            stroke={i === 0 ? "var(--drv)" : "var(--text-2)"}
            strokeWidth={i === 0 ? 2 : 1.5}
            strokeDasharray={i === 0 ? undefined : "4 3"}
          />
        ))}
        <AxisBottom
          top={H - M.b}
          scale={x}
          numTicks={W < 480 ? 4 : 7}
          stroke="var(--gantry)"
          tickStroke="var(--gantry)"
          tickFormat={(v) => `${Number(v).toFixed(0)} s`}
          tickLabelProps={() => ({ fill: "var(--text-2)", fontSize: 11.5, textAnchor: "middle", fontFamily: "inherit" })}
        />
      </svg>
      <figcaption className="mt-2 flex flex-wrap gap-x-5 gap-y-1 t-small text-text-2">
        <span className="flex items-center gap-2">
          <span className="h-0.5 w-5 bg-drv" /> {cap(planPhrase(best, lap))}
        </span>
        {stay && stay.name !== best.name && (
          <span className="flex items-center gap-2">
            <span className="h-0 w-5 border-t-[1.5px] border-dashed border-text-2" /> Staying out
          </span>
        )}
        <span>Seconds behind the winner when the flag falls.</span>
      </figcaption>
    </figure>
  );
}
