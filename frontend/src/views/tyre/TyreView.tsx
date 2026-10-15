import { AxisBottom, AxisLeft } from "@visx/axis";
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { useState } from "react";
import { Segmented } from "@/components/Segmented";
import { Term } from "@/components/Term";
import { RevealBanner, RevealToggle, Section, ViewHeader } from "@/components/ViewParts";
import { compoundInfo, fixed, pct } from "@/lib/format";
import { useEvalModels, useReveal, useTyreCurves, useTyreShap, type CurvePoint, type TyreCurves } from "@/lib/queries";
import { useWidth } from "@/lib/use-width";
import { wearPicture, type WearPicture } from "@/lib/wear";
import { useReplay } from "@/state/store";

const INK: Record<string, string> = { SOFT: "var(--soft-ink)", MEDIUM: "var(--medium-ink)", HARD: "var(--hard-ink)" };
const DRY = ["SOFT", "MEDIUM", "HARD"] as const;
const axisLabel = () => ({ fill: "var(--text-2)", fontSize: 11.5, fontFamily: "inherit" });

export default function TyreView() {
  const { raceId, lap, driver } = useReplay();
  const [model, setModel] = useState<"xgboost" | "bayes">("xgboost");
  const [reveal, setReveal] = useState(false);
  const curves = useTyreCurves(raceId, driver, lap, model);
  const wear = wearPicture(curves.data);
  const real = useReveal(raceId, driver, lap, reveal);
  const nextRealStop = reveal ? real.data?.stops[0]?.lap : undefined;
  const c = curves.data;
  const wet = c?.compound && !DRY.includes(c.compound.toUpperCase() as (typeof DRY)[number]);

  const title = !c
    ? "Tyre wear"
    : wet
      ? `${driver} is on ${compoundInfo(c.compound).many}, which the wear model does not cover`
      : !wear
        ? "Tyre wear"
        : wear.crossover == null
          ? `These ${compoundInfo(wear.current).many} can make the flag: staying out never costs more than a stop.`
          : `About ${wear.crossover} ${wear.crossover === 1 ? "lap" : "laps"} of useful life left in these ${compoundInfo(wear.current).many}.`;

  return (
    <div className="pb-8">
      <ViewHeader
        title={title}
        sub={
          c && wear
            ? `${driver}'s ${compoundInfo(wear.current).many} are ${wear.age} laps old at ${c.circuit}, losing ${fixed(wear.lossNow, 2)} seconds a lap to wear. Useful life ends when the time lost, compared with a fresh set, has cost more than a stop.`
            : "How much time the tyres are losing as they wear, and when a fresh set pays for its stop."
        }
      >
        <RevealToggle on={reveal} onChange={setReveal} />
      </ViewHeader>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-gantry px-4 py-3 md:px-6">
        <Segmented
          label="Wear model"
          value={model}
          onChange={setModel}
          options={[
            { value: "xgboost", label: "Single estimate", hint: "XGBoost: one line per compound" },
            { value: "bayes", label: "With a range", hint: "Bayesian model: a line and a 90% range" },
          ]}
        />
        <p className="text-text-2">
          {model === "xgboost"
            ? "XGBoost gives one estimate per tyre age, with no range."
            : "The Bayesian model gives a 90% range around its estimate."}
        </p>
      </div>
      {reveal && <RevealBanner lap={lap} />}

      {curves.isError ? (
        <p className="px-4 py-8 text-text-2 md:px-6">The wear curves did not load: {(curves.error as Error).message}</p>
      ) : (
        <>
          <div className="grid border-b border-gantry xl:grid-cols-2">
            <Section title={<><Term term="degradation">Wear</Term> by tyre age</>} aside="Seconds a lap slower than the same tyre when fresh" className="border-b-0 xl:border-r">
              {c ? <WearChart c={c} /> : <ChartSkeleton />}
              {model === "bayes" && <BayesNote circuitSeen={c?.circuit_in_training} />}
            </Section>
            <Section title="Stay out or stop now" aside="Time lost to wear from now, plus the stop" className="border-b-0">
              {wear ? <CrossoverChart w={wear} realStop={nextRealStop} lap={lap} /> : wet ? <p className="text-text-2">Intermediates and wets are not modelled.</p> : <ChartSkeleton />}
            </Section>
          </div>
          <Shap />
        </>
      )}
    </div>
  );
}

function ChartSkeleton() {
  return <div aria-hidden className="h-[260px] animate-pulse rounded-[3px] bg-raised/50" />;
}

function WearChart({ c }: { c: TyreCurves }) {
  const [box, W] = useWidth<HTMLElement>();
  const H = Math.round(Math.min(300, Math.max(210, W * 0.48)));
  const M = { l: 44, r: 12, t: 12, b: 34 };
  const maxAge = c.curves.SOFT.length - 1;
  const yMax = Math.max(0.5, ...DRY.flatMap((k) => c.curves[k].map((p) => p.hi ?? p.loss))) * 1.05;
  const x = scaleLinear().domain([0, maxAge]).range([M.l, W - M.r]);
  const y = scaleLinear().domain([0, yMax]).range([H - M.b, M.t]).nice();
  const path = line<CurvePoint>()
    .x((p) => x(p.age))
    .y((p) => y(p.loss));
  const band = (pts: CurvePoint[]) =>
    `M${pts.map((p) => `${x(p.age)} ${y(p.hi ?? p.loss)}`).join("L")}L${[...pts].reverse().map((p) => `${x(p.age)} ${y(p.lo ?? p.loss)}`).join("L")}Z`;
  const now = c.compound && c.age != null ? c.curves[c.compound.toUpperCase() as (typeof DRY)[number]]?.[c.age] : undefined;

  return (
    <figure ref={box}>
      <svg width={W} height={H} className="block" role="img" aria-label={summary(c)}>
        {DRY.map((k) =>
          c.curves[k][0]?.lo != null ? <path key={`b${k}`} d={band(c.curves[k])} fill={INK[k]} fillOpacity={0.16} /> : null,
        )}
        {DRY.map((k) => (
          <path key={`${k}-${c.model}`} d={path(c.curves[k]) ?? ""} pathLength={1} fill="none" stroke={INK[k]} strokeWidth={2} className="draw-once" />
        ))}
        {now && c.age != null && (
          <g>
            <line x1={x(c.age)} x2={x(c.age)} y1={y(now.loss)} y2={H - M.b} stroke="var(--edge)" strokeDasharray="2 3" />
            <circle cx={x(c.age)} cy={y(now.loss)} r={5.5} fill="var(--drv)" stroke="var(--tarmac)" strokeWidth={2} />
            <text x={x(c.age) + 10} y={y(now.loss) - 14} className="fill-text text-[12.5px] font-semibold" stroke="var(--tarmac)" strokeWidth={4} paintOrder="stroke">
              Now, {c.age} laps
            </text>
          </g>
        )}
        <AxisLeft left={M.l} scale={y} numTicks={5} stroke="var(--gantry)" tickStroke="var(--gantry)" tickFormat={(v) => `${Number(v).toFixed(1)} s`} tickLabelProps={() => ({ ...axisLabel(), textAnchor: "end", dx: -4, dy: 4 })} />
        <AxisBottom top={H - M.b} scale={x} numTicks={W < 480 ? 4 : 6} stroke="var(--gantry)" tickStroke="var(--gantry)" tickLabelProps={() => ({ ...axisLabel(), textAnchor: "middle" })} />
        <text x={W - M.r} y={H - 4} textAnchor="end" className="fill-text-2 text-[11.5px]">
          Tyre age, laps
        </text>
      </svg>
      <Similar c={c} />
      <figcaption className="mt-2 flex flex-wrap gap-x-4 t-small text-text-2">
        {DRY.map((k) => (
          <span key={k} className="flex items-center gap-1.5">
            <span className="h-0.5 w-4" style={{ background: INK[k] }} /> {compoundInfo(k).one}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

/** Say it when the compounds barely differ, so near-identical lines are not a puzzle. */
function Similar({ c }: { c: TyreCurves }) {
  const at = DRY.map((k) => c.curves[k][20]?.loss ?? 0);
  const spread = (Math.max(...at) - Math.min(...at)) / Math.max(0.01, Math.max(...at));
  if (spread >= 0.12) return null;
  return (
    <p className="mt-2 t-small text-text">
      At {c.circuit} this model finds almost no difference between compounds: at 20 laps old they are within{" "}
      {fixed(Math.max(...at) - Math.min(...at), 2)} seconds a lap of each other.
    </p>
  );
}

function summary(c: TyreCurves) {
  return DRY.map((k) => `${compoundInfo(k).one}: ${fixed(c.curves[k][10]?.loss, 2)} s a lap at 10 laps old, ${fixed(c.curves[k][25]?.loss, 2)} at 25`).join(". ");
}

function BayesNote({ circuitSeen }: { circuitSeen?: boolean | null }) {
  const { data } = useEvalModels();
  const cov = data?.tyre?.bayes_interval_coverage_90;
  if (!cov) return null;
  return (
    <p className="mt-3 max-w-[64ch] t-small text-text-2">
      How far to trust the range: on races it never trained on, these 90% ranges held the real average {pct(cov.all)} of the
      time; {pct(cov.unseen_circuit)} on new circuits but only {pct(cov.seen_circuit)} on circuits it had seen
      {circuitSeen ? ", which includes this one" : ""}. Treat it as too narrow.
    </p>
  );
}

function CrossoverChart({ w, realStop, lap }: { w: WearPicture; realStop?: number; lap: number }) {
  const [box, W] = useWidth<HTMLElement>();
  const H = Math.round(Math.min(300, Math.max(210, W * 0.48)));
  const M = { l: 44, r: 12, t: 12, b: 34 };
  const L = w.lapsLeft;
  const stay = w.stayCost.map((v, h) => ({ h, v }));
  const stop = w.fresh.cost.map((v, h) => ({ h, v: v + w.pitLoss }));
  const yMax = Math.max(...stay.map((p) => p.v), ...stop.map((p) => p.v)) * 1.05 || 1;
  const x = scaleLinear().domain([0, Math.max(1, L)]).range([M.l, W - M.r]);
  const y = scaleLinear().domain([0, yMax]).range([H - M.b, M.t]).nice();
  const path = line<{ h: number; v: number }>()
    .x((p) => x(p.h))
    .y((p) => y(p.v));
  const realH = realStop != null ? realStop - lap : undefined;

  return (
    <figure ref={box}>
      <svg
        width={W}
        height={H}
        className="block"
        role="img"
        aria-label={`Staying out costs ${fixed(w.stayCost[L], 0)} seconds to the flag; stopping now for ${compoundInfo(w.fresh.compound).many} costs ${fixed(stop[L].v, 0)} including the pit lane.`}
      >
        <path d={path(stay) ?? ""} pathLength={1} fill="none" stroke={INK[w.current] ?? "var(--text)"} strokeWidth={2} className="draw-once" />
        <path d={path(stop) ?? ""} pathLength={1} fill="none" stroke="var(--text)" strokeWidth={1.75} strokeDasharray="5 4" />
        {w.crossover != null && (
          <g>
            <line x1={x(w.crossover)} x2={x(w.crossover)} y1={M.t} y2={H - M.b} stroke="var(--drv)" strokeWidth={1.5} />
            <text x={x(w.crossover) + 6} y={M.t + 12} className="fill-text text-[12.5px] font-semibold">
              Lap {lap + w.crossover}: stopping is now cheaper
            </text>
          </g>
        )}
        {realH != null && realH >= 0 && realH <= L && (
          <g>
            <line x1={x(realH)} x2={x(realH)} y1={M.t} y2={H - M.b} stroke="var(--text-2)" strokeWidth={1.5} strokeDasharray="1 3" />
            <text x={x(realH) + 6} y={M.t + 30} className="fill-text-2 text-[12.5px]">
              The team stopped on lap {realStop}
            </text>
          </g>
        )}
        <AxisLeft left={M.l} scale={y} numTicks={5} stroke="var(--gantry)" tickStroke="var(--gantry)" tickFormat={(v) => `${Number(v).toFixed(0)} s`} tickLabelProps={() => ({ ...axisLabel(), textAnchor: "end", dx: -4, dy: 4 })} />
        <AxisBottom top={H - M.b} scale={x} numTicks={W < 480 ? 4 : 6} stroke="var(--gantry)" tickStroke="var(--gantry)" tickFormat={(v) => String(lap + Number(v))} tickLabelProps={() => ({ ...axisLabel(), textAnchor: "middle" })} />
        <text x={W - M.r} y={H - 4} textAnchor="end" className="fill-text-2 text-[11.5px]">
          Lap
        </text>
      </svg>
      <figcaption className="mt-2 flex flex-wrap gap-x-4 gap-y-1 t-small text-text-2">
        <span className="flex items-center gap-1.5">
          <span className="h-0.5 w-4" style={{ background: INK[w.current] }} /> Stay out on these {compoundInfo(w.current).many}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 border-t-[1.75px] border-dashed border-text" /> Stop now for {compoundInfo(w.fresh.compound).many} ({fixed(w.pitLoss, 1)} s in the pit lane)
        </span>
        <span>From wear alone; the engines also simulate traffic and safety cars.</span>
      </figcaption>
    </figure>
  );
}

const SHAP_NAMES: Record<string, string> = {
  tyre_age: "How old the tyre is",
  compound: "Which compound",
  circuit: "This circuit",
  track_temp: "Track temperature",
};

function Shap() {
  const { raceId, lap, driver } = useReplay();
  const q = useTyreShap(raceId, driver, lap);
  const entries = Object.entries(q.data?.shap ?? {})
    .filter(([k]) => k !== "bias")
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const base = q.data?.shap?.bias;
  const max = Math.max(0.01, ...entries.map(([, v]) => Math.abs(v)));
  return (
    <Section title="Why the model expects this much wear" aside="SHAP: how each input moves the estimate, seconds a lap">
      {!q.data ? (
        <ChartSkeleton />
      ) : !entries.length ? (
        <p className="text-text-2">No breakdown is available for this tyre.</p>
      ) : (
        <div className="max-w-2xl">
          <p className="mb-3 text-text-2">
            {base != null && <>The model starts from a typical {fixed(base, 2)} seconds a lap; </>}
            each input then adds wear (right) or takes it away (left), ending at {fixed(q.data.current_pace_loss_seconds, 2)} seconds.
          </p>
          <dl className="flex flex-col gap-2">
            {entries.map(([k, v]) => (
              <div key={k} className="grid grid-cols-[11rem_1fr_4.5rem] items-center gap-3">
                <dt>{SHAP_NAMES[k] ?? k}</dt>
                <dd className="relative h-3">
                  <span aria-hidden className="absolute inset-y-[-3px] left-1/2 w-px bg-edge" />
                  <span
                    className="absolute top-0 h-full"
                    style={{
                      background: v >= 0 ? "var(--text)" : "var(--text-2)",
                      left: v >= 0 ? "50%" : `${50 - (Math.abs(v) / max) * 50}%`,
                      width: `${(Math.abs(v) / max) * 50}%`,
                    }}
                  />
                </dd>
                <dd className="t-condensed text-right">
                  {v >= 0 ? "+" : "−"}
                  {Math.abs(v).toFixed(2)} s
                </dd>
              </div>
            ))}
          </dl>
          <p className="mt-3 t-small text-text-2">Track temperature is deliberately ignored by the served model, so it adds nothing.</p>
        </div>
      )}
    </Section>
  );
}
