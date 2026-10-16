import { AnimatePresence, useReducedMotion } from "motion/react";
import * as m from "motion/react-m";
import { useEffect, useMemo, useRef, useState } from "react";
import { raceStopped } from "@/components/f1/TrackStatus";
import { Term } from "@/components/Term";
import { buildCall, type CallCopy } from "@/lib/call-copy";
import { pct, signed } from "@/lib/format";
import { CALL_SIMS, useStrategy, type StrategyProgress } from "@/lib/queries";
import type { Engine, Frame, StrategyRec } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ENGINES, useReplay } from "@/state/store";
import { PaceSparkline } from "./PaceSparkline";

function useSettled<T>(value: T, ms: number) {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = window.setTimeout(() => setV(value), ms);
    return () => window.clearTimeout(t);
  }, [value, ms]);
  return v;
}

interface Shown {
  rec: StrategyRec;
  lap: number;
  driver: string;
  engine: Engine;
}

/**
 * The call (plan §4): a pit board, the one inverted surface in the product.
 * Computed only while paused on a lap, for the focus driver and engine.
 */
export function CallPanel({ frame, className, compact = false }: { frame: Frame | undefined; className?: string; compact?: boolean }) {
  const { raceId, lap, driver, engine, playing } = useReplay();
  const settledLap = useSettled(lap, 600);
  const ready = !playing && settledLap === lap && !!frame && frame.lap === lap;
  const retired = driver ? frame?.retired?.[driver] : undefined;
  const q = useStrategy(raceId, lap, driver, engine, ready && !retired);

  // Keep the last call on screen while a new one is computed or while playing.
  const [shown, setShown] = useState<Shown | null>(null);
  useEffect(() => {
    if (q.data && driver) setShown({ rec: q.data, lap, driver, engine });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q.data]);
  useEffect(() => setShown(null), [raceId]);

  const stale = shown && (shown.lap !== lap || shown.driver !== driver || shown.engine !== engine);
  const compound = shown && frame ? frame.tyres[shown.driver]?.[0] : undefined;
  const copy = useMemo(() => (shown ? buildCall(shown.rec, shown.lap, compound) : null), [shown, compound]);
  const pos = driver ? frame?.positions[driver] : undefined;

  return (
    <section
      aria-label="The call"
      data-tour="call"
      className={cn("relative flex flex-col bg-call-bg text-call-ink", className)}
    >
      <span aria-hidden className="absolute inset-y-0 left-0 w-1.5 bg-(--drv-call)" />
      <header className="flex items-baseline justify-between gap-3 py-3 pr-4 pl-6">
        <p className="t-small text-call-ink-2">
          {driver ? (
            <>
              The call for <span className="font-semibold text-call-ink">{driver}</span>
              {pos != null && <>, running P{pos}</>}
            </>
          ) : (
            "The call"
          )}
        </p>
        <p className="t-condensed shrink-0 text-[15px] font-semibold">Lap {shown?.lap ?? lap}</p>
      </header>

      <div className="flex flex-col pr-4 pb-4 pl-6">
        {retired ? (
          <Message title={`${driver} is out of the race.`} body={`${retired}. Pick another driver to get a call.`} />
        ) : !shown && q.isError ? (
          <Message
            title="No call for this lap."
            body={`The ${ENGINES.find((e) => e.id === engine)?.label} engine stopped with: ${(q.error as Error).message}`}
            action={{ label: "Try again", onClick: () => q.refetch() }}
          />
        ) : !shown ? (
          playing ? (
            <Message title="Pause to get a call." body="The engine works on the lap you stop on." />
          ) : (
            <Working engine={engine} lap={lap} progress={q.progress} />
          )
        ) : (
          <Call copy={copy!} shown={shown} />
        )}

        {shown && stale && !retired && (
          <p className="mt-3 border-t border-call-rule pt-3 t-small text-call-ink-2" role="status">
            {playing
              ? `Called on lap ${shown.lap}. Pause for a new call.`
              : q.isFetching
                ? <WorkingInline engine={engine} lap={lap} progress={q.progress} />
                : `Called on lap ${shown.lap} for ${shown.driver}.`}
          </p>
        )}
        {shown && !stale && raceStopped(frame) && (
          <p className="mt-3 border-t border-call-rule pt-3 text-[13.5px] leading-snug">
            <span className="font-semibold">The race is stopped.</span>{" "}
            <span className="text-call-ink-2">
              Teams can change tyres for free under a red flag, and the engine does not model that, so treat this call
              with care.
            </span>
          </p>
        )}
        {shown && !stale && q.isError && (
          <p className="mt-3 border-t border-call-rule pt-3 t-small text-call-ink-2">
            Could not refresh: {(q.error as Error).message}
          </p>
        )}
      </div>

      {!compact && (
        <div className="border-t border-call-rule py-3 pr-4 pl-6">
          <PaceSparkline frame={frame} />
        </div>
      )}
      <Announcer copy={copy} lap={shown?.lap} />
    </section>
  );
}

function Call({ copy, shown }: { copy: CallCopy; shown: Shown }) {
  const reduce = useReducedMotion();
  const engineLabel = ENGINES.find((e) => e.id === shown.engine)?.label;
  return (
    <div className={cn("flex flex-col")}>
      <AnimatePresence mode="wait" initial={false}>
        <m.div
          key={copy.headline}
          initial={reduce ? false : { opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={reduce ? undefined : { opacity: 0 }}
          transition={{ duration: 0.18 }}
        >
          <p className="t-call">{copy.headline}</p>
        </m.div>
      </AnimatePresence>
      <p className="mt-2 font-serif text-[17px] leading-[1.45] text-call-ink" style={{ fontVariationSettings: '"opsz" 16' }}>
        {copy.detail}
      </p>

      <dl className="mt-4 grid grid-cols-3 gap-3 border-t border-call-rule pt-3">
        <Figure label="expected finish" value={`P${copy.expectedPosition.toFixed(1)}`} />
        <Figure label={copy.vs.label} value={copy.vs.value == null ? "–" : signed(copy.vs.value, 0)} />
        <Figure label={copy.chance.label} value={pct(copy.chance.value)} />
      </dl>

      <div className="mt-3 flex items-start gap-3 border-t border-call-rule pt-3">
        <Meter level={copy.confidence.level} />
        <p className="text-[13.5px] leading-snug">
          <span className="font-semibold">{copy.confidence.label}.</span>{" "}
          <span className="text-call-ink-2">{copy.confidence.sentence}</span>
        </p>
      </div>
      {copy.notes.map((n) => (
        <p key={n} className="mt-2 text-[13px] leading-snug text-call-ink-2">
          {n}
        </p>
      ))}
      <p className="mt-3 t-small text-call-ink-2">
        {engineLabel} engine,{" "}
        {shown.engine === "rl" ? "trained policy checked" : <>{CALL_SIMS} <Term term="monteCarlo">simulated races</Term></>}{" "}
        per plan.
      </p>
    </div>
  );
}

/** A figure that briefly underlines itself when its value changes (brief §7, item 4). */
function Figure({ label, value }: { label: string; value: string }) {
  const prev = useRef(value);
  const [flash, setFlash] = useState(0);
  useEffect(() => {
    if (prev.current !== value) setFlash((f) => f + 1);
    prev.current = value;
  }, [value]);
  return (
    <div className="min-w-0">
      <dt className="sr-only">{label}</dt>
      <dd className="relative w-fit">
        <span className="t-figure text-[26px]">{value}</span>
        {flash > 0 && (
          <span
            key={flash}
            aria-hidden
            className="absolute -bottom-1 left-0 h-[3px] w-full origin-left animate-[call-flash_1.2s_ease-out_forwards] bg-(--drv-call)"
          />
        )}
      </dd>
      <dd className="mt-1 t-small leading-tight text-call-ink-2" aria-hidden>
        {label}
      </dd>
    </div>
  );
}

function Meter({ level }: { level: 1 | 2 | 3 }) {
  return (
    <span className="mt-1 flex shrink-0 gap-0.5" role="img" aria-label={`Confidence ${level} of 3`}>
      {[1, 2, 3].map((i) => (
        <span key={i} className={cn("h-3 w-2 rounded-[1px]", i <= level ? "bg-call-ink" : "bg-call-rule")} />
      ))}
    </span>
  );
}

const WORKING: Record<Engine, string> = {
  search: "Simulating every plan from here",
  gametheory: "Simulating every plan against the rival's best replies",
  rl: "Asking the trained policy, then checking its options",
};

function useElapsed() {
  const [s, setS] = useState(0);
  useEffect(() => {
    const t0 = performance.now();
    const t = window.setInterval(() => setS(Math.floor((performance.now() - t0) / 1000)), 250);
    return () => window.clearInterval(t);
  }, []);
  return s;
}

/** Real progress from the engine: which phase, and laps simulated of laps left. */
export function progressText(p: StrategyProgress | undefined, lap: number) {
  if (!p) return "Starting";
  if (p.phase === "loading_policy") return "Loading the trained policy";
  if (p.phase === "preparing") return "Preparing the pace model";
  return `Simulated to lap ${lap + p.done} of ${lap + p.total}`;
}

function Working({ engine, lap, progress }: { engine: Engine; lap: number; progress?: StrategyProgress }) {
  const s = useElapsed();
  const frac = progress?.phase === "simulating" && progress.total ? progress.done / progress.total : 0;
  return (
    <div className="flex flex-col gap-3" role="status">
      <p className="t-call text-call-ink-2">Working on lap {lap}…</p>
      <p className="text-[14px] text-call-ink-2">
        {WORKING[engine]}, {CALL_SIMS} times each.
      </p>
      <div>
        <div className="flex justify-between t-small text-call-ink-2">
          <span>{progressText(progress, lap)}</span>
          <span>{s} s</span>
        </div>
        <div className="mt-1.5 h-[3px] w-full bg-call-rule">
          <div className="h-full bg-call-ink transition-[width] duration-200" style={{ width: `${Math.round(frac * 100)}%` }} />
        </div>
      </div>
    </div>
  );
}

function WorkingInline({ engine, lap, progress }: { engine: Engine; lap: number; progress?: StrategyProgress }) {
  const s = useElapsed();
  return (
    <>
      {WORKING[engine]} for lap {lap}: {progressText(progress, lap).toLowerCase()}, {s} s
    </>
  );
}

function Message({
  title,
  body,
  action,
}: {
  title: string;
  body: string;
  action?: { label: string; onClick: () => void };
}) {
  return (
    <div className="flex flex-col items-start gap-2">
      <p className="t-call">{title}</p>
      <p className="text-[14px] text-call-ink-2">{body}</p>
      {action && (
        <button
          type="button"
          onClick={action.onClick}
          className="mt-1 h-8 rounded-[6px] bg-call-ink px-3 font-medium text-call-bg hover:opacity-90"
        >
          {action.label}
        </button>
      )}
    </div>
  );
}

/** Screen readers hear a new call once, politely. */
function Announcer({ copy, lap }: { copy: CallCopy | null; lap?: number }) {
  return (
    <p className="sr-only" aria-live="polite">
      {copy ? `New call for lap ${lap}: ${copy.headline} ${copy.confidence.label}.` : ""}
    </p>
  );
}
