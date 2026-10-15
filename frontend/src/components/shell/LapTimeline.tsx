import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import { raceStopped } from "@/components/f1/TrackStatus";
import { Segmented } from "@/components/Segmented";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { compoundInfo } from "@/lib/format";
import { useFramesUpTo } from "@/lib/queries";
import type { Frame } from "@/lib/types";
import { cn } from "@/lib/utils";
import { SPEEDS, useReplay } from "@/state/store";

const BAR: Record<string, string> = {
  SOFT: "var(--soft-ink)",
  MEDIUM: "var(--medium-ink)",
  HARD: "var(--hard-ink)",
  INTERMEDIATE: "var(--inter-ink)",
  WET: "var(--wet-ink)",
};

interface Segment {
  from: number;
  to: number;
  compound: string;
}

/** What the timeline knows about the race so far: the focus driver's stints,
 *  their stops, and neutralised laps. Built only from cached frames <= lap. */
function useRaceSoFar(frames: (Frame | undefined)[], driver: string | null) {
  return useMemo(() => {
    const stints: Segment[] = [];
    const stops: number[] = [];
    const neutral: { lap: number; kind: "yellow" | "red" }[] = [];
    let prevAge = Infinity;
    for (const f of frames) {
      if (!f) continue;
      if (raceStopped(f)) neutral.push({ lap: f.lap, kind: "red" });
      else if (f.safety_car || f.status === "SAFETY_CAR" || f.status === "VIRTUAL_SAFETY_CAR")
        neutral.push({ lap: f.lap, kind: "yellow" });
      if (!driver) continue;
      if (f.pit_stops.some((p) => p.driver === driver)) stops.push(f.lap);
      const tyre = f.tyres[driver];
      if (!tyre) continue;
      const c = String(tyre[0]).toUpperCase();
      const age = Number(tyre[1]);
      const last = stints[stints.length - 1];
      // A new set shows up as a compound change or the tyre age going back down.
      const newStint = !last || last.compound !== c || last.to !== f.lap - 1 || age < prevAge;
      prevAge = age;
      if (newStint) stints.push({ from: f.lap, to: f.lap, compound: c });
      else last.to = f.lap;
    }
    return { stints, stops, neutral };
  }, [frames, driver]);
}

export function LapTimeline() {
  const { raceId, lap, totalLaps, driver, playing, speed, setLap, stepLap, setPlaying, setSpeed } = useReplay();
  const frames = useFramesUpTo(raceId, lap);
  const { stints, stops, neutral } = useRaceSoFar(frames, driver);

  return (
    <div className="flex h-[52px] items-center gap-2 border-b border-gantry bg-tarmac px-2 md:gap-3 md:px-4" data-tour="timeline">
      <div className="flex items-center">
        <IconButton label="Previous lap" shortcut="Left arrow" onClick={() => stepLap(-1)} disabled={lap <= 1}>
          <ChevronLeft className="size-[18px]" />
        </IconButton>
        <IconButton
          label={playing ? "Pause" : "Play"}
          shortcut="Space"
          onClick={() => setPlaying(!playing)}
          className="bg-raised text-text"
        >
          {playing ? <Pause className="size-4 fill-current" /> : <Play className="size-4 fill-current" />}
        </IconButton>
        <IconButton label="Next lap" shortcut="Right arrow" onClick={() => stepLap(1)} disabled={lap >= totalLaps}>
          <ChevronRight className="size-[18px]" />
        </IconButton>
      </div>
      <div className="w-[5.5rem] shrink-0 whitespace-nowrap md:w-[6.75rem]">
        <span className="text-text-2">Lap </span>
        <span className="t-condensed text-[17px] font-semibold">{lap}</span>
        <span className="text-text-2"> of {totalLaps || "–"}</span>
      </div>
      <Track
        lap={lap}
        total={totalLaps}
        stints={stints}
        stops={stops}
        neutral={neutral}
        onLap={setLap}
      />
      <Segmented
        label="Playback speed"
        size="sm"
        className="hidden sm:inline-flex"
        value={String(speed)}
        onChange={(v) => setSpeed(Number(v) as (typeof SPEEDS)[number])}
        options={SPEEDS.map((s) => ({ value: String(s), label: `${s}×` }))}
      />
    </div>
  );
}

function IconButton({
  label,
  shortcut,
  className,
  children,
  ...rest
}: { label: string; shortcut: string } & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label={label}
          className={cn(
            "inline-flex size-8 items-center justify-center rounded-[6px] text-text-2 transition-transform hover:bg-raised hover:text-text active:scale-[0.94] disabled:opacity-40",
            className,
          )}
          {...rest}
        >
          {children}
        </button>
      </TooltipTrigger>
      <TooltipContent>
        {label} <span className="text-text-2">({shortcut})</span>
      </TooltipContent>
    </Tooltip>
  );
}

const H = 44;
const BAR_Y = 19;
const PAD = 8;

function Track({
  lap,
  total,
  stints,
  stops,
  neutral,
  onLap,
}: {
  lap: number;
  total: number;
  stints: Segment[];
  stops: number[];
  neutral: { lap: number; kind: "yellow" | "red" }[];
  onLap: (l: number) => void;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const [width, setWidth] = useState(600);
  const [hover, setHover] = useState<number | null>(null);
  const dragging = useRef(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const n = Math.max(total, 1);
  const cell = (width - PAD * 2) / n;
  const x0 = (l: number) => PAD + (l - 1) * cell; // left edge of lap l
  const xc = (l: number) => x0(l) + cell / 2;
  const lapAt = (clientX: number) => {
    const r = ref.current!.getBoundingClientRect();
    return Math.min(n, Math.max(1, Math.floor((clientX - r.left - PAD) / cell) + 1));
  };
  const onDown = (e: RPointerEvent<SVGSVGElement>) => {
    dragging.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    onLap(lapAt(e.clientX));
  };
  const onMove = (e: RPointerEvent<SVGSVGElement>) => {
    const l = lapAt(e.clientX);
    setHover(l);
    if (dragging.current) onLap(l);
  };
  const ticks = total ? Array.from({ length: Math.floor(total / 10) }, (_, i) => (i + 1) * 10) : [];

  return (
    <svg
      ref={ref}
      role="slider"
      tabIndex={0}
      aria-label="Lap"
      aria-valuemin={1}
      aria-valuemax={n}
      aria-valuenow={lap}
      aria-valuetext={`Lap ${lap} of ${total}`}
      height={H}
      className="min-w-0 flex-1 cursor-pointer touch-none rounded-[4px] select-none"
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={() => (dragging.current = false)}
      onPointerLeave={() => setHover(null)}
      onKeyDown={(e) => {
        const step = e.shiftKey || e.key.startsWith("Page") ? 5 : 1;
        const map: Record<string, number> = {
          ArrowLeft: -step, ArrowDown: -step, PageDown: -5,
          ArrowRight: step, ArrowUp: step, PageUp: 5,
        };
        if (e.key in map) onLap(lap + map[e.key]);
        else if (e.key === "Home") onLap(1);
        else if (e.key === "End") onLap(n);
        else return;
        e.preventDefault();
        e.stopPropagation();
      }}
    >
      <defs>
        <pattern id="hatch-yellow" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="4" height="4" fill="transparent" />
          <line x1="0" y1="0" x2="0" y2="4" stroke="var(--flag-yellow-ink)" strokeWidth="2" />
        </pattern>
      </defs>

      {/* Laps not yet raced: an empty, dashed track */}
      {lap < n && (
        <line
          x1={x0(lap + 1)}
          x2={x0(n) + cell}
          y1={BAR_Y}
          y2={BAR_Y}
          stroke="var(--edge)"
          strokeWidth="1.5"
          strokeDasharray="2 4"
        />
      )}

      {/* Neutralised laps so far */}
      {neutral.map((s) => (
        <rect
          key={s.lap}
          x={x0(s.lap)}
          y={BAR_Y - 12}
          width={Math.max(cell, 1)}
          height={6}
          fill={s.kind === "red" ? "var(--flag-red)" : "url(#hatch-yellow)"}
        >
          <title>{`Lap ${s.lap}: ${s.kind === "red" ? "red flag" : "safety car or virtual safety car"}`}</title>
        </rect>
      ))}

      {/* The focus driver's stints so far */}
      {stints.map((s) => (
        <rect
          key={`${s.from}-${s.compound}`}
          x={x0(s.from) + (s.from > 1 ? 1 : 0)}
          y={BAR_Y - 3}
          width={Math.max(1, x0(s.to) + cell - x0(s.from) - (s.from > 1 ? 1 : 0))}
          height={6}
          rx={1}
          fill={BAR[s.compound] ?? "var(--text-2)"}
        >
          <title>{`${compoundInfo(s.compound).one}, laps ${s.from} to ${s.to}`}</title>
        </rect>
      ))}
      {stops.map((l) => (
        <path key={l} d={`M${x0(l)} ${BAR_Y + 6} l-3 5 h6 z`} fill="var(--text)">
          <title>{`Pit stop on lap ${l}`}</title>
        </path>
      ))}

      {ticks.map((t) => (
        <text key={t} x={xc(t)} y={H - 2} textAnchor="middle" className="fill-text-2 text-[10.5px]" style={{ fontStretch: "82%" }}>
          {t}
        </text>
      ))}

      {hover != null && hover !== lap && (
        <g pointerEvents="none">
          <line x1={xc(hover)} x2={xc(hover)} y1={4} y2={BAR_Y + 8} stroke="var(--text-2)" strokeWidth="1" />
        </g>
      )}

      {/* Cursor */}
      <g pointerEvents="none">
        <line x1={xc(lap)} x2={xc(lap)} y1={2} y2={BAR_Y + 9} stroke="var(--drv)" strokeWidth="2" />
        <circle cx={xc(lap)} cy={BAR_Y} r={6.5} fill="var(--drv)" stroke="var(--tarmac)" strokeWidth="2.5" />
      </g>
    </svg>
  );
}
