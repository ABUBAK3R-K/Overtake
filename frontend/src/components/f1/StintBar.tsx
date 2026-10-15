import { TyreChip } from "@/components/f1/TyreChip";
import { compoundInfo } from "@/lib/format";
import { cn } from "@/lib/utils";

const INK: Record<string, string> = {
  SOFT: "var(--soft-ink)",
  MEDIUM: "var(--medium-ink)",
  HARD: "var(--hard-ink)",
  INTERMEDIATE: "var(--inter-ink)",
  WET: "var(--wet-ink)",
};

export interface Stint {
  from: number;
  to: number;
  compound: string;
}

/** The rest of the race as stints: the current set until the first stop, then each new set. */
export function planStints(fromLap: number, toLap: number, current: string | undefined, pitLaps: number[], compounds: string[]): Stint[] {
  const out: Stint[] = [];
  let start = fromLap;
  let comp = current ?? "UNKNOWN";
  pitLaps.forEach((p, i) => {
    if (p >= start && p <= toLap) {
      out.push({ from: start, to: p, compound: comp });
      start = p + 1;
    }
    comp = compounds[i] ?? comp;
  });
  if (start <= toLap) out.push({ from: start, to: toLap, compound: comp });
  return out;
}

/**
 * Stints drawn along the remaining laps, compound-coloured, with the tyre
 * letter at the start of each (never colour alone). `hatched` marks what
 * really happened, so it never reads as a recommendation.
 */
export function StintBar({
  fromLap,
  toLap,
  stints,
  hatched = false,
  className,
}: {
  fromLap: number;
  toLap: number;
  stints: Stint[];
  hatched?: boolean;
  className?: string;
}) {
  const span = Math.max(1, toLap - fromLap + 1);
  const label = stints.map((s) => `${compoundInfo(s.compound).one} laps ${s.from} to ${s.to}`).join(", then ");
  return (
    <div role="img" aria-label={label} className={cn("relative flex h-5 w-full items-center", className)}>
      {stints.map((s, i) => {
        const left = ((s.from - fromLap) / span) * 100;
        const width = ((s.to - s.from + 1) / span) * 100;
        const color = INK[s.compound.toUpperCase()] ?? "var(--text-2)";
        return (
          <div key={i} className="absolute top-0 flex h-full items-center" style={{ left: `${left}%`, width: `${width}%` }}>
            <div
              className="h-1.5 w-full rounded-[1px]"
              style={{
                marginLeft: i ? 2 : 0,
                background: hatched
                  ? `repeating-linear-gradient(135deg, ${color} 0 3px, transparent 3px 6px)`
                  : color,
                boxShadow: hatched ? `inset 0 0 0 1px ${color}` : undefined,
              }}
            />
            {/* Letter at the start of each stint, unless the stint is too short to hold it */}
            {(width >= 6 || i === stints.length - 1) && (
              <TyreChip compound={s.compound} size={16} title={false} className="absolute -left-1" />
            )}
          </div>
        );
      })}
    </div>
  );
}

/** Lap ticks above a column of stint bars. */
export function LapAxis({ fromLap, toLap, className }: { fromLap: number; toLap: number; className?: string }) {
  const span = Math.max(1, toLap - fromLap + 1);
  const step = span > 40 ? 10 : 5;
  const ticks: number[] = [];
  for (let l = Math.ceil(fromLap / step) * step; l <= toLap; l += step) ticks.push(l);
  return (
    <div aria-hidden className={cn("relative h-4 t-small text-text-2", className)}>
      <span className="absolute left-0">Lap {fromLap}</span>
      {ticks
        .filter((t) => (t - fromLap) / span > 0.08 && (toLap - t) / span > 0.06)
        .map((t) => (
          <span key={t} className="t-condensed absolute -translate-x-1/2" style={{ left: `${((t - fromLap + 0.5) / span) * 100}%` }}>
            {t}
          </span>
        ))}
      <span className="t-condensed absolute right-0">{toLap}</span>
    </div>
  );
}
