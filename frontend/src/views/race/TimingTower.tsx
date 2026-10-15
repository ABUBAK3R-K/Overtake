import { useVirtualizer } from "@tanstack/react-virtual";
import { Timer } from "lucide-react";
import { useReducedMotion } from "motion/react";
import * as m from "motion/react-m";
import { memo, useMemo, useRef } from "react";
import { raceStopped } from "@/components/f1/TrackStatus";
import { TyreChip } from "@/components/f1/TyreChip";
import { Term } from "@/components/Term";
import type { DriverColor } from "@/lib/drivers";
import type { Frame } from "@/lib/types";
import { cn } from "@/lib/utils";

const ROW = 30;

export interface TowerRow {
  driver: string;
  pos: number;
  gap: string;
  interval: string;
  compound?: string;
  age?: number;
  pitted: boolean;
  fastest: boolean;
}

export function towerRows(frame: Frame | undefined): TowerRow[] {
  if (!frame) return [];
  const order = Object.entries(frame.positions).sort((a, b) => a[1] - b[1]);
  const leader = order[0]?.[0];
  const leaderLap = (leader && frame.last_lap_times[leader]) || 90;
  const pitted = new Set(frame.pit_stops.map((p) => p.driver));
  const stopped = raceStopped(frame);
  return order.map(([d, pos]) => {
    const gap = frame.gaps[d];
    const intv = frame.intervals[d];
    const laps = gap != null ? Math.floor(gap / leaderLap) : 0;
    return {
      driver: d,
      pos,
      gap: pos === 1 ? "Leader" : gap == null || stopped ? "–" : laps >= 1 ? `+${laps} ${laps === 1 ? "lap" : "laps"}` : `+${gap.toFixed(3)}`,
      interval: pos === 1 || intv == null || stopped ? "" : `+${intv.toFixed(1)}`,
      compound: frame.tyres[d]?.[0],
      age: frame.tyres[d]?.[1],
      pitted: pitted.has(d),
      fastest: frame.fastest_lap?.driver === d,
    };
  });
}

/**
 * Timing tower (brief §6). Virtualised; rows are keyed by driver and glide to
 * their new slot on a gentle spring when the order changes (brief §7, item 3).
 */
export const TimingTower = memo(function TimingTower({
  frame,
  colors,
  focus,
  onFocus,
  className,
}: {
  frame: Frame | undefined;
  colors: Record<string, DriverColor>;
  focus: string | null;
  onFocus: (d: string) => void;
  className?: string;
}) {
  const rows = useMemo(() => towerRows(frame), [frame]);
  const scrollRef = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const v = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW,
    overscan: 6,
  });
  const retired = Object.entries(frame?.retired ?? {});

  return (
    <section aria-label="Timing tower" className={cn("flex min-h-0 flex-col", className)}>
      <div className="grid h-8 shrink-0 grid-cols-[1.75rem_0.25rem_2.75rem_1fr_3rem_3.25rem] items-center gap-x-2 border-b border-gantry px-3 t-small text-text-2">
        <span className="text-right">Pos</span>
        <span />
        <span>Driver</span>
        <span className="text-right">
          <Term term="gap">Gap</Term>
        </span>
        <span className="text-right">
          <Term term="interval">Int</Term>
        </span>
        <span>Tyre</span>
      </div>
      {raceStopped(frame) && (
        <p className="border-b border-gantry px-3 py-2 t-small text-text-2">
          Race stopped. Gaps are not shown until the restart.
        </p>
      )}
      <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto" role="list">
        {!frame ? (
          <TowerSkeleton />
        ) : (
          <div className="relative" style={{ height: v.getTotalSize() }}>
            {v.getVirtualItems().map((item) => {
              const r = rows[item.index];
              return (
                <m.div
                  key={r.driver}
                  role="listitem"
                  initial={false}
                  animate={{ y: item.start }}
                  transition={reduce ? { duration: 0 } : { type: "spring", stiffness: 380, damping: 34 }}
                  className="absolute inset-x-0 top-0"
                  style={{ height: ROW }}
                >
                  <Row row={r} color={colors[r.driver]?.color} focused={r.driver === focus} onFocus={onFocus} />
                </m.div>
              );
            })}
          </div>
        )}
        {retired.length > 0 && (
          <p className="border-t border-gantry px-3 py-2.5 t-small text-text-2">
            Out:{" "}
            {retired.map(([d, why], i) => (
              <span key={d}>
                {i > 0 && ", "}
                <span className="font-semibold text-text">{d}</span> ({why.replace(/^Retired \(|\)$/g, "").toLowerCase()})
              </span>
            ))}
          </p>
        )}
      </div>
    </section>
  );
});

const Row = memo(function Row({
  row: r,
  color,
  focused,
  onFocus,
}: {
  row: TowerRow;
  color?: string;
  focused: boolean;
  onFocus: (d: string) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onFocus(r.driver)}
      aria-pressed={focused}
      title={`Follow ${r.driver}`}
      className={cn(
        "grid h-full w-full grid-cols-[1.75rem_0.25rem_2.75rem_1fr_3rem_3.25rem] items-center gap-x-2 px-3 text-left transition-colors",
        focused ? "bg-raised" : "hover:bg-raised/60",
      )}
    >
      <span className="t-condensed text-right text-[13.5px] text-text-2">{r.pos}</span>
      <span aria-hidden className={cn("h-[18px] rounded-[1px]", focused ? "w-1.5" : "w-[3px]")} style={{ background: color }} />
      <span className="flex items-center gap-1 font-semibold">
        {r.driver}
        {r.fastest && <Timer aria-label="Fastest lap so far" className="size-3.5 text-purple-ink" />}
      </span>
      <span className="t-condensed text-right text-[13.5px]">{r.gap}</span>
      <span className="t-condensed text-right text-[13.5px] text-text-2">{r.interval}</span>
      <span className="flex items-center gap-1.5">
        <TyreChip compound={r.compound} age={r.pitted ? null : r.age} size={17} />
        {r.pitted && (
          <span className="rounded-[3px] bg-text px-1 text-[10.5px] font-semibold leading-[15px] text-tarmac">Pit</span>
        )}
      </span>
    </button>
  );
});

function TowerSkeleton() {
  return (
    <div aria-hidden className="flex flex-col">
      {Array.from({ length: 20 }, (_, i) => (
        <div key={i} className="flex h-[30px] items-center gap-3 px-3">
          <span className="h-3 w-5 rounded-[2px] bg-raised" />
          <span className="h-3 w-9 rounded-[2px] bg-raised" />
          <span className="ml-auto h-3 w-14 rounded-[2px] bg-raised" />
          <span className="size-4 rounded-full bg-raised" />
        </div>
      ))}
    </div>
  );
}
