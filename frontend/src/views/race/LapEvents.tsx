import { useMemo } from "react";
import { TyreChip } from "@/components/f1/TyreChip";
import { FlagGlyph } from "@/components/f1/TrackStatus";
import { sentenceCase } from "@/lib/format";
import { useFramesUpTo } from "@/lib/queries";
import { cn } from "@/lib/utils";

type Item =
  | { kind: "pit"; lap: number; driver: string; from?: string; to?: string; duration?: number | null }
  | { kind: "rc"; lap: number; type: string; message: string };

const FLAG_TYPES: Record<string, "yellow" | "red" | "green"> = {
  SAFETY_CAR: "yellow",
  SC: "yellow",
  VIRTUAL_SAFETY_CAR: "yellow",
  VSC: "yellow",
  YELLOW_FLAG: "yellow",
  YELLOW: "yellow",
  RED_FLAG: "red",
  RED: "red",
};

/** The replay stringifies missing compounds ("nan", "None"). */
const compoundOrNull = (c?: string) => (c && !["NAN", "NONE", "UNKNOWN", ""].includes(c.toUpperCase()) ? c : undefined);

/** The race so far, newest first: stops and race-control messages, laps <= now. */
export function LapEvents({ raceId, lap, focus, className }: { raceId: string; lap: number; focus: string | null; className?: string }) {
  const frames = useFramesUpTo(raceId, lap);
  const items = useMemo(() => {
    const out: Item[] = [];
    for (const f of frames) {
      if (!f) continue;
      for (const p of f.pit_stops)
        out.push({ kind: "pit", lap: f.lap, driver: p.driver, from: compoundOrNull(p.compound_before), to: compoundOrNull(p.compound_after), duration: p.duration });
      for (const m of f.race_control)
        if (m.event_type !== "OTHER") out.push({ kind: "rc", lap: f.lap, type: m.event_type, message: m.message });
    }
    return out.reverse().slice(0, 40);
  }, [frames]);
  const retired = frames[frames.length - 1]?.retired ?? {};

  return (
    <section aria-label="The race so far" className={cn("flex min-h-0 flex-col", className)}>
      <h2 className="t-section shrink-0 px-4 pt-3 pb-2">The race so far</h2>
      {items.length === 0 ? (
        <p className="px-4 pb-4 text-text-2">No stops or race-control messages yet.</p>
      ) : (
        <ol tabIndex={0} aria-label="Stops and race control messages, newest first" className="min-h-0 flex-1 overflow-y-auto px-4 pb-3">
          {items.map((it, i) => (
            <li
              key={i}
              className={cn(
                "grid grid-cols-[2.25rem_1fr] items-baseline gap-x-2 border-t border-gantry/70 py-1.5 first:border-t-0",
                it.lap === lap && "text-text",
              )}
            >
              <span className="t-condensed text-right text-text-2">{it.lap}</span>
              {it.kind === "pit" ? (
                <span className="flex flex-wrap items-center gap-x-1.5">
                  <span className={cn("font-semibold", it.driver === focus && "underline decoration-drv decoration-2 underline-offset-4")}>
                    {it.driver}
                  </span>
                  {it.to ? (
                    <>
                      pitted,
                      <TyreChip compound={it.from} size={15} />
                      <span className="text-text-2">to</span>
                      <TyreChip compound={it.to} size={15} />
                    </>
                  ) : it.driver in retired ? (
                    "came into the pits and retired"
                  ) : (
                    "pitted"
                  )}
                  {it.to && it.duration != null && <span className="t-condensed text-text-2">{it.duration.toFixed(1)} s in the pit lane</span>}
                </span>
              ) : (
                <span className="flex items-baseline gap-1.5">
                  {FLAG_TYPES[it.type] && <FlagGlyph kind={FLAG_TYPES[it.type]} className="translate-y-0.5" />}
                  <span className={cn(!FLAG_TYPES[it.type] && "text-text-2")}>{sentenceCase(it.message)}</span>
                </span>
              )}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
