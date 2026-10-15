import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { useMemo } from "react";
import { lapTime } from "@/lib/format";
import { useFramesUpTo, useLapPrediction } from "@/lib/queries";
import type { Frame } from "@/lib/types";
import { useReplay } from "@/state/store";

const W = 300;
const H = 44;
const N = 10;

/** The focus driver's last ten laps and the pace model's next lap. Pit and
 *  safety-car laps are left in, marked, because they are real. */
export function PaceSparkline({ frame }: { frame: Frame | undefined }) {
  const { raceId, lap, driver, model, playing } = useReplay();
  const frames = useFramesUpTo(raceId, lap);
  const pred = useLapPrediction(raceId, lap, driver, model, !playing && !!frame);

  const pts = useMemo(() => {
    if (!driver) return [];
    return frames
      .slice(Math.max(0, lap - N), lap)
      .map((f) => (f && f.last_lap_times[driver] ? { lap: f.lap, t: f.last_lap_times[driver], slow: f.safety_car || f.pit_stops.some((p) => p.driver === driver) } : null))
      .filter((p): p is { lap: number; t: number; slow: boolean } => !!p);
  }, [frames, lap, driver]);

  const next = pred.data?.predicted_next_lap_time;
  if (pts.length < 2) {
    return <p className="t-small text-call-ink-2">Lap times appear after a couple of laps.</p>;
  }

  // Scale to the typical laps so one pit lap does not flatten the rest.
  const sorted = pts.map((p) => p.t).sort((a, b) => a - b);
  const typical = sorted[Math.floor(sorted.length / 2)];
  const lo = Math.min(sorted[0], next ?? Infinity) - 0.3;
  const hi = Math.min(Math.max(sorted[sorted.length - 1], next ?? 0), typical + 4) + 0.3;
  const x = scaleLinear().domain([lap - N + 1, lap + 1]).range([4, W - 4]);
  const y = scaleLinear().domain([lo, hi]).range([H - 4, 4]).clamp(true);
  const path = line<{ lap: number; t: number }>()
    .x((p) => x(p.lap))
    .y((p) => y(p.t))(pts);
  const last = pts[pts.length - 1];

  return (
    <figure className="flex flex-col gap-1">
      <figcaption className="flex items-baseline justify-between gap-2 t-small text-call-ink-2">
        <span>Lap times, last {pts.length} laps</span>
        <span>
          {pred.isError ? (
            "Next lap: no prediction"
          ) : next != null ? (
            <>
              Next lap, predicted <span className="font-semibold text-call-ink">{lapTime(next)}</span>
            </>
          ) : (
            "Next lap…"
          )}
        </span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-11 w-full" role="img" aria-label={`Last lap ${lapTime(last.t)}${next ? `, next lap predicted ${lapTime(next)}` : ""}`}>
        <path d={path ?? ""} fill="none" stroke="var(--call-ink)" strokeWidth="1.6" strokeLinejoin="round" />
        {pts.filter((p) => p.slow).map((p) => (
          <circle key={p.lap} cx={x(p.lap)} cy={y(p.t)} r="2.5" fill="var(--call-bg)" stroke="var(--call-ink-2)" strokeWidth="1.2">
            <title>{`Lap ${p.lap}: ${lapTime(p.t)}, pit stop or safety car`}</title>
          </circle>
        ))}
        {next != null && (
          <>
            <line x1={x(last.lap)} y1={y(last.t)} x2={x(lap + 1)} y2={y(next)} stroke="var(--drv-call)" strokeWidth="1.6" strokeDasharray="3 3" />
            <circle cx={x(lap + 1)} cy={y(next)} r="3.5" fill="var(--drv-call)" />
          </>
        )}
      </svg>
    </figure>
  );
}
