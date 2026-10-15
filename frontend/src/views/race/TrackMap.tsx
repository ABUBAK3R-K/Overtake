import { animate, useMotionValue, useReducedMotion, useTransform, type MotionValue } from "motion/react";
import * as m from "motion/react-m";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { frameStatus, raceStopped } from "@/components/f1/TrackStatus";
import type { DriverColor } from "@/lib/drivers";
import { useTrack } from "@/lib/queries";
import type { Frame, TrackOutline } from "@/lib/types";
import { cn } from "@/lib/utils";

/** Point on the outline at a fraction of the lap (0 = timing line). */
function pointAt(points: [number, number][], fraction: number): [number, number] {
  const n = points.length;
  const f = ((fraction % 1) + 1) % 1;
  const i = f * n;
  const a = points[Math.floor(i) % n];
  const b = points[(Math.floor(i) + 1) % n];
  const t = i - Math.floor(i);
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

/**
 * Where each car is as the leader crosses the line at the end of the lap:
 * behind the leader by its time gap, converted to distance with the leader's
 * last lap time. Lap-level data only, so this is a snapshot, and the caption
 * under the map says so.
 */
function carFractions(frame: Frame): Record<string, number> {
  const order = Object.entries(frame.positions).sort((a, b) => a[1] - b[1]);
  const leader = order[0]?.[0];
  const times = Object.values(frame.last_lap_times).filter((t) => t > 0).sort((a, b) => a - b);
  const ref = (leader && frame.last_lap_times[leader]) || times[Math.floor(times.length / 2)] || 90;
  const out: Record<string, number> = {};
  // Stopped: timing gaps include the stoppage, so hold cars in running order.
  if (raceStopped(frame)) order.forEach(([d], i) => (out[d] = 1 - i * 0.012));
  else for (const [d] of order) out[d] = 1 - (frame.gaps[d] ?? 0) / ref;
  return out;
}

export function TrackMap({
  raceId,
  frame,
  colors,
  focus,
  onFocus,
  className,
}: {
  raceId: string;
  frame: Frame | undefined;
  colors: Record<string, DriverColor>;
  focus: string | null;
  onFocus: (d: string) => void;
  className?: string;
}) {
  const track = useTrack(raceId);
  if (track.isError) {
    return (
      <div className={cn("flex items-center justify-center p-8", className)}>
        <p className="max-w-sm text-center text-text-2">
          There is no circuit outline for this race yet. It is built from the FastF1 cache by{" "}
          <code className="text-text">scripts/build_track_outlines.py</code>. The timing tower and the call still work.
        </p>
      </div>
    );
  }
  if (!track.data || !frame) {
    return <div aria-hidden className={cn("animate-pulse", className)} />;
  }
  return <CircuitMap track={track.data} frame={frame} colors={colors} focus={focus} onFocus={onFocus} className={className} />;
}

const CircuitMap = memo(function CircuitMap({
  track,
  frame,
  colors,
  focus,
  onFocus,
  className,
}: {
  track: TrackOutline;
  frame: Frame;
  colors: Record<string, DriverColor>;
  focus: string | null;
  onFocus: (d: string) => void;
  className?: string;
}) {
  const { d, viewBox, labels } = useMemo(() => {
    const xs = track.points.map((p) => p[0]);
    const ys = track.points.map((p) => p[1]);
    const pad = 46;
    const minX = Math.min(...xs) - pad;
    const minY = Math.min(...ys) - pad;
    // Corner numbers sit just off the track, on the side away from the
    // circuit's centre, so they never cover a car.
    const cx = xs.reduce((a, v) => a + v, 0) / xs.length;
    const cy = ys.reduce((a, v) => a + v, 0) / ys.length;
    const labels = track.corners.map((c) => {
      const [px, py] = pointAt(track.points, c.fraction);
      const [qx, qy] = pointAt(track.points, c.fraction + 0.004);
      const len = Math.hypot(qx - px, qy - py) || 1;
      let [nx, ny] = [-(qy - py) / len, (qx - px) / len];
      if ((px + nx - cx) ** 2 + (py + ny - cy) ** 2 < (px - nx - cx) ** 2 + (py - ny - cy) ** 2) [nx, ny] = [-nx, -ny];
      return { label: c.label, x: px + nx * 30, y: py + ny * 30 };
    });
    return {
      d: `M${track.points.map((p) => p.join(" ")).join("L")}Z`,
      viewBox: `${minX} ${minY} ${Math.max(...xs) - minX + pad} ${Math.max(...ys) - minY + pad}`,
      labels,
    };
  }, [track]);

  const fractions = useMemo(() => carFractions(frame), [frame]);
  const svgRef = useRef<SVGSVGElement>(null);
  const [scale, setScale] = useState(0.5);
  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const [, , w, h] = viewBox.split(" ").map(Number);
      const r = el.getBoundingClientRect();
      setScale(Math.min(r.width / w, r.height / h) || 0.5);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [viewBox]);
  // Never smaller on screen than: corner numbers 11 px, the focus label 14 px, dots 6 px.
  const u = (px: number, units: number) => Math.max(units, px / scale);
  const status = frameStatus(frame);
  const [sx, sy] = track.points[0];
  const [nx, ny] = track.points[3];
  const ang = Math.atan2(ny - sy, nx - sx);
  const leader = Object.entries(frame.positions).sort((a, b) => a[1] - b[1])[0]?.[0];
  const drivers = Object.keys(fractions).sort((a, b) => (a === focus ? 1 : b === focus ? -1 : 0));

  return (
    <svg ref={svgRef} viewBox={viewBox} className={cn("h-full w-full", className)} role="img" aria-labelledby="map-title map-desc">
      <title id="map-title">{`Circuit map, ${track.circuit}`}</title>
      <desc id="map-desc">
        {`${status.label}. ${focus ? `${focus} is P${frame.positions[focus] ?? "–"}. ` : ""}Cars are spaced by their time gap as the leader crosses the line.`}
      </desc>
      <path d={d} fill="none" stroke="var(--gantry)" strokeWidth="22" strokeLinejoin="round" />
      <path d={d} fill="none" stroke="var(--raised)" strokeWidth="12" strokeLinejoin="round" />
      {status.kind !== "green" && (
        <path
          d={d}
          fill="none"
          stroke={status.kind === "red" ? "var(--flag-red)" : "var(--flag-yellow)"}
          strokeOpacity="0.55"
          strokeWidth="4"
          strokeDasharray="14 12"
        >
          <title>{status.label}</title>
        </path>
      )}
      {/* Timing line */}
      <line
        x1={sx - 18 * Math.sin(ang)}
        y1={sy + 18 * Math.cos(ang)}
        x2={sx + 18 * Math.sin(ang)}
        y2={sy - 18 * Math.cos(ang)}
        stroke="var(--text)"
        strokeWidth="4"
      />
      {labels.map((c) => (
        <text
          key={c.label}
          x={c.x}
          y={c.y}
          textAnchor="middle"
          dy="0.35em"
          className="fill-text-2 font-medium"
          style={{ fontStretch: "82%", fontSize: u(11, 19) }}
          aria-hidden
        >
          {c.label}
        </text>
      ))}
      {track.borrowed_from && (
        <text x={viewBox.split(" ").map(Number)[0] + 8} y={viewBox.split(" ").map(Number).reduce((a, v, i) => (i === 1 || i === 3 ? a + v : a), 0) - 10} className="fill-text-2 text-[20px]">
          {`Outline from the ${track.borrowed_from.slice(0, 4)} race: this one has no position data`}
        </text>
      )}
      {status.kind === "yellow" && leader && <SafetyCar points={track.points} fraction={fractions[leader] + 0.025} label={status.short} />}
      {drivers.map((drv) => (
        <Car
          key={drv}
          driver={drv}
          points={track.points}
          fraction={fractions[drv]}
          color={colors[drv]?.color ?? "var(--text-2)"}
          focused={drv === focus}
          pos={frame.positions[drv]}
          onFocus={onFocus}
          k={u(6, 10.5) / 10.5}
        />
      ))}
    </svg>
  );
});

/** Glides along the outline (not in a straight line) to its new spot (brief §7, item 2). */
function useGlide(fraction: number) {
  const reduce = useReducedMotion();
  const f = useMotionValue(fraction);
  useEffect(() => {
    const from = f.get();
    // Shortest way round, so a car crossing the line does not lap backwards.
    let to = fraction;
    while (to - from > 0.5) to -= 1;
    while (from - to > 0.5) to += 1;
    if (reduce) {
      f.set(to);
      return;
    }
    const c = animate(f, to, { duration: 0.6, ease: [0.25, 1, 0.5, 1] });
    return () => c.stop();
  }, [fraction, f, reduce]);
  return f;
}

function useXY(points: [number, number][], f: MotionValue<number>) {
  const x = useTransform(f, (v) => pointAt(points, v)[0]);
  const y = useTransform(f, (v) => pointAt(points, v)[1]);
  return { x, y };
}

const Car = memo(function Car({
  driver,
  points,
  fraction,
  color,
  focused,
  pos,
  onFocus,
  k,
}: {
  k: number;
  driver: string;
  points: [number, number][];
  fraction: number;
  color: string;
  focused: boolean;
  pos?: number;
  onFocus: (d: string) => void;
}) {
  const f = useGlide(fraction);
  const { x, y } = useXY(points, f);
  return (
    <m.g style={{ x, y }} className="cursor-pointer" onClick={() => onFocus(driver)}>
      <title>{`P${pos} ${driver}`}</title>
      {focused && <circle r={21 * k} fill="none" stroke="var(--drv)" strokeWidth={3.5 * k} />}
      <circle r={(focused ? 14 : 10.5) * k} fill={color} stroke="var(--tarmac)" strokeWidth={3 * k} />
      {focused && (
        <text
          x={26 * k}
          dy="0.35em"
          className="fill-text font-semibold"
          style={{ fontSize: 26 * Math.max(k, 1.25) }}
          stroke="var(--tarmac)"
          strokeWidth={7 * k}
          paintOrder="stroke"
        >
          {driver}
        </text>
      )}
    </m.g>
  );
});

function SafetyCar({ points, fraction, label }: { points: [number, number][]; fraction: number; label: string }) {
  const f = useGlide(fraction);
  const { x, y } = useXY(points, f);
  return (
    <m.g style={{ x, y }}>
      <title>{label === "VSC" ? "Virtual safety car" : "Safety car"}</title>
      <rect x="-22" y="-13" width="44" height="26" rx="3" fill="var(--flag-yellow)" />
      <text textAnchor="middle" dy="0.36em" className="text-[17px] font-bold" fill="#10202b">
        {label}
      </text>
    </m.g>
  );
}
