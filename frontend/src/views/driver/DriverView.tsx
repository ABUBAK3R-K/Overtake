import {
  createColumnHelper,
  createSortedRowModel,
  FlexRender,
  rowSortingFeature,
  sortFn_basic,
  tableFeatures,
  useTable,
} from "@tanstack/react-table";
import { ArrowDown, ArrowUp } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { Section, ViewHeader } from "@/components/ViewParts";
import { fixed } from "@/lib/format";
import { useCornerAnalysis, useFrame, useTelemetryTrace, useTrack, type CornerRow, type TelemetryTrace } from "@/lib/queries";
import type { TrackOutline } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useReplay } from "@/state/store";

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const turn = (label: string | number) => (/^\d+[A-Z]?$/.test(String(label)) ? `Turn ${label}` : String(label));

function useElapsed(active: boolean) {
  const [s, setS] = useState(0);
  useEffect(() => {
    if (!active) return setS(0);
    const t0 = performance.now();
    const t = window.setInterval(() => setS(Math.floor((performance.now() - t0) / 1000)), 500);
    return () => window.clearInterval(t);
  }, [active]);
  return s;
}

export default function DriverView() {
  const { raceId, lap, driver, playing } = useReplay();
  const { data: frame } = useFrame(raceId, lap);
  const ready = !playing && !!frame && frame.lap === lap;
  const trace = useTelemetryTrace(raceId, driver, lap, ready);
  const corners = useCornerAnalysis(raceId, driver, lap, ready && (trace.isSuccess || trace.isError));
  const track = useTrack(raceId);
  const elapsed = useElapsed(trace.isFetching);
  const [cursor, setCursor] = useState<number | null>(null); // distance in metres, shared by map and traces

  const t = trace.data;
  const lost = t ? t.delta_s[t.delta_s.length - 1] : undefined;
  const byLoss = corners.data ? [...corners.data.corners].sort((a, b) => b.time_lost_s - a.time_lost_s) : [];
  const worst = byLoss[0]?.time_lost_s > 0 ? byLoss[0] : undefined;
  const bestGain = byLoss[byLoss.length - 1]?.time_lost_s < 0 ? byLoss[byLoss.length - 1] : undefined;

  return (
    <div className="pb-8">
      <ViewHeader
        title={driver ? `${driver}'s lap ${lap}, corner by corner` : "Corner by corner"}
        sub={
          t
            ? `Against ${t.benchmark_driver}'s lap ${t.benchmark_lap}, the fastest lap set so far. Purple on the map is where ${t.driver} was quicker.`
            : "This lap against the fastest lap set so far, from the car's own speed, throttle and brake data."
        }
      />
      {trace.isError ? (
        <TelemetryError message={(trace.error as Error).message} />
      ) : !t ? (
        <div className="px-4 py-8 md:px-6">
          <p className="font-semibold">{ready ? "Loading this race's telemetry" : "Pause the replay to analyse this lap."}</p>
          {ready && (
            <p className="mt-1 text-text-2">
              Read from the FastF1 cache. The first lap of a race takes about half a minute; later laps are quick. {elapsed} s so far.
            </p>
          )}
        </div>
      ) : (
        <>
          <p className="border-b border-gantry px-4 py-4 text-[15px] md:px-6">
            {lost != null &&
              (Math.abs(lost) < 0.05
                ? `${t.driver} matched the benchmark to within five hundredths over the lap.`
                : lost > 0
                  ? `${t.driver} lost ${fixed(lost, 2)} seconds to ${t.benchmark_driver} over the lap.`
                  : `${t.driver} was ${fixed(-lost, 2)} seconds quicker than ${t.benchmark_driver} over the lap.`)}
            {worst && ` The biggest loss in a corner was at ${turn(worst.corner_label)} (${fixed(worst.time_lost_s, 2)} s)`}
            {bestGain && `${worst ? "; the biggest gain" : " The biggest gain in a corner was"} at ${turn(bestGain.corner_label)} (${fixed(-bestGain.time_lost_s, 2)} s)`}
            {(worst || bestGain) && ". Corners leave out the straights, so they need not add up to the lap."}
          </p>
          <div className="grid border-b border-gantry xl:grid-cols-[minmax(0,1fr)_minmax(26rem,34rem)]">
            <Section title="Where the time went" aside="Purple: quicker. Grey, thicker: slower." className="border-b-0 xl:border-r">
              {track.data ? (
                <DeltaMap track={track.data} trace={t} cursor={cursor} onCursor={setCursor} />
              ) : (
                <p className="text-text-2">No circuit outline for this race.</p>
              )}
            </Section>
            <Section title="Corner table" aside="Click a heading to sort" className="border-b-0">
              {corners.data ? (
                <CornerTable rows={corners.data.corners} />
              ) : corners.isError ? (
                <p className="text-text-2">{(corners.error as Error).message}</p>
              ) : (
                <p className="text-text-2">Working out each corner…</p>
              )}
            </Section>
          </div>
          <Section title="Speed, throttle, brake and gear over the lap" aside={`${t.driver} in colour, ${t.benchmark_driver} in grey. Hover to compare.`}>
            <Traces trace={t} cursor={cursor} onCursor={setCursor} />
          </Section>
        </>
      )}
    </div>
  );
}

function TelemetryError({ message }: { message: string }) {
  const noCache = /cache|No such file|not found|offline/i.test(message);
  return (
    <div className="max-w-[70ch] px-4 py-8 md:px-6">
      <p className="font-semibold">
        {/^No car telemetry/.test(message) ? "Car telemetry is not available for this race." : "The telemetry for this lap did not load."}
      </p>
      <p className="mt-1 text-text-2">{message}</p>
      {noCache && (
        <p className="mt-3 text-text-2">
          This view reads the FastF1 cache in <code className="text-text">data/cache</code>, which the Docker image does not
          include. Mount it as <code className="text-text">docker-compose.yml</code> does, then reload.
        </p>
      )}
    </div>
  );
}

/** The circuit coloured by where the lap gained or lost against the benchmark. */
function DeltaMap({ track, trace, cursor, onCursor }: { track: TrackOutline; trace: TelemetryTrace; cursor: number | null; onCursor: (d: number | null) => void }) {
  const svgRef = useRef<SVGSVGElement>(null);
  const n = track.points.length;
  const L = trace.length_m;
  const deltaAt = (d: number) => {
    const i = Math.min(trace.distance.length - 1, Math.max(0, Math.round((d / L) * (trace.distance.length - 1))));
    return trace.delta_s[i];
  };
  const segs = useMemo(() => {
    const out: { d: string; gain: boolean; rate: number }[] = [];
    const step = 4;
    for (let i = 0; i < n; i += step) {
      const j = Math.min(n, i + step);
      const d0 = (i / n) * L;
      const d1 = (j / n) * L;
      const change = deltaAt(d1) - deltaAt(d0);
      const pts = track.points.slice(i, j + 1);
      if (j === n) pts.push(track.points[0]);
      out.push({ d: `M${pts.map((p) => p.join(" ")).join("L")}`, gain: change < 0, rate: Math.abs(change) / Math.max(1, d1 - d0) });
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [track, trace]);
  const maxRate = Math.max(1e-6, ...segs.filter((s) => !s.gain).map((s) => s.rate));
  const xs = track.points.map((p) => p[0]);
  const ys = track.points.map((p) => p[1]);
  const pad = 40;
  const vb = [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) - Math.min(...xs) + 2 * pad, Math.max(...ys) - Math.min(...ys) + 2 * pad];
  const cur = cursor != null ? track.points[Math.min(n - 1, Math.round((cursor / L) * n))] : null;

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current!;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    let best = 0;
    let bd = Infinity;
    track.points.forEach(([x, y], i) => {
      const dd = (x - p.x) ** 2 + (y - p.y) ** 2;
      if (dd < bd) (bd = dd), (best = i);
    });
    onCursor(bd < 60 ** 2 ? (best / n) * L : null);
  };

  return (
    <svg
      ref={svgRef}
      viewBox={vb.join(" ")}
      className="block h-auto max-h-[440px] w-full"
      role="img"
      aria-label="Circuit map coloured by where the lap gained or lost time against the benchmark"
      onPointerMove={onMove}
      onPointerLeave={() => onCursor(null)}
    >
      <path d={`M${track.points.map((p) => p.join(" ")).join("L")}Z`} fill="none" stroke="var(--gantry)" strokeWidth={20} strokeLinejoin="round" />
      {segs.map((s, i) => (
        <path
          key={i}
          d={s.d}
          fill="none"
          strokeLinecap="round"
          stroke={s.gain ? "var(--purple-ink)" : "var(--text-2)"}
          strokeWidth={s.gain ? 7 : 4 + 10 * (s.rate / maxRate)}
        />
      ))}
      {cur && <circle cx={cur[0]} cy={cur[1]} r={12} fill="var(--drv)" stroke="var(--tarmac)" strokeWidth={4} />}
    </svg>
  );
}

const features = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  sortFns: { basic: sortFn_basic },
});
const col = createColumnHelper<typeof features, CornerRow>();
const signed = (v: number | undefined, d: number, unit: string) =>
  v == null || Number.isNaN(v) ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}${unit}`;

const columns = col.columns([
  col.accessor("corner_number", { header: "Corner", cell: (c) => turn(c.row.original.corner_label), sortFn: "basic" }),
  col.accessor("time_lost_s", { header: "Time lost", cell: (c) => signed(c.getValue(), 3, " s"), sortFn: "basic" }),
  col.accessor("min_speed_delta_kmh", { header: "Slowest point", cell: (c) => signed(c.getValue(), 1, " km/h"), sortFn: "basic" }),
  col.accessor("throttle_delta_pct", { header: "Throttle", cell: (c) => signed(c.getValue(), 1, " pts"), sortFn: "basic" }),
  col.accessor("brake_point_delta_m", { header: "Brakes", cell: (c) => signed(c.getValue(), 1, " m"), sortFn: "basic" }),
]);

function CornerTable({ rows }: { rows: CornerRow[] }) {
  const table = useTable({ features, columns, data: rows, initialState: { sorting: [] } });
  return (
    <div className="max-h-[440px] overflow-y-auto" tabIndex={0} aria-label="Corner table">
      <table className="w-full border-collapse text-[13.5px]">
        <thead className="sticky top-0 bg-tarmac">
          {table.getHeaderGroups().map((hg) => (
            <tr key={hg.id} className="border-b border-gantry">
              {hg.headers.map((h, i) => {
                const sorted = h.column.getIsSorted();
                return (
                  <th key={h.id} scope="col" aria-sort={sorted === "asc" ? "ascending" : sorted === "desc" ? "descending" : "none"} className={cn("py-1.5 font-medium text-text-2", i ? "text-right" : "text-left")}>
                    <button type="button" onClick={h.column.getToggleSortingHandler()} className="inline-flex items-center gap-1 hover:text-text">
                      <FlexRender header={h} />
                      {sorted === "asc" ? <ArrowUp className="size-3" /> : sorted === "desc" ? <ArrowDown className="size-3" /> : null}
                    </button>
                  </th>
                );
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((r) => (
            <tr key={r.id} className="border-b border-gantry/60">
              {r.getAllCells().map((c, i) => (
                <td key={c.id} className={cn("t-condensed py-1.5", i ? "text-right" : "text-left", i === 1 && (c.getValue() as number) < 0 && "text-purple-ink")}>
                  <FlexRender cell={c} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 t-small text-text-2">Positive time lost means slower than the benchmark. Speed is at the slowest point of the corner.</p>
    </div>
  );
}

const CHANNELS: { key: "speed" | "throttle" | "brake" | "gear" | "delta"; label: string; unit: string; h: number }[] = [
  { key: "speed", label: "Speed", unit: "km/h", h: 150 },
  { key: "throttle", label: "Throttle", unit: "%", h: 90 },
  { key: "brake", label: "Brake", unit: "", h: 60 },
  { key: "gear", label: "Gear", unit: "", h: 80 },
  { key: "delta", label: "Gap to benchmark", unit: "s", h: 100 },
];

/** Dense traces on canvas (uPlot), one shared cursor across all of them and the map. */
function Traces({ trace, cursor, onCursor }: { trace: TelemetryTrace; cursor: number | null; onCursor: (d: number | null) => void }) {
  const wrap = useRef<HTMLDivElement>(null);
  const plots = useRef<uPlot[]>([]);
  const theme = useReplay((s) => s.theme);
  const driver = useReplay((s) => s.driver);
  const onCursorRef = useRef(onCursor);
  onCursorRef.current = onCursor;

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    el.innerHTML = "";
    const drv = css("--drv");
    const bench = css("--text-2");
    const grid = css("--gantry");
    const text = css("--text-2");
    const width = el.clientWidth;
    const sync = uPlot.sync("trace");
    const x = trace.distance;
    plots.current = CHANNELS.map((ch) => {
      const holder = document.createElement("div");
      holder.className = "mb-3";
      const title = document.createElement("div");
      title.className = "t-small text-text-2 mb-1";
      title.textContent = `${ch.label}${ch.unit ? `, ${ch.unit}` : ""}`;
      holder.append(title);
      el.append(holder);
      const data: uPlot.AlignedData =
        ch.key === "delta" ? [x, trace.delta_s] : [x, trace.lap_driver[ch.key], trace.lap_benchmark[ch.key]];
      const opts: uPlot.Options = {
        width,
        height: ch.h,
        legend: { show: false },
        cursor: { sync: { key: sync.key }, points: { show: false }, drag: { x: false, y: false } },
        scales: { x: { time: false } },
        axes: [
          {
            stroke: text,
            grid: { stroke: grid, width: 1 },
            ticks: { show: false },
            size: ch.key === "delta" ? 30 : 6,
            // Distance labels once, under the last chart; the others share its grid.
            values: (_u, v) => v.map((d) => (ch.key === "delta" ? `${(d / 1000).toFixed(1)} km` : "")),
          },
          { stroke: text, grid: { stroke: grid, width: 1 }, ticks: { show: false }, size: 46, font: "11px Instrument Sans Variable" },
        ],
        series:
          ch.key === "delta"
            ? [{}, { stroke: drv, width: 1.75, fill: undefined }]
            : [{}, { stroke: drv, width: 1.5 }, { stroke: bench, width: 1.25, dash: [4, 3] }],
        hooks: {
          setCursor: [
            (u) => {
              const idx = u.cursor.idx;
              onCursorRef.current(idx == null ? null : x[idx]);
            },
          ],
        },
      };
      const p = new uPlot(opts, data, holder);
      return p;
    });
    const ro = new ResizeObserver(() => plots.current.forEach((p) => p.setSize({ width: el.clientWidth, height: p.height })));
    ro.observe(el);
    return () => {
      ro.disconnect();
      plots.current.forEach((p) => p.destroy());
      plots.current = [];
    };
  }, [trace, theme, driver]);

  // The map moves the cursor too.
  useEffect(() => {
    const p = plots.current[0];
    if (!p || cursor == null) return;
    const left = p.valToPos(cursor, "x");
    if (Math.abs((p.cursor.left ?? -1) - left) > 1) p.setCursor({ left, top: 10 });
  }, [cursor]);

  return (
    <figure>
      <div ref={wrap} aria-hidden />
      <figcaption className="sr-only">
        Speed, throttle, brake, gear and the running gap over the lap for {trace.driver} against {trace.benchmark_driver}. The
        corner table above lists the same comparison in words.
      </figcaption>
    </figure>
  );
}
