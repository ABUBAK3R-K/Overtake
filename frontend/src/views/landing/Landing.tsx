import { useWindowVirtualizer } from "@tanstack/react-virtual";
import { Moon, Search, Sun } from "lucide-react";
import { useReducedMotion } from "motion/react";
import * as m from "motion/react-m";
import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { FlagGlyph } from "@/components/f1/TrackStatus";
import { Wordmark } from "@/components/shell/Rail";
import { placeName } from "@/components/shell/TopBar";
import { Segmented } from "@/components/Segmented";
import { HERO, MOMENTS } from "@/copy/moments";
import { useDriverColors } from "@/lib/drivers";
import { useLibrary, useTrack, type LibraryRace } from "@/lib/queries";
import { cn } from "@/lib/utils";
import { useReplay } from "@/state/store";

const href = (raceId: string, lap: number, driver?: string) =>
  `/${raceId}/race?lap=${lap}&engine=search&model=baseline${driver ? `&driver=${driver}` : ""}`;

const pathOf = (pts: [number, number][]) => `M${pts.map((p) => p.join(" ")).join("L")}Z`;

function viewBoxOf(pts: [number, number][], pad = 30) {
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs) - pad;
  const y0 = Math.min(...ys) - pad;
  return `${x0} ${y0} ${Math.max(...xs) - x0 + pad} ${Math.max(...ys) - y0 + pad}`;
}

function Silhouette({ pts, className }: { pts?: [number, number][] | null; className?: string }) {
  if (!pts?.length) return <span aria-hidden className={cn("inline-block", className)} />;
  return (
    <svg viewBox={viewBoxOf(pts)} className={className} aria-hidden>
      <path d={pathOf(pts)} fill="none" stroke="currentColor" strokeWidth={34} strokeLinejoin="round" />
    </svg>
  );
}

export default function Landing() {
  const theme = useReplay((s) => s.theme);
  const setTheme = useReplay((s) => s.setTheme);
  const { data: library, isError, error } = useLibrary();
  return (
    <div className="min-h-dvh bg-tarmac">
      <header className="mx-auto flex max-w-6xl items-center gap-3 px-4 pt-5 md:px-8">
        <Wordmark />
        <span className="text-[17px] font-semibold tracking-[-0.01em]">Overtake</span>
        <button
          type="button"
          onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          aria-label={theme === "dark" ? "Switch to the light theme" : "Switch to the dark theme"}
          className="ml-auto inline-flex size-9 items-center justify-center rounded-[6px] text-text-2 hover:bg-raised hover:text-text"
        >
          {theme === "dark" ? <Sun className="size-[18px]" /> : <Moon className="size-[18px]" />}
        </button>
      </header>
      <main id="main" className="mx-auto max-w-6xl px-4 pb-24 md:px-8">
        <Hero />
        <Moments library={library} />
        {isError ? (
          <p className="py-8 text-text-2">The race list did not load: {(error as Error).message}</p>
        ) : (
          <Library library={library} />
        )}
      </main>
    </div>
  );
}

/** index.html paints the headline before JavaScript runs; fading it in again would blink it out and back. */
const STATIC_SHELL = typeof document !== "undefined" && document.getElementById("root")?.hasAttribute("data-static-shell");

/** The one orchestrated entrance (brief §7, item 1): the circuit draws, then the board lands. */
function Hero() {
  const reduce = useReducedMotion();
  const track = useTrack(HERO.raceId);
  const colors = useDriverColors(HERO.raceId);
  const pts = track.data?.points;
  const t = (delay: number) => (reduce ? { duration: 0 } : { duration: 0.45, delay, ease: [0.25, 1, 0.5, 1] as const });
  return (
    <section className="grid items-center gap-10 py-12 md:py-20 lg:grid-cols-[minmax(0,1fr)_minmax(0,30rem)]">
      <div>
        <m.h1
          initial={reduce || STATIC_SHELL ? false : { opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={t(0)}
          className="max-w-[24ch] text-[34px] leading-[1.12] font-semibold tracking-[-0.02em] text-balance md:text-[44px]"
        >
          Replay any Formula 1 race since 2018, stop on any lap, and hear what an AI race engineer would call.
        </m.h1>
        <m.p initial={reduce || STATIC_SHELL ? false : { opacity: 0 }} animate={{ opacity: 1 }} transition={t(0.15)} className="mt-4 max-w-[56ch] text-[15px] text-text-2">
          It never shows you what had not happened yet. When you want to know whether the call was right, you can reveal it.
        </m.p>
        <m.div initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }} transition={t(1.1)} className="mt-7">
          <Link
            to={href(HERO.raceId, HERO.lap, HERO.driver)}
            className="inline-flex h-11 items-center rounded-[6px] bg-primary px-5 text-[15px] font-semibold text-primary-foreground hover:opacity-90"
          >
            Start with Bahrain 2023, lap {HERO.lap}
          </Link>
        </m.div>
      </div>
      <div className="relative">
        <svg viewBox={pts ? viewBoxOf(pts, 40) : "0 0 1000 1000"} className="block aspect-square w-full max-w-md text-gantry lg:ml-auto" aria-hidden>
          {pts && (
            <m.path
              d={pathOf(pts)}
              fill="none"
              stroke="currentColor"
              strokeWidth={24}
              strokeLinejoin="round"
              initial={reduce ? false : { pathLength: 0 }}
              animate={{ pathLength: 1 }}
              transition={reduce ? { duration: 0 } : { duration: 1.1, ease: [0.45, 0, 0.2, 1] }}
            />
          )}
        </svg>
        <m.div
          initial={reduce ? false : { opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={t(0.85)}
          className="relative -mt-28 ml-auto w-[88%] max-w-sm bg-call-bg p-5 pl-7 text-call-ink"
        >
          <span aria-hidden className="absolute inset-y-0 left-0 w-1.5" style={{ background: colors[HERO.driver]?.onCall ?? "var(--call-ink-2)" }} />
          <div className="flex items-baseline justify-between t-small text-call-ink-2">
            <span>Bahrain 2023, Verstappen leading</span>
            <span className="t-condensed text-[15px] font-semibold text-call-ink">Lap {HERO.lap}</span>
          </div>
          <p className="mt-2 font-serif text-[22px] leading-[1.25]" style={{ fontVariationSettings: '"opsz" 24' }}>
            {HERO.question}
          </p>
          <p className="mt-3 t-small text-call-ink-2">Open the lap to hear the call from three different engines.</p>
        </m.div>
      </div>
    </section>
  );
}

function Moments({ library }: { library?: LibraryRace[] }) {
  const navigate = useNavigate();
  return (
    <section aria-labelledby="moments" className="border-t border-gantry py-8">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="moments" className="t-section">Start with a moment</h2>
        <p className="t-small text-text-2">Where in each race the moment falls, start to flag</p>
      </div>
      <ol className="flex flex-col">
        {MOMENTS.map((m) => {
          const r = library?.find((x) => x.race_id === m.raceId);
          const total = r?.total_laps ?? m.totalLaps;
          return (
            <li key={m.raceId} className="border-t border-gantry/70 first:border-t-0">
              <button
                type="button"
                onClick={() => navigate(href(m.raceId, m.lap, m.driver))}
                className="grid w-full grid-cols-[3rem_minmax(0,1fr)] items-center gap-x-4 gap-y-2 py-3 text-left hover:bg-raised/50 md:grid-cols-[3rem_11rem_minmax(0,1fr)_minmax(0,22rem)]"
              >
                <Silhouette pts={r?.silhouette} className="size-12 text-text-2" />
                <span>
                  <span className="block font-semibold">{placeName(m.raceId)} {m.raceId.slice(0, 4)}</span>
                  <span className="t-condensed text-text-2">Lap {m.lap} of {total}</span>
                </span>
                <span className="col-span-2 md:col-span-1">{m.question}</span>
                <span aria-hidden className="relative col-span-2 hidden h-5 md:col-span-1 md:block">
                  <span className="absolute inset-x-0 top-1/2 h-px bg-gantry" />
                  <span className="absolute top-1/2 h-1.5 -translate-y-1/2 rounded-[1px] bg-text-2" style={{ left: 0, width: `${(m.lap / total) * 100}%` }} />
                  <span className="absolute top-0 h-5 w-[3px] -translate-x-1/2 bg-text" style={{ left: `${(m.lap / total) * 100}%` }} />
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function factLine(r: LibraryRace) {
  const parts = [r.wet ? "Wet race" : r.mixed ? "Mixed conditions" : "Dry"];
  const sc = r.sc_deployments ?? 0;
  const vsc = r.vsc_deployments ?? 0;
  if (sc) parts.push(`${sc} safety car${sc > 1 ? "s" : ""}`);
  if (vsc) parts.push(`${vsc} virtual safety car${vsc > 1 ? "s" : ""}`);
  if (!sc && !vsc) parts.push("no safety car");
  if ((r.red_flag_laps ?? 0) > 0) parts.push("a red flag");
  parts.push(`${r.pit_stops} pit stops`);
  return parts.join(", ");
}

type Filter = "wet" | "sc" | "red";

/** Era ids come from the API (configs/eras): older seasons, ground effect, 2026 regulations. */
const ERA_LABEL: Record<string, string> = { pre_2022: "2018 to 2021", ground_effect: "2022 to 2025", reg_2026: "2026 rules" };
const eraLabel = (r: LibraryRace) => ERA_LABEL[r.era ?? ""] ?? "";

function Badge({ children, title, className }: { children: React.ReactNode; title?: string; className?: string }) {
  return (
    <span title={title} className={cn("rounded-[3px] border border-edge/60 px-1.5 whitespace-nowrap", className)}>
      {children}
    </span>
  );
}

function Library({ library }: { library?: LibraryRace[] }) {
  const navigate = useNavigate();
  const [q, setQ] = useState("");
  const [season, setSeason] = useState("all");
  const [era, setEra] = useState("all");
  const [format, setFormat] = useState("all");
  const [filters, setFilters] = useState<Filter[]>([]);
  const seasons = useMemo(() => [...new Set((library ?? []).map((r) => r.season))].sort((a, b) => b - a), [library]);
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return (library ?? [])
      .filter((r) => season === "all" || String(r.season) === season)
      .filter((r) => era === "all" || r.era === era)
      .filter((r) => format === "all" || (r.format ?? "race") === format)
      .filter((r) => !filters.includes("wet") || r.wet || r.mixed)
      .filter((r) => !filters.includes("sc") || (r.sc_deployments ?? 0) + (r.vsc_deployments ?? 0) > 0)
      .filter((r) => !filters.includes("red") || (r.red_flag_laps ?? 0) > 0)
      .filter((r) => !needle || `${placeName(r.race_id)} ${r.event_name} ${r.circuit} ${r.season}`.toLowerCase().includes(needle))
      // within a weekend the sprint comes before the Grand Prix
      .sort((a, b) => b.season - a.season || a.round - b.round || Number(b.format === "sprint") - Number(a.format === "sprint"));
  }, [library, q, season, era, format, filters]);
  const listRef = useRef<HTMLDivElement>(null);
  const [scrollMargin, setScrollMargin] = useState(0);
  // The list sits far down the page; the window virtualizer must know its offset or it culls rows as you scroll.
  useLayoutEffect(() => {
    const measure = () => setScrollMargin((listRef.current?.getBoundingClientRect().top ?? 0) + window.scrollY);
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [rows.length, library]);
  const v = useWindowVirtualizer({ count: rows.length, estimateSize: () => 64, overscan: 8, scrollMargin });
  const toggle = (f: Filter) => setFilters((fs) => (fs.includes(f) ? fs.filter((x) => x !== f) : [...fs, f]));

  return (
    <section aria-labelledby="library" className="border-t border-gantry py-8">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="library" className="t-section">Every race</h2>
        <p className="t-small text-text-2">{library ? `${rows.length} of ${library.length} races` : "Loading the race list…"}</p>
      </div>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <label className="relative">
          <span className="sr-only">Find a race</span>
          <Search aria-hidden className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-text-2" />
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Find a race, circuit or year"
            className="h-9 w-64 rounded-[6px] border border-edge/60 bg-transparent pr-3 pl-8 placeholder:text-text-2"
          />
        </label>
        <div className="max-w-full overflow-x-auto">
          <Segmented
            label="Season"
            value={season}
            onChange={setSeason}
            options={[{ value: "all", label: "All seasons" }, ...seasons.map((s) => ({ value: String(s), label: String(s) }))]}
          />
        </div>
        <div className="max-w-full overflow-x-auto">
          <Segmented
            label="Regulations"
            value={era}
            onChange={setEra}
            options={[
              { value: "all", label: "All eras" },
              { value: "reg_2026", label: ERA_LABEL.reg_2026 },
              { value: "ground_effect", label: ERA_LABEL.ground_effect },
              { value: "pre_2022", label: ERA_LABEL.pre_2022 },
            ]}
          />
        </div>
        <div className="max-w-full overflow-x-auto">
          <Segmented
            label="Session"
            value={format}
            onChange={setFormat}
            options={[
              { value: "all", label: "Races and sprints" },
              { value: "race", label: "Races" },
              { value: "sprint", label: "Sprints" },
            ]}
          />
        </div>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Conditions">
          {(
            [
              ["wet", "Wet or mixed"],
              ["sc", "Safety car"],
              ["red", "Red flag"],
            ] as [Filter, string][]
          ).map(([f, label]) => (
            <button
              key={f}
              type="button"
              aria-pressed={filters.includes(f)}
              onClick={() => toggle(f)}
              className={cn(
                "inline-flex h-8 items-center gap-1.5 rounded-[6px] border px-2.5 text-[13px] font-medium",
                filters.includes(f) ? "border-text bg-text text-tarmac" : "border-edge/60 hover:bg-raised",
              )}
            >
              {f === "sc" && <FlagGlyph kind="yellow" />}
              {f === "red" && <FlagGlyph kind="red" />}
              {label}
            </button>
          ))}
        </div>
      </div>
      {library && rows.length === 0 ? (
        <p className="py-8 text-text-2">No race matches. Clear a filter or try another name.</p>
      ) : (
        <div ref={listRef} role="list" className="relative" style={{ height: v.getTotalSize() }}>
          {v.getVirtualItems().map((item) => {
            const r = rows[item.index];
            return (
              <div
                key={r.race_id}
                role="listitem"
                className="absolute inset-x-0 top-0"
                style={{ transform: `translateY(${item.start - v.options.scrollMargin}px)`, height: 64 }}
              >
                <button
                  type="button"
                  onClick={() => navigate(href(r.race_id, 1))}
                  className="grid h-full w-full grid-cols-[2.5rem_minmax(0,1fr)_auto] items-center gap-x-4 border-t border-gantry/70 text-left hover:bg-raised/50 md:grid-cols-[2.5rem_14rem_minmax(0,1fr)_auto]"
                >
                  <Silhouette pts={r.silhouette} className="size-10 text-text-2" />
                  <span className="min-w-0">
                    <span className="block truncate font-semibold">
                      {placeName(r.race_id)} {r.season}
                    </span>
                    <span className="block truncate t-small text-text-2">
                      {r.circuit}, {r.total_laps} laps{r.format === "sprint" ? ", sprint" : ""}
                    </span>
                  </span>
                  <span className="hidden min-w-0 truncate text-text-2 md:block">{r.why ?? factLine(r)}</span>
                  <span className="flex items-center gap-2 pr-1 t-small text-text-2">
                    {r.format === "sprint" && <Badge className="border-text/60 font-semibold text-text">Sprint</Badge>}
                    {r.new_circuit && <Badge title="No earlier Formula 1 data for this circuit in the library">New circuit</Badge>}
                    {r.has_telemetry === false && (
                      <Badge className="hidden md:inline" title="Per-lap telemetry is not ingested for this session">No telemetry</Badge>
                    )}
                    {eraLabel(r) && <Badge className="hidden lg:inline">{eraLabel(r)}</Badge>}
                    {(r.wet || r.mixed) && <Badge>{r.wet ? "Wet" : "Mixed"}</Badge>}
                    {(r.sc_deployments ?? 0) > 0 && (
                      <span className="inline-flex items-center gap-1"><FlagGlyph kind="yellow" /> {r.sc_deployments}</span>
                    )}
                    {(r.red_flag_laps ?? 0) > 0 && <FlagGlyph kind="red" />}
                  </span>
                </button>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
