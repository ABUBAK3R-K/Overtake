import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { useShortcuts } from "@/components/shell/shortcuts";
import { LapTimeline } from "@/components/shell/LapTimeline";
import { Rail, TabBar } from "@/components/shell/Rail";
import { TopBar } from "@/components/shell/TopBar";
import { markTourSeen, tourSeen } from "@/components/shell/tour-seen";
import { neutralAccent, useDriverColors } from "@/lib/drivers";
import { useBackfillFrames, useFrame, useRaces } from "@/lib/queries";
import type { ViewId } from "@/lib/types";
import { useReplay } from "@/state/store";
import { useUrlSync } from "@/state/url-sync";
import { RaceView } from "@/views/race/RaceView";

// Dialogs and the tour load the first time they are opened, not with the page.
const HelpSheet = lazy(() => import("@/components/shell/HelpSheet").then((m) => ({ default: m.HelpSheet })));
const CommandPalette = lazy(() => import("@/components/shell/Keyboard").then((m) => ({ default: m.CommandPalette })));
const ShortcutsDialog = lazy(() => import("@/components/shell/Keyboard").then((m) => ({ default: m.ShortcutsDialog })));
const Tour = lazy(() => import("@/components/shell/Tour").then((m) => ({ default: m.Tour })));

const StrategyView = lazy(() => import("@/views/strategy/StrategyView"));
const SimulationView = lazy(() => import("@/views/simulation/SimulationView"));
const TyreView = lazy(() => import("@/views/tyre/TyreView"));
const DriverView = lazy(() => import("@/views/driver/DriverView"));
const ModelView = lazy(() => import("@/views/model/ModelView"));

const VIEW_COMPONENTS: Record<ViewId, React.ComponentType> = {
  race: RaceView,
  strategy: StrategyView,
  simulation: SimulationView,
  tyre: TyreView,
  driver: DriverView,
  model: ModelView,
};

export function Shell() {
  useUrlSync();
  const { raceId, lap, view, driver, playing, speed, theme } = useReplay();
  const [palette, setPalette] = useState(false);
  const [shortcuts, setShortcuts] = useState(false);
  const [help, setHelp] = useState(false);
  const [tour, setTour] = useState(false);
  // Mount each lazy overlay once it has been opened, and keep it mounted for its exit animation.
  const mounted = useRef({ palette: false, shortcuts: false, help: false, tour: false });
  const m = mounted.current;
  const [warm, setWarm] = useState(false); // palette mounted closed once idle, so Ctrl+K needs no Suspense round trip
  const used = { palette: palette || m.palette || warm, shortcuts: shortcuts || m.shortcuts, help: help || m.help, tour: tour || m.tour };
  useEffect(() => {
    Object.assign(mounted.current, used);
  });
  const openers = useMemo(() => ({ palette: () => setPalette(true), shortcuts: () => setShortcuts(true) }), []);
  useShortcuts(openers);

  const { data: races } = useRaces();
  const { data: frame } = useFrame(raceId, lap);
  useBackfillFrames(raceId, lap);
  const colors = useDriverColors(raceId);

  // Total laps come from the race list, which is known before the start.
  useEffect(() => {
    const r = races?.find((x) => x.race_id === raceId);
    if (r) useReplay.getState().setTotalLaps(r.total_laps);
  }, [races, raceId]);

  // No driver in the URL: follow whoever is leading on this lap.
  useEffect(() => {
    if (!frame || frame.race_id !== raceId) return;
    const s = useReplay.getState();
    if (!s.driver || !(s.driver in frame.positions || s.driver in (frame.retired ?? {}))) {
      const leader = Object.entries(frame.positions).sort((a, b) => a[1] - b[1])[0]?.[0];
      if (leader) s.hydrate({ driver: leader });
    }
  }, [frame, raceId]);

  // The interactive accent is the focus driver's team colour (plan 3.4).
  useEffect(() => {
    const c = driver ? colors[driver] : undefined;
    const root = document.documentElement.style;
    root.setProperty("--drv", c?.color ?? neutralAccent(theme));
    root.setProperty("--drv-call", c?.onCall ?? "var(--call-ink-2)");
  }, [driver, colors, theme]);

  // Playback: one lap per tick. The next lap is requested on the tick that
  // moves to it, never earlier (spoiler boundary).
  useEffect(() => {
    if (!playing) return;
    const t = window.setInterval(() => {
      const s = useReplay.getState();
      if (s.totalLaps && s.lap >= s.totalLaps) s.setPlaying(false);
      else s.stepLap(1);
    }, Math.max(250, 1000 / speed));
    return () => window.clearInterval(t);
  }, [playing, speed]);

  // Fetch the overlay chunks once the page is idle, so Ctrl+K opens instantly
  // without their code being part of the first load.
  useEffect(() => {
    const load = () => {
      void import("@/components/shell/Keyboard").then(() => setWarm(true));
      void import("@/components/shell/HelpSheet");
      void import("@/components/shell/Tour");
    };
    const w = window as Window & { requestIdleCallback?: (cb: () => void) => number };
    if (w.requestIdleCallback) w.requestIdleCallback(load);
    else window.setTimeout(load, 2000);
  }, []);

  // First visit: offer the tour (brief §5), without covering the race uninvited.
  const [offer, setOffer] = useState(() => !tourSeen());

  const View = VIEW_COMPONENTS[view];

  return (
    <div className="grid h-dvh grid-cols-1 grid-rows-[auto_auto_1fr] bg-tarmac md:grid-cols-[56px_1fr] lg:grid-cols-[68px_1fr]">
      <div className="row-span-3 hidden md:block">
        <Rail />
      </div>
      <TopBar onHelp={() => setHelp(true)} />
      <LapTimeline />
      <main id="main" className="min-h-0 overflow-y-auto pb-16 md:pb-0">
        <Suspense fallback={null}>
          <View />
        </Suspense>
      </main>
      <TabBar />
      <LapAnnouncer />
      {offer && !tour && (
        <aside
          aria-label="Guided tour"
          className="fixed right-3 bottom-[4.5rem] left-3 z-40 rounded-[6px] bg-raised p-4 shadow-float sm:left-auto sm:w-80 md:right-5 md:bottom-5"
        >
          <p className="font-semibold">New here?</p>
          <p className="mt-1 text-text-2">Three quick steps show how to read a race and where the call comes from.</p>
          <div className="mt-3 flex gap-2">
            <button
              type="button"
              onClick={() => {
                setOffer(false);
                useReplay.getState().setView("race");
                setTour(true);
              }}
              className="h-8 rounded-[6px] bg-primary px-3 font-medium text-primary-foreground hover:opacity-90"
            >
              Show me around
            </button>
            <button
              type="button"
              onClick={() => {
                setOffer(false);
                markTourSeen();
              }}
              className="h-8 rounded-[6px] px-3 text-text-2 hover:bg-tarmac hover:text-text"
            >
              No thanks
            </button>
          </div>
        </aside>
      )}
      <Suspense fallback={null}>
        {used.palette && <CommandPalette open={palette} onOpenChange={setPalette} />}
        {used.shortcuts && <ShortcutsDialog open={shortcuts} onOpenChange={setShortcuts} />}
        {used.help && <HelpSheet
        open={help}
        onOpenChange={setHelp}
        onTour={() => {
          setHelp(false);
          useReplay.getState().setView("race");
          window.setTimeout(() => setTour(true), 350);
        }}
        onShortcuts={() => {
          setHelp(false);
          setShortcuts(true);
        }}
      />}
        {used.tour && <Tour open={tour} onClose={() => setTour(false)} />}
      </Suspense>
    </div>
  );
}

/** Screen readers hear the lap once it settles; not on every playback tick. */
function LapAnnouncer() {
  const { lap, totalLaps, playing } = useReplay();
  const [text, setText] = useState("");
  useEffect(() => {
    if (playing) return;
    const t = window.setTimeout(() => setText(`Lap ${lap} of ${totalLaps}`), 700);
    return () => window.clearTimeout(t);
  }, [lap, totalLaps, playing]);
  return (
    <div className="sr-only" aria-live="polite">
      {text}
    </div>
  );
}
