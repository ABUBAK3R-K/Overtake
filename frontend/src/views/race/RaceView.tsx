import { ChevronUp } from "lucide-react";
import { useCallback, useState } from "react";
import { TyreChip } from "@/components/f1/TyreChip";
import { raceStopped, TrackStatusLabel } from "@/components/f1/TrackStatus";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { useDriverColors } from "@/lib/drivers";
import { useFrame } from "@/lib/queries";
import type { Frame } from "@/lib/types";
import { useReplay } from "@/state/store";
import { CallPanel } from "./CallPanel";
import { LapEvents } from "./LapEvents";
import { TimingTower, towerRows } from "./TimingTower";
import { TrackMap } from "./TrackMap";

export function RaceView() {
  const { raceId, lap, driver, setDriver } = useReplay();
  const { data: frame, isError, error, refetch } = useFrame(raceId, lap);
  const colors = useDriverColors(raceId);
  const [towerOpen, setTowerOpen] = useState(false);
  const focus = useCallback((d: string) => setDriver(d), [setDriver]);

  if (isError && !frame) {
    return (
      <div className="mx-auto max-w-lg px-6 py-16">
        <h1 className="t-title mb-2">Lap {lap} did not load.</h1>
        <p className="mb-4 text-text-2">{(error as Error).message}</p>
        <button
          type="button"
          onClick={() => refetch()}
          className="h-9 rounded-[6px] bg-primary px-3.5 font-medium text-primary-foreground hover:opacity-90"
        >
          Load lap {lap} again
        </button>
      </div>
    );
  }

  return (
    <div
      className={[
        "grid min-h-full grid-cols-1 [grid-template-areas:'bar'_'call'_'map'_'events']",
        "md:grid-cols-[16.5rem_minmax(0,1fr)] md:[grid-template-areas:'tower_call'_'tower_map'_'tower_events']",
        "lg:h-full lg:grid-cols-[17.5rem_minmax(0,1fr)_20rem] lg:grid-rows-[auto_minmax(0,1fr)] lg:[grid-template-areas:'tower_map_call'_'tower_map_events']",
        "xl:grid-cols-[18.5rem_minmax(0,1fr)_23rem]",
      ].join(" ")}
    >
      {/* Tower: a column from tablet up, a sheet on phones */}
      <TimingTower
        frame={frame}
        colors={colors}
        focus={driver}
        onFocus={focus}
        className="hidden border-r border-gantry [grid-area:tower] md:flex md:max-lg:max-h-[calc(100dvh-104px)] md:max-lg:sticky md:max-lg:top-0 lg:h-full"
      />

      {/* Phones: running order bar opens the tower */}
      <div className="[grid-area:bar] md:hidden">
        <RunningOrderBar frame={frame} driver={driver} onOpen={() => setTowerOpen(true)} />
      </div>

      {/* The call: sized to its message, like a pit board */}
      <CallPanel frame={frame} className="[grid-area:call] lg:border-l lg:border-gantry" />

      <div className="flex min-h-0 flex-col [grid-area:map]">
        <div className="relative min-h-[18rem] flex-1 md:min-h-[26rem]">
          <TrackMap raceId={raceId} frame={frame} colors={colors} focus={driver} onFocus={focus} className="absolute inset-0 p-2 md:p-4" />
        </div>
        <Conditions frame={frame} />
      </div>

      <LapEvents
        raceId={raceId}
        lap={lap}
        focus={driver}
        className="h-64 border-t border-gantry [grid-area:events] lg:h-auto lg:border-l"
      />

      <Sheet open={towerOpen} onOpenChange={setTowerOpen}>
        <SheetContent side="bottom" className="h-[80dvh] gap-0 p-0">
          <SheetHeader className="border-b border-gantry">
            <SheetTitle>Running order, lap {lap}</SheetTitle>
          </SheetHeader>
          <TimingTower
            frame={frame}
            colors={colors}
            focus={driver}
            onFocus={(d) => {
              focus(d);
              setTowerOpen(false);
            }}
            className="flex-1"
          />
        </SheetContent>
      </Sheet>
    </div>
  );
}

function Conditions({ frame }: { frame: Frame | undefined }) {
  const w = frame?.weather;
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-gantry px-4 py-2.5">
      <TrackStatusLabel frame={frame} />
      {w?.track_temp != null && (
        <span className="text-text-2">
          Track <span className="text-text">{Math.round(w.track_temp)}°C</span>, air{" "}
          <span className="text-text">{w.air_temp != null ? `${Math.round(w.air_temp)}°C` : "–"}</span>,{" "}
          {w.is_wet ? "wet" : "dry"}
        </span>
      )}
      <span className="t-small text-text-2 md:ml-auto">
        {raceStopped(frame)
          ? "The race is stopped: positions hold, gaps resume at the restart"
          : "Cars spaced by time gap as the leader crosses the line"}
      </span>
    </div>
  );
}

function RunningOrderBar({ frame, driver, onOpen }: { frame: Frame | undefined; driver: string | null; onOpen: () => void }) {
  const row = towerRows(frame).find((r) => r.driver === driver);
  return (
    <button
      type="button"
      onClick={onOpen}
      className="flex w-full items-center gap-3 border-b border-gantry px-4 py-2.5 text-left"
    >
      <span className="t-small text-text-2">Running order</span>
      {row && (
        <span className="flex items-center gap-2">
          <span className="t-condensed text-text-2">P{row.pos}</span>
          <span className="font-semibold">{row.driver}</span>
          <span className="t-condensed">{row.gap}</span>
          <TyreChip compound={row.compound} age={row.age} size={16} />
        </span>
      )}
      <ChevronUp className="ml-auto size-4 text-text-2" />
    </button>
  );
}
