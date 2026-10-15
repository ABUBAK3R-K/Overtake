import { useMemo, useState } from "react";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandShortcut,
} from "@/components/ui/command";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useDriverColors } from "@/lib/drivers";
import { useFrame, useRaces } from "@/lib/queries";
import { ENGINES, useReplay, VIEWS } from "@/state/store";
import { raceName } from "./TopBar";

const SHORTCUTS: [string, string][] = [
  ["Space", "Play or pause the replay"],
  ["Left / Right", "Previous or next lap"],
  ["Shift + Left / Right", "Five laps back or forward"],
  ["1 to 6", "Race, Strategy, Simulation, Tyre, Driver, Model"],
  ["Ctrl + K", "Jump to a race, driver, lap or view"],
  ["?", "Show these shortcuts"],
];

export function ShortcutsDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>Keyboard shortcuts</DialogTitle>
          <DialogDescription>Everything in Overtake works from the keyboard.</DialogDescription>
        </DialogHeader>
        <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2.5">
          {SHORTCUTS.map(([k, v]) => (
            <div key={k} className="contents">
              <dt>
                <kbd className="rounded-[4px] border border-edge/60 bg-raised px-1.5 py-0.5 text-[12.5px] font-medium">{k}</kbd>
              </dt>
              <dd className="text-text-2">{v}</dd>
            </div>
          ))}
        </dl>
      </DialogContent>
    </Dialog>
  );
}

export function CommandPalette({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const [query, setQuery] = useState("");
  const s = useReplay();
  const { data: races } = useRaces();
  const { data: frame } = useFrame(s.raceId, s.lap);
  const colors = useDriverColors(s.raceId);
  const lapQuery = Number(query.replace(/^lap\s*/i, ""));
  const lapOk = Number.isInteger(lapQuery) && lapQuery >= 1 && lapQuery <= s.totalLaps;
  const drivers = useMemo(
    () => Object.entries(frame?.positions ?? {}).sort((a, b) => a[1] - b[1]).map(([d]) => d),
    [frame],
  );
  // Until something is typed, list only this season's races: fewer rows to render, and a
  // blank list of every race since 2018 is not something anyone reads.
  const season = Number(s.raceId.slice(0, 4));
  const raceRows = (races ?? []).filter((r) => query.trim() || r.season === season);
  const done = () => {
    onOpenChange(false);
    setQuery("");
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="top-[22%] translate-y-0 gap-0 overflow-hidden p-0 sm:max-w-lg" showCloseButton={false}>
        <DialogHeader className="sr-only">
          <DialogTitle>Jump to</DialogTitle>
          <DialogDescription>Find a race, driver, lap or view</DialogDescription>
        </DialogHeader>
        <Command loop>
      <CommandInput placeholder="Type a race, a driver, a lap number or a view" value={query} onValueChange={setQuery} />
      <CommandList className="max-h-[55vh]">
        <CommandEmpty>Nothing matches. Try “Monaco”, “HAM” or “lap 30”.</CommandEmpty>
        {lapOk && (
          <CommandGroup heading="Lap">
            <CommandItem value={`lap ${lapQuery} ${query}`} onSelect={() => (s.setLap(lapQuery), done())}>
              Go to lap {lapQuery}
            </CommandItem>
          </CommandGroup>
        )}
        <CommandGroup heading="Views">
          {VIEWS.map((v) => (
            <CommandItem key={v.id} value={`view ${v.label}`} onSelect={() => (s.setView(v.id), done())}>
              {v.label}
              <CommandShortcut>{v.key}</CommandShortcut>
            </CommandItem>
          ))}
        </CommandGroup>
        <CommandGroup heading="Strategy engine">
          {ENGINES.map((e) => (
            <CommandItem key={e.id} value={`engine ${e.label}`} onSelect={() => (s.setEngine(e.id), done())}>
              {e.label}
              <span className="text-text-2">{e.gist}</span>
            </CommandItem>
          ))}
        </CommandGroup>
        <CommandGroup heading="Drivers in this race">
          {drivers.map((d) => (
            <CommandItem key={d} value={`driver ${d} ${colors[d]?.team ?? ""}`} onSelect={() => (s.setDriver(d), done())}>
              <span aria-hidden className="h-4 w-1 rounded-[1px]" style={{ background: colors[d]?.color }} />
              {d}
              <span className="text-text-2">{colors[d]?.team}</span>
            </CommandItem>
          ))}
        </CommandGroup>
        <CommandGroup heading={query.trim() ? "Races" : `Races in ${season}, type to search every season`}>
          {raceRows.map((r) => (
            <CommandItem
              key={r.race_id}
              value={`race ${r.event_name} ${r.circuit} ${r.season}`}
              onSelect={() => (r.race_id !== s.raceId && s.setRace(r.race_id), done())}
            >
              {raceName(r)}
              <span className="text-text-2">{r.circuit}</span>
            </CommandItem>
          ))}
        </CommandGroup>
      </CommandList>
        </Command>
      </DialogContent>
    </Dialog>
  );
}
