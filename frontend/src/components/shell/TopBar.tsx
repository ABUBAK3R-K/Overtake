import { Check, ChevronsUpDown, CircleHelp, Moon, SlidersHorizontal, Sun } from "lucide-react";
import { useMemo, useState } from "react";
import { Segmented } from "@/components/Segmented";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useDriverColors } from "@/lib/drivers";
import { useFrame, useGnnAvailable, useRaces } from "@/lib/queries";
import type { Race } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ENGINES, useReplay } from "@/state/store";

const PLACE_NAMES: Record<string, string> = { usa: "United States", emilia_romagna: "Emilia-Romagna" };

/** "2022_italy" -> "Italy". Race ids are place names; event names are adjectives ("Italian"). */
export const placeName = (raceId: string) => {
  const sprint = raceId.endsWith("_sprint");
  const key = sprint ? raceId.slice(5, -"_sprint".length) : raceId.slice(5);
  const name = PLACE_NAMES[key] ?? key.split("_").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
  return sprint ? `${name} sprint` : name;
};

export const raceName = (r: Pick<Race, "race_id" | "season"> | undefined) => (r ? `${placeName(r.race_id)} ${r.season}` : "");

export function TopBar({ onHelp }: { onHelp: () => void }) {
  const [menuOpen, setMenuOpen] = useState(false);
  return (
    <header className="flex h-[52px] items-center gap-3 border-b border-gantry bg-tarmac px-3 md:px-4">
      <RacePicker />
      <div className="hidden md:block">
        <DriverPicker />
      </div>
      <div className="ml-auto hidden items-center gap-3 md:flex">
        <EngineToggle />
        <ModelToggle />
        <ThemeToggle />
        <HelpButton onHelp={onHelp} />
      </div>
      <button
        type="button"
        className="ml-auto inline-flex size-9 items-center justify-center rounded-[6px] text-text-2 hover:bg-raised hover:text-text md:hidden"
        aria-label="Driver, engine and settings"
        onClick={() => setMenuOpen(true)}
      >
        <SlidersHorizontal className="size-5" />
      </button>
      <Sheet open={menuOpen} onOpenChange={setMenuOpen}>
        <SheetContent side="bottom" className="gap-5 px-4 pb-8">
          <SheetHeader className="px-0 pb-0">
            <SheetTitle>Driver, engine and settings</SheetTitle>
          </SheetHeader>
          <Field label="Driver">
            <DriverPicker />
          </Field>
          <Field label="Strategy engine">
            <EngineToggle />
          </Field>
          <Field label="Pace model">
            <ModelToggle />
          </Field>
          <div className="flex items-center gap-3">
            <ThemeToggle />
            <HelpButton
              onHelp={() => {
                setMenuOpen(false);
                onHelp();
              }}
            />
          </div>
        </SheetContent>
      </Sheet>
    </header>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="t-small text-text-2">{label}</span>
      {children}
    </div>
  );
}

function RacePicker() {
  const [open, setOpen] = useState(false);
  const raceId = useReplay((s) => s.raceId);
  const setRace = useReplay((s) => s.setRace);
  const { data: races } = useRaces();
  const current = races?.find((r) => r.race_id === raceId);
  const bySeason = useMemo(() => {
    const m = new Map<number, Race[]>();
    for (const r of [...(races ?? [])].sort((a, b) => b.season - a.season || a.round - b.round)) {
      m.set(r.season, [...(m.get(r.season) ?? []), r]);
    }
    return [...m.entries()];
  }, [races]);

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          aria-label={`${raceName(current) || raceId}${current ? ` ${current.circuit}` : ""}, change race`}
          className="inline-flex h-9 min-w-0 items-center gap-2 rounded-[6px] px-2 text-left hover:bg-raised"
        >
          <span className="truncate text-[15px] font-semibold">{raceName(current) || "Loading races"}</span>
          {current && <span className="hidden text-text-2 lg:inline">{current.circuit}</span>}
          <ChevronsUpDown className="size-4 shrink-0 text-text-2" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[22rem] p-0">
        <Command>
          <CommandInput placeholder="Find a race, a circuit or a season" />
          <CommandList className="max-h-[60vh]">
            <CommandEmpty>No race matches. Try a country or a year.</CommandEmpty>
            {bySeason.map(([season, list]) => (
              <CommandGroup key={season} heading={String(season)}>
                {list.map((r) => (
                  <CommandItem
                    key={r.race_id}
                    value={`${r.event_name} ${r.circuit} ${r.season}`}
                    onSelect={() => {
                      if (r.race_id !== raceId) setRace(r.race_id);
                      setOpen(false);
                    }}
                  >
                    <span className="flex-1">{placeName(r.race_id)}</span>
                    <span className="text-text-2">{r.circuit}</span>
                    <Check className={cn("size-4", r.race_id === raceId ? "opacity-100" : "opacity-0")} />
                  </CommandItem>
                ))}
              </CommandGroup>
            ))}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}

export function DriverPicker() {
  const [open, setOpen] = useState(false);
  const { raceId, lap, driver, setDriver } = useReplay();
  const { data: frame } = useFrame(raceId, lap);
  const colors = useDriverColors(raceId);
  const order = useMemo(
    () => Object.entries(frame?.positions ?? {}).sort((a, b) => a[1] - b[1]),
    [frame],
  );
  const pos = driver ? frame?.positions[driver] : undefined;

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          data-tour="driver"
          aria-label={`${driver ?? "Pick a driver"}${pos != null ? ` P${pos}` : ""}${driver && colors[driver] ? ` ${colors[driver].team}` : ""}, change driver`}
          className="inline-flex h-8 items-center gap-2 rounded-[6px] border border-edge/60 pr-2 pl-0 hover:bg-raised"
        >
          <span aria-hidden className="h-full w-1.5 rounded-l-[5px]" style={{ background: driver ? colors[driver]?.color : undefined }} />
          <span className="font-semibold">{driver ?? "Pick a driver"}</span>
          {pos != null && <span className="t-condensed text-text-2">P{pos}</span>}
          {driver && colors[driver] && <span className="hidden text-text-2 xl:inline">{colors[driver].team}</span>}
          <ChevronsUpDown className="size-3.5 text-text-2" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-64 p-0">
        <Command>
          <CommandInput placeholder="Find a driver" />
          <CommandList className="max-h-[60vh]">
            <CommandEmpty>No driver by that name in this race.</CommandEmpty>
            <CommandGroup heading={`Running order, lap ${lap}`}>
              {order.map(([d, p]) => (
                <CommandItem
                  key={d}
                  value={`${d} ${colors[d]?.team ?? ""}`}
                  onSelect={() => {
                    setDriver(d);
                    setOpen(false);
                  }}
                >
                  <span className="t-condensed w-6 text-right text-text-2">{p}</span>
                  <span aria-hidden className="h-4 w-1 rounded-[1px]" style={{ background: colors[d]?.color }} />
                  <span className="font-semibold">{d}</span>
                  <span className="flex-1 truncate text-text-2">{colors[d]?.team}</span>
                  <Check className={cn("size-4", d === driver ? "opacity-100" : "opacity-0")} />
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}

function EngineToggle() {
  const engine = useReplay((s) => s.engine);
  const setEngine = useReplay((s) => s.setEngine);
  return (
    <div data-tour="engine">
      <Segmented
        label="Strategy engine"
        value={engine}
        onChange={setEngine}
        options={ENGINES.map((e) => ({ value: e.id, label: e.label, hint: e.gist }))}
      />
    </div>
  );
}

function ModelToggle() {
  const { model, setModel } = useReplay();
  const gnn = useGnnAvailable();
  return (
    <Segmented
      label="Pace model"
      value={model}
      onChange={setModel}
      options={[
        { value: "baseline", label: "Baseline", hint: "Predicts each car's next lap on its own (XGBoost)" },
        {
          value: "gnn",
          label: "GNN",
          disabled: !gnn.available,
          hint: gnn.available ? "Predicts every car at once, accounting for the cars around it" : gnn.reason,
        },
      ]}
    />
  );
}

function ThemeToggle() {
  const theme = useReplay((s) => s.theme);
  const setTheme = useReplay((s) => s.setTheme);
  const next = theme === "dark" ? "light" : "dark";
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          onClick={() => setTheme(next)}
          aria-label={next === "light" ? "Switch to the light theme" : "Switch to the dark theme"}
          className="inline-flex size-8 items-center justify-center rounded-[6px] text-text-2 hover:bg-raised hover:text-text"
        >
          {theme === "dark" ? <Sun className="size-[18px]" /> : <Moon className="size-[18px]" />}
        </button>
      </TooltipTrigger>
      <TooltipContent>{next === "light" ? "Light theme" : "Dark theme"}</TooltipContent>
    </Tooltip>
  );
}

function HelpButton({ onHelp }: { onHelp: () => void }) {
  return (
    <button
      type="button"
      onClick={onHelp}
      className="inline-flex h-8 items-center gap-1.5 rounded-[6px] px-2 text-text-2 hover:bg-raised hover:text-text"
    >
      <CircleHelp className="size-[18px]" />
      <span className="hidden xl:inline">What am I looking at?</span>
      <span className="xl:hidden">Help</span>
    </button>
  );
}
