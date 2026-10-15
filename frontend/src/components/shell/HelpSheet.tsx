import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { GLOSSARY } from "@/copy/glossary";
import type { ViewId } from "@/lib/types";
import { useReplay } from "@/state/store";

const ABOUT: Record<ViewId, { title: string; body: string }> = {
  race: {
    title: "The race, as it stood at the end of this lap",
    body:
      "Overtake replays a real Formula 1 race one lap at a time and never shows you anything that had not happened yet. The running order is on the left, the circuit in the middle, and on the right, the call: what an AI race engineer would tell the driver you are following to do next, with how sure it is.",
  },
  strategy: {
    title: "Every plan the engine considered",
    body: "The call is the best of several plans. This view shows all of them, ranked, and lets you compare three different ways of choosing.",
  },
  simulation: {
    title: "Where the driver could finish",
    body: "The rest of the race is run a thousand times with random variation. The shape of the results shows how risky a plan is, not just its average.",
  },
  tyre: {
    title: "How fast the tyres are wearing",
    body: "Tyres lose grip lap by lap. This view shows how much time the current set is costing and when a fresh set would pay for its pit stop.",
  },
  driver: {
    title: "Where the lap was won and lost",
    body: "One lap compared with the fastest lap so far, corner by corner, from the car's own speed, throttle and brake data.",
  },
  model: {
    title: "How far to trust all of this",
    body: "Each model's error on races it never trained on, and how each strategy engine would have done against what the teams really did.",
  },
};

const TERMS: [string, string][] = [
  ["Box", GLOSSARY.box],
  ["Stint", GLOSSARY.stint],
  ["Compound", GLOSSARY.compound],
  ["Gap and interval", `${GLOSSARY.gap} ${GLOSSARY.interval}`],
  ["Undercut", GLOSSARY.undercut],
  ["Degradation", GLOSSARY.degradation],
  ["Safety car", GLOSSARY.safetyCar],
  ["Fastest lap", GLOSSARY.fastestLap],
];

export function HelpSheet({
  open,
  onOpenChange,
  onTour,
  onShortcuts,
}: {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  onTour: () => void;
  onShortcuts: () => void;
}) {
  const view = useReplay((s) => s.view);
  const about = ABOUT[view];
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent side="right" className="w-full gap-0 overflow-y-auto sm:max-w-md">
        <SheetHeader className="border-b border-gantry px-6 pt-6 pb-5">
          <SheetTitle className="t-title">{about.title}</SheetTitle>
          <SheetDescription className="t-voice text-text">{about.body}</SheetDescription>
          <div className="flex gap-2 pt-3">
            <button
              type="button"
              onClick={onTour}
              className="h-8 rounded-[6px] bg-primary px-3 font-medium text-primary-foreground hover:opacity-90"
            >
              Show me around
            </button>
            <button
              type="button"
              onClick={onShortcuts}
              className="h-8 rounded-[6px] border border-edge/60 px-3 font-medium hover:bg-raised"
            >
              Keyboard shortcuts
            </button>
          </div>
        </SheetHeader>
        <section className="px-6 py-5">
          <h3 className="t-section mb-3">Words you will see</h3>
          <dl className="flex flex-col gap-3">
            {TERMS.map(([k, v]) => (
              <div key={k}>
                <dt className="font-semibold">{k}</dt>
                <dd className="text-text-2">{v}</dd>
              </div>
            ))}
          </dl>
        </section>
      </SheetContent>
    </Sheet>
  );
}
