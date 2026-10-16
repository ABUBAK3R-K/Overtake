import { ChartColumnBig, Gauge, Route, Scale, Split, type LucideIcon } from "lucide-react";
import type { SVGProps } from "react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import type { ViewId } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useReplay, VIEWS } from "@/state/store";

function TyreIcon(props: SVGProps<SVGSVGElement>) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" {...props}>
      <circle cx="12" cy="12" r="9" />
      <circle cx="12" cy="12" r="5" />
      <path d="M12 3v2M12 19v2M3 12h2M19 12h2" />
    </svg>
  );
}

const ICONS: Record<ViewId, LucideIcon | typeof TyreIcon> = {
  race: Route,
  strategy: Split,
  simulation: ChartColumnBig,
  tyre: TyreIcon,
  driver: Gauge,
  model: Scale,
};

export function Rail() {
  const view = useReplay((s) => s.view);
  const setView = useReplay((s) => s.setView);
  return (
    <nav aria-label="Views" className="hidden h-full flex-col border-r border-gantry bg-tarmac md:flex">
      <div className="flex h-[52px] items-center justify-center border-b border-gantry">
        <Wordmark />
      </div>
      <ul className="flex flex-1 flex-col gap-0.5 py-2">
        {VIEWS.map((v) => {
          const Icon = ICONS[v.id];
          const active = v.id === view;
          return (
            <li key={v.id}>
              <Tooltip>
                <TooltipTrigger asChild>
                  <button
                    type="button"
                    onClick={() => setView(v.id)}
                    aria-current={active ? "page" : undefined}
                    className={cn(
                      "group relative flex w-full flex-col items-center gap-1 py-2 text-[11.5px] font-medium transition-colors",
                      "xl:py-2.5",
                      active ? "text-text" : "text-text-2 hover:text-text",
                    )}
                  >
                    <span
                      aria-hidden
                      className={cn(
                        "absolute top-1.5 bottom-1.5 left-0 w-[3px] rounded-r-[2px] transition-colors",
                        active ? "bg-drv" : "bg-transparent",
                      )}
                    />
                    <Icon className="size-5" strokeWidth={active ? 2.2 : 1.8} />
                    <span className="hidden lg:block">{v.label}</span>
                  </button>
                </TooltipTrigger>
                <TooltipContent side="right">
                  {v.label} <kbd className="ml-1 text-text-2">{v.key}</kbd>
                </TooltipContent>
              </Tooltip>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

/** Mobile: the rail becomes a bottom tab bar. */
export function TabBar() {
  const view = useReplay((s) => s.view);
  const setView = useReplay((s) => s.setView);
  return (
    <nav
      aria-label="Views"
      className="fixed inset-x-0 bottom-0 z-40 grid grid-cols-6 border-t border-gantry bg-tarmac pb-[env(safe-area-inset-bottom)] md:hidden"
    >
      {VIEWS.map((v) => {
        const Icon = ICONS[v.id];
        const active = v.id === view;
        return (
          <button
            key={v.id}
            type="button"
            onClick={() => setView(v.id)}
            aria-current={active ? "page" : undefined}
            className={cn(
              "relative flex flex-col items-center gap-0.5 pt-2 pb-1.5 text-[11px] font-medium",
              active ? "text-text" : "text-text-2",
            )}
          >
            <span aria-hidden className={cn("absolute inset-x-3 top-0 h-[3px] rounded-b-[2px]", active && "bg-drv")} />
            <Icon className="size-5" strokeWidth={active ? 2.2 : 1.8} />
            {v.label}
          </button>
        );
      })}
    </nav>
  );
}

export function Wordmark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("size-7", className)} role="img" aria-label="Overtake">
      <rect width="32" height="32" rx="7" fill="#10202B" />
      <path d="M4 8h5l7 8-7 8H4l7-8z" fill="#EEF3F4" fillOpacity=".55" />
      <path d="M13 8h6l8 8-8 8h-6l8-8z" fill="#E10600" stroke="#10202B" strokeWidth="1.6" strokeLinejoin="round" paintOrder="stroke" />
    </svg>
  );
}
