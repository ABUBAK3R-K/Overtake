import { Eye, EyeOff } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export function ViewHeader({ title, sub, children }: { title: ReactNode; sub?: ReactNode; children?: ReactNode }) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3 border-b border-gantry px-4 pt-5 pb-4 md:px-6">
      <div className="min-w-0 max-w-[62ch]">
        <h1 className="t-title">{title}</h1>
        {sub && <p className="mt-1 text-text-2">{sub}</p>}
      </div>
      {children && <div className="flex flex-wrap items-center gap-3">{children}</div>}
    </header>
  );
}

export function Section({ title, aside, children, className }: { title: ReactNode; aside?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn("border-b border-gantry px-4 py-5 md:px-6", className)}>
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="t-section">{title}</h2>
        {aside && <div className="t-small text-text-2">{aside}</div>}
      </div>
      {children}
    </section>
  );
}

/** The one way past the spoiler boundary: an explicit, labelled toggle (brief §5). */
export function RevealToggle({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={() => onChange(!on)}
      className={cn(
        "inline-flex h-8 items-center gap-2 rounded-[6px] border px-3 font-medium transition-colors",
        on ? "border-text bg-text text-tarmac" : "border-edge/60 text-text hover:bg-raised",
      )}
    >
      {on ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
      {on ? "Hide what happened" : "Reveal what happened"}
    </button>
  );
}

export function RevealBanner({ lap }: { lap: number }) {
  return (
    <p role="status" className="flex items-center gap-2 border-b border-gantry bg-raised px-4 py-2.5 md:px-6">
      <Eye className="size-4 shrink-0" />
      <span>
        <span className="font-semibold">Showing what really happened after lap {lap}.</span>{" "}
        <span className="text-text-2">None of the engines could know this at the time.</span>
      </span>
    </p>
  );
}

export function Meter({ level, className }: { level: 1 | 2 | 3; className?: string }) {
  return (
    <span className={cn("flex shrink-0 gap-0.5", className)} role="img" aria-label={`Confidence ${level} of 3`}>
      {[1, 2, 3].map((i) => (
        <span key={i} className={cn("h-3 w-2 rounded-[1px]", i <= level ? "bg-text" : "bg-gantry")} />
      ))}
    </span>
  );
}

export function Progress({ frac, label }: { frac: number; label: ReactNode }) {
  return (
    <div role="status">
      <div className="t-small text-text-2">{label}</div>
      <div className="mt-1.5 h-[3px] w-full bg-gantry">
        <div className="h-full bg-drv transition-[width] duration-200" style={{ width: `${Math.round(frac * 100)}%` }} />
      </div>
    </div>
  );
}
