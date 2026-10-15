import { useCallback, useEffect, useLayoutEffect, useState } from "react";
import { createPortal } from "react-dom";
import { KEY } from "./tour-seen";

const STEPS = [
  {
    target: "timeline",
    title: "Move through the race",
    body: "Drag along the timeline, or use the arrow keys, to stop on any lap. Only laps already raced are drawn: what happens next stays hidden.",
  },
  {
    target: "call",
    title: "This is the call",
    body: "At every lap the engine says what it would tell the driver now, and how sure it is. Pause on a lap to get one.",
  },
  {
    target: "engine",
    title: "Three ways to decide",
    body: "Switch the engine to see how a different way of reasoning would call the same moment.",
  },
] as const;

function visibleTarget(name: string) {
  const el = document.querySelector<HTMLElement>(`[data-tour="${name}"]`);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.height > 0 ? r : null;
}

export function Tour({ open, onClose }: { open: boolean; onClose: () => void }) {
  const steps = STEPS.filter((s) => !open || visibleTarget(s.target));
  const [i, setI] = useState(0);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const step = steps[i];

  const finish = useCallback(() => {
    try {
      localStorage.setItem(KEY, "1");
    } catch {
      /* fine */
    }
    setI(0);
    onClose();
  }, [onClose]);

  useLayoutEffect(() => {
    if (!open || !step) return;
    const update = () => setRect(visibleTarget(step.target));
    update();
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, [open, step]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && finish();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, finish]);

  if (!open || !step || !rect) return null;

  const cardW = 320;
  const below = rect.bottom + 180 < window.innerHeight;
  const left = Math.min(window.innerWidth - cardW - 12, Math.max(12, rect.left + rect.width / 2 - cardW / 2));
  const top = below ? rect.bottom + 12 : Math.max(12, rect.top - 12 - 170);

  return createPortal(
    <div className="fixed inset-0 z-[60]" role="dialog" aria-modal="true" aria-labelledby="tour-title">
      <div className="absolute inset-0" onClick={finish} />
      <div
        aria-hidden
        className="pointer-events-none absolute rounded-[6px] transition-all duration-300"
        style={{
          left: rect.left - 4,
          top: rect.top - 4,
          width: rect.width + 8,
          height: rect.height + 8,
          boxShadow: "0 0 0 2px var(--drv), 0 0 0 9999px rgb(8 16 22 / 0.62)",
        }}
      />
      <div className="absolute rounded-[6px] bg-raised p-4 shadow-float" style={{ left, top, width: cardW }}>
        <p className="t-small mb-1 text-text-2">
          Step {i + 1} of {steps.length}
        </p>
        <h2 id="tour-title" className="t-section mb-1.5">
          {step.title}
        </h2>
        <p className="mb-4 font-serif text-[16px] leading-[1.5]" style={{ fontVariationSettings: '"opsz" 16' }}>
          {step.body}
        </p>
        <div className="flex items-center justify-between">
          <button type="button" onClick={finish} className="h-8 px-1 text-text-2 hover:text-text">
            Skip the tour
          </button>
          <button
            type="button"
            autoFocus
            onClick={() => (i + 1 < steps.length ? setI(i + 1) : finish())}
            className="h-8 rounded-[6px] bg-primary px-3 font-medium text-primary-foreground hover:opacity-90"
          >
            {i + 1 < steps.length ? "Next" : "Start exploring"}
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
