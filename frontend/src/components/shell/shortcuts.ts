import { useEffect } from "react";
import { useReplay, VIEWS } from "@/state/store";

const isTyping = (t: EventTarget | null) =>
  t instanceof HTMLElement && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName));

/** Global shortcuts (brief §5). Ignored while typing or while a dialog is open. */
export function useShortcuts(open: { palette: () => void; shortcuts: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        open.palette();
        return;
      }
      if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (document.querySelector("[role=dialog]")) return;
      const s = useReplay.getState();
      const step = e.shiftKey ? 5 : 1;
      if (e.key === " " && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault();
        s.setPlaying(!s.playing);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        s.stepLap(-step);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        s.stepLap(step);
      } else if (e.key === "?") {
        open.shortcuts();
      } else {
        const v = VIEWS.find((x) => x.key === e.key);
        if (v) s.setView(v.id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);
}

