import type { Frame, TrackStatus as Status } from "@/lib/types";
import { cn } from "@/lib/utils";

/** The replay's status checks safety car before red flag, so a stopped lap
 *  can arrive as SAFETY_CAR. Race control's RED_FLAG message is decisive. */
export const raceStopped = (f: Frame | undefined) =>
  !!f && (f.status === "RED_FLAG" || f.race_control.some((m) => m.event_type === "RED_FLAG"));

export function frameStatus(f: Frame | undefined) {
  return statusInfo(raceStopped(f) ? "RED_FLAG" : f?.status, f?.safety_car);
}

export function statusInfo(status: Status | undefined, safetyCar?: boolean) {
  if (status === "RED_FLAG") return { kind: "red" as const, label: "Red flag", short: "Red flag" };
  if (status === "VIRTUAL_SAFETY_CAR") return { kind: "yellow" as const, label: "Virtual safety car", short: "VSC" };
  if (status === "SAFETY_CAR" || safetyCar) return { kind: "yellow" as const, label: "Safety car", short: "SC" };
  return { kind: "green" as const, label: "Green flag", short: "Green" };
}

/** A flag is always a flag shape plus words; never a coloured dot (plan 3.3). */
export function FlagGlyph({ kind, className }: { kind: "green" | "yellow" | "red"; className?: string }) {
  const fill = kind === "red" ? "var(--flag-red)" : kind === "yellow" ? "var(--flag-yellow)" : "var(--green)";
  return (
    <svg viewBox="0 0 14 14" className={cn("size-3.5 shrink-0", className)} aria-hidden>
      <path d="M2 1v12" stroke="var(--text-2)" strokeWidth="1.4" strokeLinecap="round" />
      <path d="M2.7 1.6h9.6v6.6H2.7z" fill={fill} />
    </svg>
  );
}

export function TrackStatusLabel({ frame }: { frame: Frame | undefined }) {
  const s = frameStatus(frame);
  return (
    <span className="inline-flex items-center gap-1.5 font-medium">
      <FlagGlyph kind={s.kind} />
      {s.label}
    </span>
  );
}
