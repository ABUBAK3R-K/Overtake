import { compoundInfo } from "@/lib/format";
import type { Compound } from "@/lib/types";
import { cn } from "@/lib/utils";

const BAND: Record<string, string> = {
  SOFT: "var(--soft)",
  MEDIUM: "var(--medium)",
  HARD: "var(--hard)",
  INTERMEDIATE: "var(--inter)",
  WET: "var(--wet)",
};

/**
 * A tyre as Pirelli marks it: dark rubber, a band in the compound colour, the
 * compound letter. The letter and the dark disc carry the meaning on any
 * surface, so colour is never the only cue (plan 3.3).
 */
export function TyreChip({
  compound,
  age,
  size = 18,
  className,
  title = true,
}: {
  compound: Compound | null | undefined;
  age?: number | null;
  size?: number;
  className?: string;
  title?: boolean;
}) {
  const info = compoundInfo(compound);
  const band = BAND[String(compound ?? "").toUpperCase()] ?? "var(--text-2)";
  const label = `${info.one}${age != null ? `, ${age} ${age === 1 ? "lap" : "laps"} old` : ""}`;
  return (
    <span className={cn("inline-flex items-center gap-1.5 align-middle", className)}>
      <svg width={size} height={size} viewBox="0 0 20 20" role="img" aria-label={label} className="shrink-0">
        {title && <title>{label}</title>}
        <circle cx="10" cy="10" r="9.5" fill="#14181b" />
        <circle cx="10" cy="10" r="7.1" fill="none" stroke={band} strokeWidth="2.6" />
        <text
          x="10"
          y="10"
          dy="0.36em"
          textAnchor="middle"
          fontSize="8.4"
          fontWeight="700"
          fill="#f4f6f7"
          style={{ fontStretch: "85%" }}
        >
          {info.letter}
        </text>
      </svg>
      {age != null && <span className="t-condensed min-w-[2ch] text-text-2 tabular-nums">{age}</span>}
    </span>
  );
}
