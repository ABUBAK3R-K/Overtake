import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  hint?: string;
  disabled?: boolean;
}

/**
 * Radio-group segmented control. Pressing scales the option down a touch and
 * the active one fills in (brief §7, item 7: small physical feedback).
 */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
  size = "md",
  className,
}: {
  label: string;
  value: T;
  options: SegmentOption<T>[];
  onChange: (v: T) => void;
  size?: "sm" | "md";
  className?: string;
}) {
  const move = (dir: 1 | -1) => {
    const enabled = options.filter((o) => !o.disabled);
    const i = enabled.findIndex((o) => o.value === value);
    const next = enabled[(i + dir + enabled.length) % enabled.length];
    if (next) onChange(next.value);
  };
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn("inline-flex items-stretch rounded-[6px] border border-edge/60 p-0.5", className)}
      onKeyDown={(e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowDown") (e.preventDefault(), e.stopPropagation(), move(1));
        if (e.key === "ArrowLeft" || e.key === "ArrowUp") (e.preventDefault(), e.stopPropagation(), move(-1));
      }}
    >
      {options.map((o) => {
        const active = o.value === value;
        const button = (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={active}
            aria-disabled={o.disabled || undefined}
            tabIndex={active ? 0 : -1}
            onClick={() => !o.disabled && onChange(o.value)}
            className={cn(
              "relative whitespace-nowrap rounded-[4px] font-medium transition-[background-color,color,transform] duration-150 active:scale-[0.96]",
              size === "sm" ? "h-6 px-2 text-[12.5px]" : "h-7 px-2.5 text-[13px]",
              active ? "bg-raised text-text shadow-[inset_0_-2px_0_var(--drv)]" : "text-text-2 hover:text-text",
              o.disabled && "cursor-not-allowed text-text-2/50 hover:text-text-2/50",
            )}
          >
            {o.label}
          </button>
        );
        return o.hint ? (
          <Tooltip key={o.value}>
            <TooltipTrigger asChild>{button}</TooltipTrigger>
            <TooltipContent className="max-w-60">{o.hint}</TooltipContent>
          </Tooltip>
        ) : (
          button
        );
      })}
    </div>
  );
}
