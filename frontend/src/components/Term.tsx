import type { ReactNode } from "react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { GLOSSARY, type GlossaryTerm } from "@/copy/glossary";

/** A jargon word with its plain-English meaning on hover or focus. */
export function Term({ term, children }: { term: GlossaryTerm; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          className="cursor-help underline decoration-text-2/60 decoration-dotted underline-offset-[3px] hover:decoration-current"
        >
          {children}
        </button>
      </TooltipTrigger>
      <TooltipContent className="max-w-[17rem] text-[13px] leading-snug">{GLOSSARY[term]}</TooltipContent>
    </Tooltip>
  );
}
