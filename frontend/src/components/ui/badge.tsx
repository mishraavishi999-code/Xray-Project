import * as React from "react";
import { cn } from "@/lib/utils";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: "neutral" | "teal" | "coral" | "amber";
}

export function Badge({ className, tone = "neutral", ...props }: BadgeProps) {
  const tones: Record<NonNullable<BadgeProps["tone"]>, string> = {
    neutral: "bg-[#122035] text-[#9fb0c7] border-[#2d466b]",
    teal: "bg-[rgba(20,184,166,0.14)] text-[#2dd4bf] border-[#14b8a6]/40",
    coral: "bg-[rgba(224,108,100,0.14)] text-[#f08c85] border-[#e06c64]/40",
    amber: "bg-[rgba(217,155,67,0.14)] text-[#eab366] border-[#d99b43]/40",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium uppercase tracking-wider border",
        tones[tone],
        className
      )}
      {...props}
    />
  );
}
