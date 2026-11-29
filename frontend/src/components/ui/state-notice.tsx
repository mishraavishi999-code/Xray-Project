import * as React from "react";
import { AlertCircle, Info, ShieldAlert } from "lucide-react";
import { cn } from "@/lib/utils";

export function StateNotice({
  tone = "info",
  title,
  message,
  className,
  action,
}: {
  tone?: "info" | "warning" | "error";
  title: string;
  message: string;
  className?: string;
  action?: React.ReactNode;
}) {
  const styles = {
    info: "border-[#1e314d] bg-[#0c1626] text-[#9fb0c7]",
    warning: "border-[#d99b43]/45 bg-[rgba(217,155,67,0.08)] text-[#f2c98a]",
    error: "border-[#e06c64]/50 bg-[rgba(224,108,100,0.09)] text-[#f4a39d]",
  }[tone];

  const Icon = tone === "error" ? AlertCircle : tone === "warning" ? ShieldAlert : Info;

  return (
    <div role={tone === "error" ? "alert" : "status"} className={cn("rounded-md border p-4", styles, className)}>
      <div className="flex items-start gap-3">
        <Icon className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
        <div className="space-y-1 flex-1">
          <p className="text-sm font-semibold text-[#edf2f7]">{title}</p>
          <p className="text-xs leading-relaxed opacity-90">{message}</p>
          {action ? <div className="pt-2">{action}</div> : null}
        </div>
      </div>
    </div>
  );
}
