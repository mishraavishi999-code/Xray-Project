import { ShieldAlert } from "lucide-react";

export function ResearchDisclaimerBanner() {
  return (
    <div
      role="region"
      aria-label="Educational research prototype notice"
      className="border-b border-[#1e314d] bg-[#081221] px-4 py-2 text-xs text-[#9fb0c7]"
    >
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-[#d99b43]" aria-hidden="true" />
          <span>
            <strong className="text-[#edf2f7]">Educational Research Prototype:</strong>{" "}
            Trained on 1988 UCI Cleveland data (<span className="font-mono-num">n = 303</span>). Not clinically validated for medical diagnosis or patient care.
          </span>
        </div>
        <span className="hidden md:inline font-mono-num text-[11px] text-[#6c829f]">
          TRIPOD+AI ALIGNED · LOCAL INFERENCE ONLY
        </span>
      </div>
    </div>
  );
}
