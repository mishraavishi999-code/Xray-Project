import Link from "next/link";

export function Footer() {
  return (
    <footer className="border-t border-[#1e314d] bg-[#060d18] mt-20">
      <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
        <div className="grid gap-8 md:grid-cols-3 text-xs text-[#9fb0c7]">
          <div className="space-y-2">
            <p className="text-sm font-semibold text-[#edf2f7]">CardioLens AI</p>
            <p className="leading-relaxed">
              Reproducible research platform examining cross-hospital cardiovascular risk generalization, feature missingness, calibration, and explainable ML across 920 UCI records.
            </p>
          </div>
          <div className="space-y-2">
            <p className="font-semibold uppercase tracking-wider text-[#edf2f7]">Platform Routes</p>
            <div className="grid grid-cols-2 gap-1.5">
              <Link href="/predict" className="hover:text-[#2dd4bf]">Risk Workbench</Link>
              <Link href="/models" className="hover:text-[#2dd4bf]">Model Registry</Link>
              <Link href="/compare" className="hover:text-[#2dd4bf]">Model Compare</Link>
              <Link href="/research" className="hover:text-[#2dd4bf]">Research Lab</Link>
              <Link href="/methodology" className="hover:text-[#2dd4bf]">Methodology</Link>
              <Link href="/about" className="hover:text-[#2dd4bf]">About &amp; Ethics</Link>
            </div>
          </div>
          <div className="space-y-2">
            <p className="font-semibold uppercase tracking-wider text-[#edf2f7]">Scientific Safeguards</p>
            <p className="leading-relaxed text-[#6c829f]">
              Educational research prototype only. Zero runtime training. Zero external transmission of clinical inputs. Feature attributions indicate statistical reliance, not causation.
            </p>
          </div>
        </div>
      </div>
    </footer>
  );
}
