"use client";

import { useEffect, useRef } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { useReducedMotion } from "@/lib/use-reduced-motion";

gsap.registerPlugin(ScrollTrigger);

const PIPELINE_STEPS = [
  {
    code: "01",
    title: "Raw Clinical Schema Ingestion",
    detail:
      "13 UCI predictors enter as strictly typed values. Unmeasured tests remain null (NaN)—never silently replaced with zero, and zero-coded cholesterol or resting BP records are explicitly flagged.",
    tag: "ZERO SILENT IMPUTATION",
  },
  {
    code: "02",
    title: "Fold-Fitted ColumnTransformer",
    detail:
      "Continuous features undergo training-fold median imputation (plus StandardScaler for linear, SVM, k-NN, and MLP models); nominal features (cp, restecg, slope, thal) use mode imputation + one-hot encoding.",
    tag: "LEAKAGE-FREE PIPELINE",
  },
  {
    code: "03",
    title: "Frozen Inference & Sigmoid Calibration",
    detail:
      "Pre-trained, SHA-256 verified Cleveland pipelines score probabilities at startup without runtime training. Sigmoid Platt scaling is fitted strictly inside Cleveland folds.",
    tag: "SHA-256 ARTIFACT STORE",
  },
  {
    code: "04",
    title: "Additive Clinical Attribution (SHAP)",
    detail:
      "LinearExplainer and TreeExplainer sum dummy-column Shapley values back to the original clinical variables with <1e-6 local additivity error—or return explicit unavailable status.",
    tag: "EXACT LOCAL ACCURACY",
  },
];

export function ScrollNarrative() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    if (reducedMotion || !containerRef.current) return;
    const ctx = gsap.context(() => {
      gsap.from(".pipeline-reveal-step", {
        y: 22,
        opacity: 0,
        duration: 0.65,
        stagger: 0.14,
        ease: "power2.out",
        scrollTrigger: {
          trigger: containerRef.current,
          start: "top 78%",
          once: true,
        },
      });
    }, containerRef);

    return () => ctx.revert();
  }, [reducedMotion]);

  return (
    <div ref={containerRef} className="grid gap-10 lg:grid-cols-12 items-start">
      <div className="lg:col-span-5 lg:sticky lg:top-24 space-y-4">
        <p className="font-mono-num text-xs uppercase tracking-widest text-[#14b8a6]">
          02 · Clinical Data Journey
        </p>
        <h2 className="text-2xl sm:text-3xl font-semibold tracking-tight text-[#edf2f7]">
          From raw hospital records to verified, traceable attribution.
        </h2>
        <p className="text-sm leading-relaxed text-[#9fb0c7]">
          Across 920 patients from Cleveland, Hungary, Switzerland, and VA Long Beach, naive pre-split preprocessing or missing-as-zero coding silently distorts probabilities. Every prediction flows through a deterministic, leakage-free pipeline.
        </p>
        <div className="border-l-2 border-[#14b8a6] pl-4 py-1 text-xs text-[#9fb0c7]">
          No external hospital outcomes ever participate in feature scaling, imputation fitting, hyperparameter search, or calibration.
        </div>
      </div>

      <div className="lg:col-span-7 space-y-4">
        {PIPELINE_STEPS.map((step) => (
          <div
            key={step.code}
            className="pipeline-reveal-step border border-[#1e314d] bg-[#0c1626] rounded-md p-5 space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono-num text-xs font-semibold text-[#14b8a6]">
                STAGE {step.code}
              </span>
              <span className="font-mono-num text-[10px] tracking-wider text-[#6c829f] border border-[#1e314d] px-2 py-0.5 rounded">
                {step.tag}
              </span>
            </div>
            <h3 className="text-base font-semibold text-[#edf2f7]">{step.title}</h3>
            <p className="text-sm leading-relaxed text-[#9fb0c7]">{step.detail}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
