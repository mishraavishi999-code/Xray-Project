"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { ArrowRight, FlaskConical, GitBranch, Layers, ShieldCheck } from "lucide-react";
import { apiClient, ApiClientError } from "@/lib/api-client";
import { useReducedMotion } from "@/lib/use-reduced-motion";
import { formatMetric } from "@/lib/utils";
import type {
  BenchmarkMetricRow,
  ExternalValidationRow,
  ModelArtifactMeta,
} from "@/types/api";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Panel, PanelBody, PanelHeader } from "@/components/ui/panel";
import { StateNotice } from "@/components/ui/state-notice";
import { CardiacNetworkHero } from "@/components/visuals/CardiacNetworkHero";
import { ScrollNarrative } from "@/components/visuals/ScrollNarrative";
import {
  BenchmarkBarChart,
  ExternalCohortChart,
} from "@/components/charts/ScientificCharts";

const COHORT_CARDS = [
  { name: "Cleveland Clinic", n: 303, prevalence: "45.9% positive", missing: "6 missing cells", role: "Development & Nested CV" },
  { name: "Hungarian Institute", n: 294, prevalence: "36.1% positive", missing: "782 missing (99% ca)", role: "External Evaluation (Exploratory)" },
  { name: "University Hosp. Switzerland", n: 123, prevalence: "93.5% positive (8 neg.)", missing: "273 missing + 123 chol=0", role: "External Evaluation (Exploratory)" },
  { name: "VA Long Beach", n: 200, prevalence: "74.5% positive", missing: "698 missing + 49 chol=0", role: "External Evaluation (Exploratory)" },
];

export default function HomePage() {
  const reducedMotion = useReducedMotion();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [models, setModels] = useState<ModelArtifactMeta[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkMetricRow[]>([]);
  const [externals, setExternals] = useState<ExternalValidationRow[]>([]);
  const [explainerNote, setExplainerNote] = useState<string | null>(null);
  const [explainerHighlights, setExplainerHighlights] = useState<{
    lr_shap_5fold_spearman: number | null;
    rf_shap_5fold_spearman: number | null;
    hungary_lr_ca_mean_abs_shap: number | null;
    hungary_lr_ca_share_pct: number | null;
    max_oof_additivity_error: number | null;
  } | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [modelsRes, metricsRes, extRes, summaryRes] = await Promise.all([
          apiClient.getModels(),
          apiClient.getResearchMetrics(),
          apiClient.getExternalValidation(),
          apiClient.getResearchSummary(),
        ]);
        if (!active) return;
        setModels(modelsRes.models);
        setBenchmarks(metricsRes.benchmark_v2_summary);
        setExternals(extRes.external_validation);
        setExplainerNote(summaryRes.explainability_overview.caveat);
        setExplainerHighlights(summaryRes.explainability_overview.highlights ?? null);
      } catch (err) {
        if (!active) return;
        const msg =
          err instanceof ApiClientError
            ? err.message
            : "Failed to load live research metrics from backend.";
        setError(msg);
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const revealMotion = reducedMotion
    ? {}
    : {
        initial: { opacity: 0, y: 16 },
        whileInView: { opacity: 1, y: 0 },
        viewport: { once: true, amount: 0.2 },
        transition: { duration: 0.5 },
      };

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 space-y-24 py-12">
      {/* Section 1: Cinematic Hero */}
      <section aria-labelledby="hero-heading" className="grid gap-10 lg:grid-cols-12 items-center">
        <div className="lg:col-span-6 space-y-6">
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="teal">Cross-Cohort Cardiac ML</Badge>
            <Badge tone="neutral">4 Hospitals · n = 920</Badge>
          </div>
          <h1
            id="hero-heading"
            className="text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.08] text-[#edf2f7]"
          >
            Beyond prediction. Understand the heart.
          </h1>
          <p className="text-base leading-relaxed text-[#9fb0c7] max-w-xl">
            CardioLens AI pairs leakage-free tabular machine learning with cross-hospital generalization audits, probability calibration, and exact clinical-feature SHAP attributions across the UCI Heart Disease cohorts.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link href="/predict">
              <Button size="lg">
                Start Prediction <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Button>
            </Link>
            <Link href="/research">
              <Button variant="outline" size="lg">
                Explore Research
              </Button>
            </Link>
          </div>
          <div className="grid grid-cols-3 gap-4 pt-4 border-t border-[#1e314d]">
            <div>
              <p className="font-mono-num text-xl font-semibold text-[#edf2f7]">5 × 3</p>
              <p className="text-xs text-[#6c829f]">Nested Stratified CV</p>
            </div>
            <div>
              <p className="font-mono-num text-xl font-semibold text-[#14b8a6]">16</p>
              <p className="text-xs text-[#6c829f]">SHA-256 Frozen Pipelines</p>
            </div>
            <div>
              <p className="font-mono-num text-xl font-semibold text-[#edf2f7]">0</p>
              <p className="text-xs text-[#6c829f]">Runtime Training Calls</p>
            </div>
          </div>
        </div>

        <div className="lg:col-span-6">
          <CardiacNetworkHero />
        </div>
      </section>

      {/* Section 2: Problem Introduction */}
      <motion.section {...revealMotion} aria-labelledby="problem-heading" className="border-t border-[#1e314d] pt-14 space-y-6">
        <p className="font-mono-num text-xs uppercase tracking-widest text-[#14b8a6]">
          01 · Why Internal Accuracy Misleads
        </p>
        <div className="grid gap-8 lg:grid-cols-12">
          <div className="lg:col-span-6">
            <h2 id="problem-heading" className="text-2xl sm:text-3xl font-semibold tracking-tight text-[#edf2f7]">
              Strong single-hospital AUC hides fragility under missing tests and prevalence shift.
            </h2>
          </div>
          <div className="lg:col-span-6 space-y-4 text-sm leading-relaxed text-[#9fb0c7]">
            <p>
              Evaluating classifiers solely by accuracy or single-center ROC-AUC obscures calibration drift, imbalanced class priors, and heavy reliance on diagnostic tests like coronary fluoroscopy (<code className="text-[#edf2f7]">ca</code>) or thallium imaging (<code className="text-[#edf2f7]">thal</code>) that are missing in up to 99% of external hospital records.
            </p>
            <p>
              When an unmeasured variable is silently imputed to a Cleveland baseline median—or encoded as zero—models can systematically under-predict disease risk in external populations.
            </p>
          </div>
        </div>
      </motion.section>

      {/* Section 3: Clinical Data Journey */}
      <section aria-label="Clinical data journey" className="border-t border-[#1e314d] pt-14">
        <ScrollNarrative />
      </section>

      {/* Section 4: Model Laboratory Preview */}
      <motion.section {...revealMotion} aria-labelledby="lab-heading" className="border-t border-[#1e314d] pt-14 space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-2">
            <p className="font-mono-num text-xs uppercase tracking-widest text-[#14b8a6]">
              03 · Model Laboratory Preview
            </p>
            <h2 id="lab-heading" className="text-2xl font-semibold text-[#edf2f7]">
              Verified Cleveland Nested-CV Benchmark &amp; Serving Registry
            </h2>
          </div>
          <Link href="/models">
            <Button variant="secondary" size="sm">View All {models.length || ""} Artifacts</Button>
          </Link>
        </div>

        {loading ? (
          <StateNotice title="Loading model laboratory metrics" message="Fetching live benchmark results and artifact metadata from the FastAPI backend..." />
        ) : error ? (
          <StateNotice tone="error" title="Backend API Unavailable" message={error} />
        ) : (
          <div className="grid gap-6 lg:grid-cols-12">
            <Panel className="lg:col-span-7">
              <PanelHeader>
                <span className="text-sm font-semibold text-[#edf2f7]">Mean Outer-Fold ROC-AUC (Cleveland n = 303)</span>
                <Badge tone="teal">Primary Selection Metric</Badge>
              </PanelHeader>
              <PanelBody>
                <BenchmarkBarChart data={benchmarks} />
              </PanelBody>
            </Panel>

            <Panel className="lg:col-span-5">
              <PanelHeader>
                <span className="text-sm font-semibold text-[#edf2f7]">Top Internal Candidates</span>
                <span className="font-mono-num text-[11px] text-[#6c829f]">Nadeau–Bengio 95% CI</span>
              </PanelHeader>
              <PanelBody className="space-y-3">
                {benchmarks.slice(0, 5).map((row) => (
                  <div key={row.slug} className="border border-[#1e314d] bg-[#081221] rounded p-3 flex items-center justify-between gap-3">
                    <div>
                      <p className="text-sm font-medium text-[#edf2f7]">{row.model}</p>
                      <p className="font-mono-num text-[11px] text-[#6c829f]">
                        NB 95% CI [{formatMetric(row.roc_auc_ci95_nb_lower, 3)}, {formatMetric(row.roc_auc_ci95_nb_upper, 3)}]
                      </p>
                    </div>
                    <div className="text-right font-mono-num">
                      <p className="text-sm font-semibold text-[#14b8a6]">{formatMetric(row.roc_auc_mean, 4)}</p>
                      <p className="text-[11px] text-[#9fb0c7]">Brier {formatMetric(row.brier_mean, 4)}</p>
                    </div>
                  </div>
                ))}
              </PanelBody>
            </Panel>
          </div>
        )}
      </motion.section>

      {/* Section 5: Cross-Hospital Generalization */}
      <motion.section {...revealMotion} aria-labelledby="generalization-heading" className="border-t border-[#1e314d] pt-14 space-y-6">
        <div className="space-y-2">
          <p className="font-mono-num text-xs uppercase tracking-widest text-[#14b8a6]">
            04 · Cross-Hospital Generalization (Exploratory)
          </p>
          <h2 id="generalization-heading" className="text-2xl font-semibold text-[#edf2f7]">
            Four UCI Hospital Cohorts &amp; Frozen-Pipeline Transfer
          </h2>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {COHORT_CARDS.map((c) => (
            <Panel key={c.name}>
              <PanelBody className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-[#edf2f7]">{c.name}</span>
                  <span className="font-mono-num text-xs text-[#14b8a6]">n={c.n}</span>
                </div>
                <p className="font-mono-num text-xs text-[#9fb0c7]">{c.prevalence}</p>
                <p className="text-xs text-[#e06c64]">{c.missing}</p>
                <p className="text-[11px] text-[#6c829f] pt-1 border-t border-[#1e314d]">{c.role}</p>
              </PanelBody>
            </Panel>
          ))}
        </div>

        {!loading && !error && externals.length > 0 ? (
          <Panel>
            <PanelHeader>
              <span className="text-sm font-semibold text-[#edf2f7]">Frozen Cleveland Models Evaluated on Zero-Corrected External Hospitals</span>
              <Badge tone="amber">Exploratory Evaluation</Badge>
            </PanelHeader>
            <PanelBody>
              <ExternalCohortChart data={externals} />
            </PanelBody>
          </Panel>
        ) : null}
      </motion.section>

      {/* Section 6: Explainability */}
      <motion.section {...revealMotion} aria-labelledby="explain-heading" className="border-t border-[#1e314d] pt-14 space-y-6">
        <div className="grid gap-8 lg:grid-cols-12 items-center">
          <div className="lg:col-span-6 space-y-4">
            <p className="font-mono-num text-xs uppercase tracking-widest text-[#14b8a6]">
              05 · Transparent Attribution
            </p>
            <h2 id="explain-heading" className="text-2xl font-semibold text-[#edf2f7]">
              Auditing feature reliance—and surfacing why missingness shifts predictions.
            </h2>
            <p className="text-sm leading-relaxed text-[#9fb0c7]">
              Analytical SHAP explanations aggregate one-hot encodings back to the 13 original clinical variables with machine-precision local accuracy. Models without exact linear or tree explainers explicitly report <code className="text-[#edf2f7]">unavailable</code> rather than fabricating attributions.
            </p>
            {explainerNote ? (
              <p className="text-xs text-[#9fb0c7] border-l-2 border-[#e06c64] pl-3">{explainerNote}</p>
            ) : null}
            <Link href="/predict" className="inline-block pt-1">
              <Button variant="outline" size="sm">Inspect Local SHAP in Workbench</Button>
            </Link>
          </div>
          <Panel className="lg:col-span-6">
            <PanelHeader>
              <span className="text-sm font-semibold text-[#edf2f7]">Verified Explainability Findings</span>
              <Badge tone="teal">
                {explainerHighlights?.max_oof_additivity_error !== undefined && explainerHighlights?.max_oof_additivity_error !== null
                  ? `OOF Δ ≤ ${explainerHighlights.max_oof_additivity_error.toExponential(1)}`
                  : "Live Additivity Verified"}
              </Badge>
            </PanelHeader>
            <PanelBody className="space-y-3 text-xs text-[#9fb0c7]">
              <div className="flex justify-between border-b border-[#1e314d] pb-2">
                <span>Logistic Regression 5-Fold SHAP Rank Stability</span>
                <span className="font-mono-num text-[#14b8a6]">
                  {loading ? "Loading..." : `Spearman ρ = ${formatMetric(explainerHighlights?.lr_shap_5fold_spearman, 4)}`}
                </span>
              </div>
              <div className="flex justify-between border-b border-[#1e314d] pb-2">
                <span>Random Forest 5-Fold SHAP Rank Stability</span>
                <span className="font-mono-num text-[#14b8a6]">
                  {loading ? "Loading..." : `Spearman ρ = ${formatMetric(explainerHighlights?.rf_shap_5fold_spearman, 4)}`}
                </span>
              </div>
              <div className="flex justify-between border-b border-[#1e314d] pb-2">
                <span>Imputed ca=0 Mean |SHAP| in Hungary (LR)</span>
                <span className="font-mono-num text-[#e06c64]">
                  {loading
                    ? "Loading..."
                    : `${formatMetric(explainerHighlights?.hungary_lr_ca_mean_abs_shap, 3)} (${formatMetric(explainerHighlights?.hungary_lr_ca_share_pct, 1)}% share)`}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Unsupported Black-Box Local SHAP Policy</span>
                <span className="font-mono-num text-[#edf2f7]">Explicit &quot;unavailable&quot;</span>
              </div>
            </PanelBody>
          </Panel>
        </div>
      </motion.section>

      {/* Section 7: Research & Methodology */}
      <motion.section {...revealMotion} aria-labelledby="methodology-heading" className="border-t border-[#1e314d] pt-14 space-y-6">
        <div className="space-y-2">
          <p className="font-mono-num text-xs uppercase tracking-widest text-[#14b8a6]">
            06 · Reproducible Science &amp; Governance
          </p>
          <h2 id="methodology-heading" className="text-2xl font-semibold text-[#edf2f7]">
            Research Objectives, Limitations &amp; Manuscript Provenance
          </h2>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <Panel>
            <PanelBody className="space-y-2">
              <FlaskConical className="h-4 w-4 text-[#14b8a6]" aria-hidden="true" />
              <h3 className="text-sm font-semibold text-[#edf2f7]">Zero-Leakage Protocol</h3>
              <p className="text-xs leading-relaxed text-[#9fb0c7]">
                Imputation, scaling, encoding, hyperparameter search, and sigmoid calibration fit exclusively within Cleveland training folds.
              </p>
            </PanelBody>
          </Panel>
          <Panel>
            <PanelBody className="space-y-2">
              <Layers className="h-4 w-4 text-[#14b8a6]" aria-hidden="true" />
              <h3 className="text-sm font-semibold text-[#edf2f7]">Exploratory Discipline</h3>
              <p className="text-xs leading-relaxed text-[#9fb0c7]">
                External cohorts (Hungary, Switzerland with only 8 negatives, VA Long Beach) are explicitly separated from model selection.
              </p>
            </PanelBody>
          </Panel>
          <Panel>
            <PanelBody className="space-y-2">
              <ShieldCheck className="h-4 w-4 text-[#d99b43]" aria-hidden="true" />
              <h3 className="text-sm font-semibold text-[#edf2f7]">Manuscript &amp; Codebase</h3>
              <p className="text-xs leading-relaxed text-[#9fb0c7]">
                Every table and chart traces to serialized CSV/JSON artifacts in <code className="text-[#edf2f7]">results/</code> and <code className="text-[#edf2f7]">paper/manuscript.md</code>.
              </p>
            </PanelBody>
          </Panel>
        </div>

        <div className="flex flex-wrap gap-3">
          <Link href="/methodology">
            <Button variant="secondary" size="sm">Read Full Methodology</Button>
          </Link>
          <Link href="/about">
            <Button variant="outline" size="sm">
              <GitBranch className="h-3.5 w-3.5" aria-hidden="true" /> Ethics &amp; Repository Details
            </Button>
          </Link>
        </div>
      </motion.section>
    </div>
  );
}
