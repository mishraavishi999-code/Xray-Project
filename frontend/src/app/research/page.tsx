"use client";

import { useEffect, useMemo, useState } from "react";
import { apiClient, ApiClientError } from "@/lib/api-client";
import { formatMetric } from "@/lib/utils";
import type {
  AblationRow,
  BenchmarkMetricRow,
  CalibrationMetricRow,
  ExperimentMetaRecord,
  ExternalValidationRow,
  ManuscriptResponse,
  ReliabilityBinRow,
  ResultsManifestResponse,
  SimulatedMcarRow,
} from "@/types/api";
import { Badge } from "@/components/ui/badge";
import { Panel, PanelBody, PanelHeader } from "@/components/ui/panel";
import { StateNotice } from "@/components/ui/state-notice";
import {
  BenchmarkBarChart,
  ExternalCohortChart,
  FalseNegativeComparisonChart,
  FeatureAblationChart,
  FourCohortMetricChart,
  ReliabilityCurveChart,
} from "@/components/charts/ScientificCharts";

type ResearchTab = "lab" | "external" | "robustness" | "figures" | "manuscript";
type CohortFilter = "All 4 Cohorts" | "Cleveland" | "Hungary" | "Switzerland" | "VA Long Beach";
type MetricChoice = "roc_auc" | "pr_auc" | "brier" | "sensitivity" | "specificity" | "f1";
type FeatureConfigChoice = "F0_All13" | "F1_No_ca" | "F2_No_ca_thal" | "F3_No_ca_thal_slope" | "F4_Shared9";
type SortDir = "asc" | "desc";

const METRIC_LABELS: Record<MetricChoice, { label: string; definition: string }> = {
  roc_auc: {
    label: "ROC-AUC",
    definition: "Area under Receiver Operating Characteristic curve; threshold-free discrimination across cutoffs.",
  },
  pr_auc: {
    label: "PR-AUC (Average Precision)",
    definition: "Average Precision (AP = sum (R_n - R_{n-1}) P_n); sensitive to positive-class prevalence.",
  },
  brier: {
    label: "Brier Score (lower is better)",
    definition: "Mean squared difference between predicted probability and observed binary outcome (y in {0,1}).",
  },
  sensitivity: {
    label: "Sensitivity (Recall)",
    definition: "TP / (TP + FN) evaluated at the fixed classification probability threshold of 0.50.",
  },
  specificity: {
    label: "Specificity",
    definition: "TN / (TN + FP) evaluated at the fixed classification probability threshold of 0.50.",
  },
  f1: {
    label: "F1 Score",
    definition: "Harmonic mean of precision and sensitivity evaluated at cutoff 0.50.",
  },
};

const FEATURE_CONFIGS: Array<{ id: FeatureConfigChoice; label: string; detail: string }> = [
  { id: "F0_All13", label: "All 13 Features", detail: "Complete clinical + stress + imaging schema" },
  { id: "F1_No_ca", label: "Without ca (12)", detail: "Excludes fluoroscopy vessels (ca)" },
  { id: "F2_No_ca_thal", label: "Without ca & thal (11)", detail: "Excludes fluoroscopy (ca) & thallium defect (thal)" },
  { id: "F3_No_ca_thal_slope", label: "Without ca, thal, slope (10)", detail: "Excludes specialized stress slope & imaging" },
  { id: "F4_Shared9", label: "Shared 9 Features", detail: "Common core excluding fbs, slope, ca, thal" },
];

export default function ResearchPage() {
  const [tab, setTab] = useState<ResearchTab>("lab");
  const [cohortFilter, setCohortFilter] = useState<CohortFilter>("All 4 Cohorts");
  const [hospitalFilter, setHospitalFilter] = useState<"Hungary" | "Switzerland" | "VA Long Beach">("VA Long Beach");
  const [metricChoice, setMetricChoice] = useState<MetricChoice>("roc_auc");
  const [featureConfig, setFeatureConfig] = useState<FeatureConfigChoice>("F0_All13");
  const [extMode, setExtMode] = useState<"zero_corrected_external" | "raw_external">("zero_corrected_external");
  const [selectedModels, setSelectedModels] = useState<string[]>([
    "Soft Voting (Calibrated)",
    "Logistic Regression",
    "Random Forest",
    "MLP Classifier",
    "XGBoost",
  ]);
  const [sortCol, setSortCol] = useState<string>("roc_auc_mean");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [calCohort, setCalCohort] = useState("Cleveland OOF");
  const [calModel, setCalModel] = useState("Random Forest");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkMetricRow[]>([]);
  const [externals, setExternals] = useState<ExternalValidationRow[]>([]);
  const [ablation, setAblation] = useState<AblationRow[]>([]);
  const [simulatedMcar, setSimulatedMcar] = useState<SimulatedMcarRow[]>([]);
  const [calMetrics, setCalMetrics] = useState<CalibrationMetricRow[]>([]);
  const [calBins, setCalBins] = useState<ReliabilityBinRow[]>([]);
  const [manifest, setManifest] = useState<ResultsManifestResponse | null>(null);
  const [manuscript, setManuscript] = useState<ManuscriptResponse | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [mRes, eRes, aRes, cRes, manRes, msRes] = await Promise.all([
          apiClient.getResearchMetrics(),
          apiClient.getExternalValidation(),
          apiClient.getAblation(),
          apiClient.getCalibration(),
          apiClient.getResearchManifest(),
          apiClient.getManuscript(),
        ]);
        if (!active) return;
        setBenchmarks(mRes.benchmark_v2_summary);
        setExternals(eRes.external_validation);
        setAblation(aRes.feature_ablation);
        setSimulatedMcar(aRes.simulated_mcar_missingness);
        setCalMetrics(cRes.calibration_metrics);
        setCalBins(cRes.reliability_bins);
        setManifest(manRes);
        setManuscript(msRes);
      } catch (err) {
        if (!active) return;
        setError(err instanceof ApiClientError ? err.message : "Unable to load research datasets.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const allModelNames = useMemo(() => benchmarks.map((b) => b.model), [benchmarks]);

  function toggleModel(name: string) {
    setSelectedModels((prev) =>
      prev.includes(name) ? (prev.length > 1 ? prev.filter((m) => m !== name) : prev) : [...prev, name]
    );
  }

  function handleSort(col: string) {
    if (sortCol === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortCol(col);
      setSortDir(col.includes("brier") || col === "fn" ? "asc" : "desc");
    }
  }

  const sortedBenchmarks = useMemo(() => {
    const filtered = benchmarks.filter((b) => selectedModels.includes(b.model));
    const keyMap: Record<string, keyof BenchmarkMetricRow> = {
      model: "model",
      roc_auc_mean: "roc_auc_mean",
      pr_auc_mean: "pr_auc_mean",
      sensitivity_mean: "sensitivity_mean",
      specificity_mean: "specificity_mean",
      f1_mean: "f1_mean",
      mcc_mean: "mcc_mean",
      brier_mean: "brier_mean",
    };
    const k = keyMap[sortCol] ?? "roc_auc_mean";
    return [...filtered].sort((a, b) => {
      const av = a[k];
      const bv = b[k];
      if (typeof av === "string" && typeof bv === "string") {
        return sortDir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      const na = typeof av === "number" ? av : -Infinity;
      const nb = typeof bv === "number" ? bv : -Infinity;
      return sortDir === "asc" ? na - nb : nb - na;
    });
  }, [benchmarks, selectedModels, sortCol, sortDir]);

  const filteredExternals = useMemo(() => {
    return externals
      .filter((r) => r.data_mode === extMode && selectedModels.includes(r.model))
      .filter((r) => (cohortFilter === "All 4 Cohorts" || cohortFilter === "Cleveland" ? r.hospital === hospitalFilter : r.hospital === cohortFilter))
      .sort((a, b) => {
        const av = a[metricChoice];
        const bv = b[metricChoice];
        const na = typeof av === "number" ? av : -Infinity;
        const nb = typeof bv === "number" ? bv : -Infinity;
        return metricChoice === "brier" ? na - nb : nb - na;
      });
  }, [externals, extMode, selectedModels, cohortFilter, hospitalFilter, metricChoice]);

  const filteredAblation = useMemo(() => {
    const site = cohortFilter === "Hungary" || cohortFilter === "Switzerland" || cohortFilter === "VA Long Beach" ? cohortFilter : hospitalFilter;
    return ablation.filter(
      (r) => r.hospital === site && r.feature_set === featureConfig && selectedModels.includes(r.model)
    );
  }, [ablation, cohortFilter, hospitalFilter, featureConfig, selectedModels]);

  const experimentsMap = useMemo(() => {
    const map: Record<string, ExperimentMetaRecord> = {};
    for (const exp of manifest?.experiments ?? []) {
      map[exp.experiment_id] = exp;
    }
    return map;
  }, [manifest]);

  const figurePairs = useMemo(() => {
    const figs = (manifest?.aggregate_downloads ?? []).filter((d) => d.kind === "figure");
    const byStem = new Map<
      string,
      {
        stem: string;
        experiment_id: string;
        svg?: (typeof figs)[number];
        png?: (typeof figs)[number];
        caption: string;
        interpretation: string;
      }
    >();
    for (const f of figs) {
      const stem = f.filename.replace(/\.(svg|png)$/i, "");
      const groupKey = `${f.experiment_id}/${stem}`;
      const existing = byStem.get(groupKey) ?? {
        stem: f.filename.replace(/\.(svg|png)$/i, ""),
        experiment_id: f.experiment_id,
        caption: f.caption || f.filename,
        interpretation: f.plain_language_interpretation || "",
      };
      if (f.format === "svg") existing.svg = f;
      if (f.format === "png") existing.png = f;
      byStem.set(groupKey, existing);
    }
    return Array.from(byStem.values());
  }, [manifest]);

  const TABS: Array<{ id: ResearchTab; label: string }> = [
    { id: "lab", label: "Model Comparison Lab" },
    { id: "external", label: "Cross-Hospital Explorer" },
    { id: "robustness", label: "Feature Robustness" },
    { id: "figures", label: "ROC, PR, Calibration & Figures" },
    { id: "manuscript", label: "Manuscript & Public Downloads" },
  ];

  const fourCohortMetric: "roc_auc" | "brier" | "sensitivity" | "specificity" | "f1" =
    metricChoice === "pr_auc" ? "roc_auc" : metricChoice;

  const benchExp = experimentsMap["benchmark_v2"];
  const crossExp = experimentsMap["cross_cohort_v2"];

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="space-y-3 border-b border-[#1e314d] pb-6">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="teal">Model Comparison Laboratory</Badge>
          {manifest ? (
            <>
              <Badge tone="neutral">Model {manifest.model_version}</Badge>
              <Badge tone="amber">{manifest.manifest_version}</Badge>
            </>
          ) : null}
        </div>
        <h1 className="text-3xl font-semibold tracking-tight text-[#edf2f7]">
          Research Dashboard &amp; Cross-Hospital Generalization Explorer
        </h1>
        <p className="text-sm text-[#9fb0c7] max-w-4xl">
          Every metric, confidence interval, confusion matrix, and publication figure is fetched live from the FastAPI backend and backed by serialized experiment CSVs and{" "}
          <span className="font-mono-num text-[#edf2f7]">results/manifest.json</span>. Development cross-validation (Cleveland) is strictly separated from exploratory external evaluations (Hungary, Switzerland, VA Long Beach).
        </p>
      </div>

      {/* Persistent Global Laboratory Controls */}
      {!loading && !error ? (
        <Panel>
          <PanelHeader>
            <span className="text-sm font-semibold text-[#edf2f7]">Laboratory Filter Controls</span>
            <span className="text-xs font-mono-num text-[#9fb0c7]">
              Selected Models: {selectedModels.length}/{allModelNames.length}
            </span>
          </PanelHeader>
          <PanelBody className="space-y-4">
            <div className="grid gap-4 md:grid-cols-4">
              <div className="space-y-1">
                <label htmlFor="cohort-select" className="block text-[11px] uppercase tracking-wider text-[#6c829f]">
                  Cohort View
                </label>
                <select
                  id="cohort-select"
                  value={cohortFilter}
                  onChange={(e) => setCohortFilter(e.target.value as CohortFilter)}
                  className="w-full rounded border border-[#1e314d] bg-[#091425] px-2.5 py-1.5 text-xs text-[#edf2f7]"
                >
                  <option value="All 4 Cohorts">All 4 Cohorts (Internal + Exploratory)</option>
                  <option value="Cleveland">Cleveland (Internal Nested 5x3 CV)</option>
                  <option value="Hungary">Hungary (Exploratory External)</option>
                  <option value="Switzerland">Switzerland (Exploratory External)</option>
                  <option value="VA Long Beach">VA Long Beach (Exploratory External)</option>
                </select>
              </div>

              <div className="space-y-1">
                <label htmlFor="metric-select" className="block text-[11px] uppercase tracking-wider text-[#6c829f]">
                  Primary Metric
                </label>
                <select
                  id="metric-select"
                  value={metricChoice}
                  onChange={(e) => setMetricChoice(e.target.value as MetricChoice)}
                  className="w-full rounded border border-[#1e314d] bg-[#091425] px-2.5 py-1.5 text-xs text-[#edf2f7]"
                >
                  {Object.entries(METRIC_LABELS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label htmlFor="feature-config-select" className="block text-[11px] uppercase tracking-wider text-[#6c829f]">
                  Feature Configuration
                </label>
                <select
                  id="feature-config-select"
                  value={featureConfig}
                  onChange={(e) => setFeatureConfig(e.target.value as FeatureConfigChoice)}
                  className="w-full rounded border border-[#1e314d] bg-[#091425] px-2.5 py-1.5 text-xs text-[#edf2f7]"
                >
                  {FEATURE_CONFIGS.map((cfg) => (
                    <option key={cfg.id} value={cfg.id}>
                      {cfg.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <span className="block text-[11px] uppercase tracking-wider text-[#6c829f]">
                  External Zero-Code Handling
                </span>
                <div className="flex gap-1.5 pt-0.5">
                  <button
                    type="button"
                    onClick={() => setExtMode("zero_corrected_external")}
                    className={`flex-1 px-2 py-1.5 rounded text-xs border cursor-pointer ${
                      extMode === "zero_corrected_external"
                        ? "border-[#14b8a6] text-[#2dd4bf] bg-[#122035]"
                        : "border-[#1e314d] text-[#9fb0c7] bg-[#091425]"
                    }`}
                  >
                    Zero-Corrected
                  </button>
                  <button
                    type="button"
                    onClick={() => setExtMode("raw_external")}
                    className={`flex-1 px-2 py-1.5 rounded text-xs border cursor-pointer ${
                      extMode === "raw_external"
                        ? "border-[#e06c64] text-[#e06c64] bg-[#122035]"
                        : "border-[#1e314d] text-[#9fb0c7] bg-[#091425]"
                    }`}
                  >
                    Raw Uncorrected
                  </button>
                </div>
              </div>
            </div>

            <div className="border-t border-[#1e314d] pt-3 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] uppercase tracking-wider text-[#6c829f]">
                  Model Selection Filter (applies to comparison charts &amp; sortable tables)
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectedModels(allModelNames)}
                    className="text-[11px] text-[#2dd4bf] hover:underline cursor-pointer"
                  >
                    Select All ({allModelNames.length})
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setSelectedModels(["Soft Voting (Calibrated)", "Logistic Regression", "Random Forest", "MLP Classifier"])
                    }
                    className="text-[11px] text-[#9fb0c7] hover:underline cursor-pointer"
                  >
                    Key Study Models (4)
                  </button>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                {allModelNames.map((m) => {
                  const checked = selectedModels.includes(m);
                  return (
                    <label
                      key={m}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs border cursor-pointer ${
                        checked
                          ? "bg-[#122035] border-[#14b8a6] text-[#edf2f7]"
                          : "bg-[#091425] border-[#1e314d] text-[#6c829f]"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleModel(m)}
                        className="accent-[#14b8a6]"
                      />
                      <span>{m}</span>
                    </label>
                  );
                })}
              </div>
            </div>

            <div className="text-xs text-[#9fb0c7] bg-[#091425] border border-[#1e314d] rounded px-3 py-2 flex flex-wrap items-center justify-between gap-2">
              <span>
                <strong className="text-[#edf2f7]">Metric Definition ({METRIC_LABELS[metricChoice].label}):</strong>{" "}
                {METRIC_LABELS[metricChoice].definition}
              </span>
              {featureConfig !== "F0_All13" ? (
                <span className="text-[#d99b43]">
                  Reduced feature preset {featureConfig} applies in Cross-Hospital / Feature Robustness explorer; Cleveland benchmark table reflects All-13 reference models.
                </span>
              ) : null}
            </div>
          </PanelBody>
        </Panel>
      ) : null}

      <div role="tablist" aria-label="Research dashboard sections" className="flex flex-wrap gap-2">
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`px-3.5 py-2 rounded text-xs font-medium border cursor-pointer transition-colors ${
              tab === t.id
                ? "bg-[#122035] text-[#2dd4bf] border-[#14b8a6]"
                : "bg-[#0c1626] text-[#9fb0c7] border-[#1e314d] hover:border-[#2d466b]"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {loading ? (
        <StateNotice title="Loading experimental datasets" message="Fetching live benchmark, external cohort, ablation, calibration, manifest, and manuscript data from FastAPI..." />
      ) : error ? (
        <StateNotice tone="error" title="Research API Unavailable" message={error} />
      ) : (
        <>
          {/* TAB 1: MODEL COMPARISON LAB */}
          {tab === "lab" ? (
            <div className="space-y-6">
              {benchExp ? (
                <div className="grid gap-3 md:grid-cols-5 text-xs bg-[#0c1626] border border-[#1e314d] rounded-lg p-3.5">
                  <div>
                    <div className="text-[#6c829f]">Experiment ID</div>
                    <div className="font-mono-num text-[#edf2f7]">{benchExp.experiment_id}</div>
                  </div>
                  <div>
                    <div className="text-[#6c829f]">Scope</div>
                    <div className="text-[#14b8a6] font-medium">Internal Nested 5x3 CV</div>
                  </div>
                  <div>
                    <div className="text-[#6c829f]">Cohort Sample Size</div>
                    <div className="font-mono-num text-[#edf2f7]">{benchExp.cohort} (n = {benchExp.sample_size})</div>
                  </div>
                  <div>
                    <div className="text-[#6c829f]">Feature Config / Version</div>
                    <div className="font-mono-num text-[#edf2f7]">{benchExp.feature_configuration} ({benchExp.model_version})</div>
                  </div>
                  <div>
                    <div className="text-[#6c829f]">Uncertainty Method</div>
                    <div className="text-[#9fb0c7]">{benchExp.uncertainty_method}</div>
                  </div>
                </div>
              ) : null}

              <div className="grid gap-6 lg:grid-cols-2">
                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      4-Cohort Side-by-Side ({METRIC_LABELS[fourCohortMetric].label})
                    </span>
                    <Badge tone="amber">Internal CV vs. Exploratory External</Badge>
                  </PanelHeader>
                  <PanelBody>
                    <FourCohortMetricChart
                      benchmarks={benchmarks}
                      externals={externals}
                      selectedModels={selectedModels}
                      metric={fourCohortMetric}
                      dataMode={extMode}
                    />
                    <p className="mt-2 text-xs text-[#9fb0c7]">
                      Cleveland bars represent internal 5-fold nested cross-validation mean estimates (n = 303); Hungary (n = 294), Switzerland (n = 123), and VA Long Beach (n = 200) show frozen external evaluation under {extMode === "zero_corrected_external" ? "zero-corrected" : "raw uncorrected"} schema.
                    </p>
                  </PanelBody>
                </Panel>

                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      Cleveland Internal Nested 5x3 CV Ranking
                    </span>
                    <Badge tone="teal">Primary Development Cohort</Badge>
                  </PanelHeader>
                  <PanelBody>
                    <BenchmarkBarChart data={sortedBenchmarks} />
                    <p className="mt-2 text-xs text-[#9fb0c7]">
                      Click any numeric column header in the performance table below to re-sort by ROC-AUC, PR-AUC, Sensitivity, Specificity, F1, MCC, or Brier score.
                    </p>
                  </PanelBody>
                </Panel>
              </div>

              <Panel>
                <PanelHeader>
                  <span className="text-sm font-semibold text-[#edf2f7]">
                    Sortable Internal CV Performance &amp; Nadeau–Bengio 95% CIs (Cleveland, n = 303)
                  </span>
                  <Badge tone="teal">Sorted by {sortCol} ({sortDir})</Badge>
                </PanelHeader>
                <PanelBody className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-[#1e314d] text-[#6c829f]">
                        {[
                          { key: "model", label: "Model", align: "text-left" },
                          { key: "roc_auc_mean", label: "ROC-AUC (SD)", align: "text-right" },
                          { key: "ci", label: "NB 95% CI", align: "text-right", nosort: true },
                          { key: "pr_auc_mean", label: "PR-AUC", align: "text-right" },
                          { key: "sensitivity_mean", label: "Sens", align: "text-right" },
                          { key: "specificity_mean", label: "Spec", align: "text-right" },
                          { key: "f1_mean", label: "F1", align: "text-right" },
                          { key: "mcc_mean", label: "MCC", align: "text-right" },
                          { key: "brier_mean", label: "Brier", align: "text-right" },
                        ].map((col) => (
                          <th key={col.key} className={`py-2 pr-3 ${col.align}`}>
                            {col.nosort ? (
                              <span>{col.label}</span>
                            ) : (
                              <button
                                type="button"
                                onClick={() => handleSort(col.key)}
                                className="inline-flex items-center gap-1 hover:text-[#edf2f7] cursor-pointer"
                              >
                                <span>{col.label}</span>
                                {sortCol === col.key ? (
                                  <span className="text-[#14b8a6]">{sortDir === "desc" ? "▼" : "▲"}</span>
                                ) : null}
                              </button>
                            )}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1e314d] font-mono-num">
                      {sortedBenchmarks.map((r) => (
                        <tr key={r.slug} className="text-[#edf2f7]">
                          <td className="py-2 pr-3 font-sans font-medium">{r.model}</td>
                          <td className="py-2 pr-3 text-right text-[#14b8a6]">
                            {formatMetric(r.roc_auc_mean, 4)} ({formatMetric(r.roc_auc_std, 3)})
                          </td>
                          <td className="py-2 pr-3 text-right text-[#9fb0c7]">
                            [{formatMetric(r.roc_auc_ci95_nb_lower, 3)}, {formatMetric(r.roc_auc_ci95_nb_upper, 3)}]
                          </td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.pr_auc_mean, 4)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.sensitivity_mean, 3)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.specificity_mean, 3)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.f1_mean, 3)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.mcc_mean, 3)}</td>
                          <td className="py-2 text-right">{formatMetric(r.brier_mean, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </PanelBody>
              </Panel>
            </div>
          ) : null}

          {/* TAB 2: CROSS-HOSPITAL EXPLORER */}
          {tab === "external" ? (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-3 bg-[#0c1626] border border-[#1e314d] rounded-lg px-4 py-3">
                <div className="space-y-0.5 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone="amber">Exploratory External Evaluation (Strict Evaluation-Only)</Badge>
                    {crossExp ? (
                      <span className="font-mono-num text-[#9fb0c7]">
                        {crossExp.experiment_id} | {crossExp.model_version} | n = {crossExp.sample_size} external records
                      </span>
                    ) : null}
                  </div>
                  <p className="text-[#9fb0c7]">
                    Frozen Cleveland pipelines evaluated once per site. Switzerland has only 8 disease-negative records out of 123 (prevalence 93.5%), inflating specificity uncertainty.
                  </p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {(["Hungary", "Switzerland", "VA Long Beach"] as const).map((h) => (
                    <button
                      key={h}
                      type="button"
                      onClick={() => setHospitalFilter(h)}
                      className={`px-2.5 py-1 rounded text-xs border cursor-pointer ${
                        hospitalFilter === h
                          ? "border-[#14b8a6] text-[#2dd4bf] bg-[#122035]"
                          : "border-[#1e314d] text-[#9fb0c7]"
                      }`}
                    >
                      {h}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      Cross-Hospital ROC-AUC Comparison (Zero-Corrected External)
                    </span>
                    <Badge tone="amber">Hungary / Switzerland / VA Long Beach</Badge>
                  </PanelHeader>
                  <PanelBody>
                    <ExternalCohortChart data={externals.filter((r) => selectedModels.includes(r.model))} />
                  </PanelBody>
                </Panel>

                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      False-Negative Comparison: Raw vs. Zero-Corrected vs. Shared-9 ({hospitalFilter})
                    </span>
                    <Badge tone="coral">Missed Cases (FN)</Badge>
                  </PanelHeader>
                  <PanelBody>
                    <FalseNegativeComparisonChart externals={externals} ablation={ablation} hospital={hospitalFilter} />
                    <p className="mt-2 text-xs text-[#9fb0c7]">
                      Compares false negatives at cutoff 0.50 across raw zero-coded All-13 inputs, physiological zero-corrected All-13 inputs, and Shared-9 reduced-feature pipelines.
                    </p>
                  </PanelBody>
                </Panel>
              </div>

              <Panel>
                <PanelHeader>
                  <span className="text-sm font-semibold text-[#edf2f7]">
                    External Metrics, Bootstrap 95% CIs &amp; Confusion Counts ({cohortFilter === "Hungary" || cohortFilter === "Switzerland" || cohortFilter === "VA Long Beach" ? cohortFilter : hospitalFilter} — {extMode})
                  </span>
                </PanelHeader>
                <PanelBody className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-[#1e314d] text-[#6c829f]">
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 pr-3 text-right">n (+ / -)</th>
                        <th className="py-2 pr-3 text-right">ROC-AUC</th>
                        <th className="py-2 pr-3 text-right">95% CI</th>
                        <th className="py-2 pr-3 text-right">PR-AUC</th>
                        <th className="py-2 pr-3 text-right">Sens</th>
                        <th className="py-2 pr-3 text-right">Spec</th>
                        <th className="py-2 pr-3 text-right">Brier</th>
                        <th className="py-2 pr-3 text-right">ECE</th>
                        <th className="py-2 text-right">Confusion (TN / FP / FN / TP)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1e314d] font-mono-num">
                      {filteredExternals.map((r) => (
                        <tr key={`${r.hospital}-${r.slug}-${r.data_mode}`} className="text-[#edf2f7]">
                          <td className="py-2 pr-3 font-sans font-medium">{r.model}</td>
                          <td className="py-2 pr-3 text-right text-[#9fb0c7]">
                            {r.n} ({r.positive_n}/{r.negative_n})
                          </td>
                          <td className="py-2 pr-3 text-right text-[#14b8a6]">{formatMetric(r.roc_auc, 4)}</td>
                          <td className="py-2 pr-3 text-right text-[#9fb0c7]">
                            {r.roc_auc_ci95_lower != null && r.roc_auc_ci95_upper != null
                              ? `[${formatMetric(r.roc_auc_ci95_lower, 3)}, ${formatMetric(r.roc_auc_ci95_upper, 3)}]`
                              : "NA"}
                          </td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.pr_auc, 4)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.sensitivity, 3)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.specificity, 3)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.brier, 4)}</td>
                          <td className="py-2 pr-3 text-right">{formatMetric(r.ece, 3)}</td>
                          <td className="py-2 text-right">
                            {r.tn} / {r.fp} / <span className="text-[#e06c64]">{r.fn}</span> / {r.tp}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </PanelBody>
              </Panel>
            </div>
          ) : null}

          {/* TAB 3: FEATURE ROBUSTNESS */}
          {tab === "robustness" ? (
            <div className="space-y-6">
              <div className="grid gap-6 lg:grid-cols-2">
                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      Natural Hospital Missingness: Feature Ablation Curve ({hospitalFilter})
                    </span>
                    <div className="flex gap-1.5">
                      {(["Hungary", "Switzerland", "VA Long Beach"] as const).map((h) => (
                        <button
                          key={h}
                          type="button"
                          onClick={() => setHospitalFilter(h)}
                          className={`px-2 py-0.5 rounded text-xs border cursor-pointer ${
                            hospitalFilter === h ? "border-[#14b8a6] text-[#2dd4bf]" : "border-[#1e314d] text-[#9fb0c7]"
                          }`}
                        >
                          {h}
                        </button>
                      ))}
                    </div>
                  </PanelHeader>
                  <PanelBody>
                    <FeatureAblationChart data={ablation} hospital={hospitalFilter} />
                    <p className="mt-2 text-xs text-[#9fb0c7]">
                      Exploratory sensitivity trajectory across All-13 down to Shared-9 features on zero-corrected external data for {hospitalFilter}.
                    </p>
                  </PanelBody>
                </Panel>

                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      Selected Config Snapshot ({featureConfig} on {hospitalFilter})
                    </span>
                    <Badge tone="teal">Shared-Feature vs All-13</Badge>
                  </PanelHeader>
                  <PanelBody className="overflow-x-auto">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead>
                        <tr className="border-b border-[#1e314d] text-[#6c829f]">
                          <th className="py-2 pr-3">Model</th>
                          <th className="py-2 pr-3 text-right">Features</th>
                          <th className="py-2 pr-3 text-right">ROC-AUC</th>
                          <th className="py-2 pr-3 text-right">Sens</th>
                          <th className="py-2 pr-3 text-right">Spec</th>
                          <th className="py-2 pr-3 text-right">Brier</th>
                          <th className="py-2 text-right">FN / FP</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1e314d] font-mono-num">
                        {filteredAblation.map((r) => (
                          <tr key={`${r.feature_set}-${r.hospital}-${r.model}`} className="text-[#edf2f7]">
                            <td className="py-2 pr-3 font-sans font-medium">{r.model}</td>
                            <td className="py-2 pr-3 text-right text-[#9fb0c7]">{r.n_features}</td>
                            <td className="py-2 pr-3 text-right text-[#14b8a6]">{formatMetric(r.roc_auc, 4)}</td>
                            <td className="py-2 pr-3 text-right">{formatMetric(r.sensitivity, 3)}</td>
                            <td className="py-2 pr-3 text-right">{formatMetric(r.specificity, 3)}</td>
                            <td className="py-2 pr-3 text-right">{formatMetric(r.brier, 4)}</td>
                            <td className="py-2 text-right">
                              <span className="text-[#e06c64]">{r.fn}</span> / {r.fp}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </PanelBody>
                </Panel>
              </div>

              <Panel>
                <PanelHeader>
                  <span className="text-sm font-semibold text-[#edf2f7]">
                    Simulated Missingness Stress Test (Cleveland 5-Fold MCAR, Separated from Real Hospital Missingness)
                  </span>
                  <Badge tone="neutral">cross_cohort_v2</Badge>
                </PanelHeader>
                <PanelBody className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-[#1e314d] text-[#6c829f]">
                        <th className="py-2 pr-3">Scenario</th>
                        <th className="py-2 pr-3 text-right">Masked Rate</th>
                        <th className="py-2 pr-3">Model</th>
                        <th className="py-2 pr-3">Strategy</th>
                        <th className="py-2 pr-3 text-right">ROC-AUC Mean</th>
                        <th className="py-2 text-right">Brier Mean</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1e314d] font-mono-num">
                      {simulatedMcar
                        .filter((r) => selectedModels.includes(r.model) || r.model.includes("All13"))
                        .slice(0, 24)
                        .map((r, i) => (
                          <tr key={`${r.scenario}-${r.missing_rate}-${r.model}-${i}`} className="text-[#edf2f7]">
                            <td className="py-2 pr-3 font-sans">{r.scenario}</td>
                            <td className="py-2 pr-3 text-right">{Math.round(r.missing_rate * 100)}%</td>
                            <td className="py-2 pr-3 font-sans font-medium">{r.model}</td>
                            <td className="py-2 pr-3 font-sans text-[#9fb0c7]">{r.strategy}</td>
                            <td className="py-2 pr-3 text-right text-[#14b8a6]">{formatMetric(r.roc_auc_mean, 4)}</td>
                            <td className="py-2 text-right">{formatMetric(r.brier_mean, 4)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </PanelBody>
              </Panel>
            </div>
          ) : null}

          {/* TAB 4: ROC, PR, CALIBRATION & CURATED FIGURES */}
          {tab === "figures" ? (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap gap-2">
                  {Array.from(new Set(calBins.map((b) => b.cohort))).map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => setCalCohort(c)}
                      className={`px-2.5 py-1 rounded text-xs border cursor-pointer ${
                        calCohort === c ? "border-[#14b8a6] text-[#2dd4bf] bg-[#122035]" : "border-[#1e314d] text-[#9fb0c7]"
                      }`}
                    >
                      {c}
                    </button>
                  ))}
                </div>
                <select
                  aria-label="Calibration model selector"
                  value={calModel}
                  onChange={(e) => setCalModel(e.target.value)}
                  className="rounded border border-[#1e314d] bg-[#091425] px-2.5 py-1 text-xs text-[#edf2f7]"
                >
                  {Array.from(new Set(calMetrics.map((m) => m.model))).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      Interactive Reliability Diagram ({calCohort} — {calModel})
                    </span>
                    <Badge tone="teal">8-Bin Quantile Curve</Badge>
                  </PanelHeader>
                  <PanelBody>
                    <ReliabilityCurveChart bins={calBins} cohort={calCohort} model={calModel} />
                  </PanelBody>
                </Panel>

                <Panel>
                  <PanelHeader>
                    <span className="text-sm font-semibold text-[#edf2f7]">
                      Calibration Slope, Intercept &amp; Brier ({calCohort})
                    </span>
                  </PanelHeader>
                  <PanelBody className="overflow-x-auto">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead>
                        <tr className="border-b border-[#1e314d] text-[#6c829f]">
                          <th className="py-2 pr-2">Model</th>
                          <th className="py-2 pr-2">Method</th>
                          <th className="py-2 pr-2 text-right">Brier</th>
                          <th className="py-2 pr-2 text-right">ECE</th>
                          <th className="py-2 pr-2 text-right">Intercept</th>
                          <th className="py-2 text-right">Slope</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1e314d] font-mono-num">
                        {calMetrics
                          .filter((r) => r.cohort === calCohort)
                          .slice(0, 12)
                          .map((r, i) => (
                            <tr key={`${r.model}-${r.calibration}-${i}`} className="text-[#edf2f7]">
                              <td className="py-1.5 pr-2 font-sans">{r.model}</td>
                              <td className="py-1.5 pr-2 font-sans text-[#9fb0c7]">{r.calibration}</td>
                              <td className="py-1.5 pr-2 text-right text-[#14b8a6]">{formatMetric(r.brier, 4)}</td>
                              <td className="py-1.5 pr-2 text-right">{formatMetric(r.ece, 3)}</td>
                              <td className="py-1.5 pr-2 text-right">{formatMetric(r.cal_intercept, 3)}</td>
                              <td className="py-1.5 text-right">{formatMetric(r.cal_slope, 3)}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </PanelBody>
                </Panel>
              </div>

              <div className="space-y-3">
                <h2 className="text-lg font-semibold text-[#edf2f7]">
                  Publication Figures with Captions &amp; Plain-Language Interpretations
                </h2>
                <div className="grid gap-6 md:grid-cols-2">
                  {figurePairs.map((pair) => {
                    const exp = experimentsMap[pair.experiment_id];
                    const imgFile = pair.svg?.filename || pair.png?.filename || "";
                    return (
                      <Panel key={`${pair.experiment_id}-${pair.stem}`}>
                        <PanelHeader>
                          <div className="space-y-0.5">
                            <span className="text-sm font-semibold text-[#edf2f7] capitalize">
                              {pair.stem.replace(/_/g, " ")}
                            </span>
                            {exp ? (
                              <div className="text-[11px] font-mono-num text-[#6c829f]">
                                {exp.experiment_id} | {exp.cohort} (n={exp.sample_size}) | {exp.model_version}
                              </div>
                            ) : null}
                          </div>
                          <div className="flex gap-1.5">
                            {pair.svg ? (
                              <a
                                href={apiClient.downloadUrl(pair.svg.artifact_id)}
                                download={pair.svg.filename}
                                className="px-2 py-1 rounded border border-[#1e314d] text-[11px] text-[#2dd4bf] hover:border-[#14b8a6]"
                              >
                                SVG
                              </a>
                            ) : null}
                            {pair.png ? (
                              <a
                                href={apiClient.downloadUrl(pair.png.artifact_id)}
                                download={pair.png.filename}
                                className="px-2 py-1 rounded border border-[#1e314d] text-[11px] text-[#9fb0c7] hover:border-[#2d466b]"
                              >
                                PNG
                              </a>
                            ) : null}
                          </div>
                        </PanelHeader>
                        <PanelBody className="space-y-3">
                          {imgFile ? (
                            <img
                              src={apiClient.figureUrl(pair.experiment_id, imgFile)}
                              alt={pair.caption}
                              className="w-full h-auto rounded bg-white p-2"
                            />
                          ) : null}
                          <div className="space-y-1.5 text-xs">
                            <p className="text-[#edf2f7]">
                              <strong className="text-[#2dd4bf]">Caption:</strong> {pair.caption}
                            </p>
                            {pair.interpretation ? (
                              <p className="text-[#9fb0c7]">
                                <strong className="text-[#d99b43]">Plain-Language Interpretation:</strong> {pair.interpretation}
                              </p>
                            ) : null}
                          </div>
                        </PanelBody>
                      </Panel>
                    );
                  })}
                </div>
              </div>
            </div>
          ) : null}

          {/* TAB 5: MANUSCRIPT & PUBLIC AGGREGATE DOWNLOADS */}
          {tab === "manuscript" ? (
            <div className="space-y-6">
              {manuscript ? (
                <Panel>
                  <PanelHeader>
                    <div className="space-y-1">
                      <span className="text-base font-semibold text-[#edf2f7]">{manuscript.title}</span>
                      <div className="flex flex-wrap gap-2 text-[11px] font-mono-num text-[#9fb0c7]">
                        <span>Words: {manuscript.word_count}</span>
                        <span>Markdown: {manuscript.markdown_available ? "Available" : "Missing"}</span>
                        <span>LaTeX: {manuscript.latex_available ? "Available" : "Pending"}</span>
                        <span>PDF: {manuscript.pdf_available ? "Available" : "Not compiled"}</span>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {manuscript.manuscript_assets.map((asset) => (
                        <a
                          key={asset.artifact_id}
                          href={apiClient.downloadUrl(asset.artifact_id)}
                          download={asset.filename}
                          className="px-3 py-1.5 rounded bg-[#14b8a6] text-[#091425] text-xs font-semibold hover:bg-[#2dd4bf]"
                        >
                          Download {asset.filename} ({asset.format.toUpperCase()})
                        </a>
                      ))}
                    </div>
                  </PanelHeader>
                  <PanelBody className="grid gap-4 md:grid-cols-2">
                    {[
                      { title: "Research Objectives", body: manuscript.sections.objectives },
                      { title: "Abstract", body: manuscript.sections.abstract },
                      { title: "Methods Summary", body: manuscript.sections.methods },
                      { title: "Key Empirical Results", body: manuscript.sections.results },
                      { title: "Study Limitations & TRIPOD+AI Caveats", body: manuscript.sections.limitations },
                      { title: "Conclusion", body: manuscript.sections.conclusion },
                    ].map((sec) => (
                      <div key={sec.title} className="rounded border border-[#1e314d] bg-[#091425] p-4 space-y-2">
                        <h3 className="text-sm font-semibold text-[#2dd4bf]">{sec.title}</h3>
                        <div className="text-xs text-[#9fb0c7] whitespace-pre-line leading-relaxed max-h-64 overflow-y-auto pr-1">
                          {sec.body}
                        </div>
                      </div>
                    ))}
                  </PanelBody>
                </Panel>
              ) : null}

              {manifest ? (
                <Panel>
                  <PanelHeader>
                    <div className="space-y-0.5">
                      <span className="text-sm font-semibold text-[#edf2f7]">
                        Public Aggregate Research Downloads ({manifest.manifest_version})
                      </span>
                      <p className="text-xs text-[#9fb0c7]">{manifest.privacy_guarantee}</p>
                    </div>
                    <Badge tone="teal">Zero Row-Level Patient Data</Badge>
                  </PanelHeader>
                  <PanelBody className="space-y-4">
                    <div className="rounded border border-[#d99b43]/40 bg-[#d99b43]/10 p-3 text-xs text-[#edf2f7]">
                      <strong>Privacy Exclusion Policy:</strong> Row-level prediction and raw record CSVs are blocked from public download (HTTP 403):{" "}
                      <span className="font-mono-num text-[#d99b43]">
                        {manifest.excluded_row_level_files.join(", ")}
                      </span>
                    </div>

                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-[#1e314d] text-[#6c829f]">
                            <th className="py-2 pr-3">Experiment</th>
                            <th className="py-2 pr-3">Artifact</th>
                            <th className="py-2 pr-3">Type</th>
                            <th className="py-2 pr-3 text-right">Rows</th>
                            <th className="py-2 pr-3 text-right">Size (KB)</th>
                            <th className="py-2 pr-3">SHA-256</th>
                            <th className="py-2 text-right">Download</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#1e314d]">
                          {manifest.aggregate_downloads
                            .filter((d) => d.kind !== "figure")
                            .map((item) => (
                              <tr key={item.artifact_id} className="text-[#edf2f7]">
                                <td className="py-2 pr-3 font-mono-num text-[#9fb0c7]">{item.experiment_id}</td>
                                <td className="py-2 pr-3 font-medium">{item.filename}</td>
                                <td className="py-2 pr-3 text-[#9fb0c7]">{item.format.toUpperCase()}</td>
                                <td className="py-2 pr-3 text-right font-mono-num">{item.row_count ?? "—"}</td>
                                <td className="py-2 pr-3 text-right font-mono-num">{(item.size_bytes / 1024).toFixed(1)}</td>
                                <td className="py-2 pr-3 font-mono-num text-[#6c829f]">{item.sha256.slice(0, 12)}…</td>
                                <td className="py-2 text-right">
                                  <a
                                    href={apiClient.downloadUrl(item.artifact_id)}
                                    download={item.filename}
                                    className="text-[#2dd4bf] hover:underline font-medium"
                                  >
                                    Download
                                  </a>
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  </PanelBody>
                </Panel>
              ) : null}
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}
