"use client";

import { useEffect, useState } from "react";
import { HelpCircle, Sparkles, AlertTriangle } from "lucide-react";
import { apiClient, ApiClientError } from "@/lib/api-client";
import {
  CLINICAL_FIELDS,
  CLINICAL_STEPS,
  DEFAULT_CLINICAL_INPUT,
} from "@/lib/clinical-fields";
import { formatMetric, formatPct } from "@/lib/utils";
import type {
  ClinicalFeatureKey,
  ClinicalFeaturesPayload,
  DemoCaseItem,
  ExplainResponse,
  ModelArtifactMeta,
} from "@/types/api";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Panel, PanelBody, PanelHeader } from "@/components/ui/panel";
import { StateNotice } from "@/components/ui/state-notice";
import { LocalShapChart } from "@/components/charts/ScientificCharts";

export default function PredictPage() {
  const [stepIdx, setStepIdx] = useState(0);
  const [features, setFeatures] = useState<ClinicalFeaturesPayload>(DEFAULT_CLINICAL_INPUT);
  const [models, setModels] = useState<ModelArtifactMeta[]>([]);
  const [demoCases, setDemoCases] = useState<DemoCaseItem[]>([]);
  const [selectedModel, setSelectedModel] = useState("logistic_regression");
  const [threshold, setThreshold] = useState(0.5);
  const [zeroAsMissing, setZeroAsMissing] = useState(true);
  const [selectedDemoLabel, setSelectedDemoLabel] = useState<string | null>(null);

  const [metaLoading, setMetaLoading] = useState(true);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [result, setResult] = useState<ExplainResponse | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setMetaLoading(true);
      setMetaError(null);
      try {
        const [mRes, dRes] = await Promise.all([apiClient.getModels(), apiClient.getDemoCases()]);
        if (!active) return;
        setModels(mRes.models);
        setDemoCases(dRes.cases);
      } catch (err) {
        if (!active) return;
        setMetaError(err instanceof ApiClientError ? err.message : "Failed to load backend metadata.");
      } finally {
        if (active) setMetaLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const currentStep = CLINICAL_STEPS[stepIdx];
  const stepFields = CLINICAL_FIELDS.filter((f) => f.step === currentStep.id);

  const missingCount = Object.values(features).filter((v) => v === null).length;

  function updateFeature(key: ClinicalFeatureKey, val: number | null) {
    setSelectedDemoLabel(null);
    setFeatures((prev) => ({ ...prev, [key]: val }));
  }

  function applyDemoCase(demo: DemoCaseItem) {
    setFeatures({ ...demo.clinical_inputs });
    setSelectedDemoLabel(demo.title);
    setSubmitError(null);
  }

  async function handleSubmit() {
    setSubmitting(true);
    setSubmitError(null);
    try {
      const res = await apiClient.explain({
        features,
        model_id: selectedModel,
        classification_threshold: threshold,
        treat_implausible_zeros_as_missing: zeroAsMissing,
      });
      setResult(res);
    } catch (err) {
      setSubmitError(err instanceof ApiClientError ? err.message : "Prediction request failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="space-y-2 border-b border-[#1e314d] pb-6">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="teal">Inference &amp; Local SHAP Workbench</Badge>
          <Badge tone="amber">Educational Prototype Only</Badge>
        </div>
        <h1 className="text-3xl font-semibold tracking-tight text-[#edf2f7]">
          Clinical Risk &amp; Feature Attribution Explorer
        </h1>
        <p className="text-sm text-[#9fb0c7] max-w-3xl">
          Enter clinical parameters across four structured sections. Unavailable measurements remain explicitly missing (<code className="text-[#edf2f7]">null</code>) and are never silently replaced with zero.
        </p>
      </div>

      {metaError ? (
        <StateNotice tone="error" title="Backend API Unreachable" message={metaError} />
      ) : null}

      {/* Synthetic Demo Presets */}
      {!metaLoading && demoCases.length > 0 ? (
        <Panel>
          <PanelHeader>
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#14b8a6]" aria-hidden="true" />
              <span className="text-sm font-semibold text-[#edf2f7]">
                Synthetic Educational Demo Presets (Not Real Patients)
              </span>
            </div>
            {selectedDemoLabel ? <Badge tone="amber">Loaded: {selectedDemoLabel}</Badge> : null}
          </PanelHeader>
          <PanelBody className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {demoCases.map((dc) => (
              <button
                key={dc.case_id}
                type="button"
                onClick={() => applyDemoCase(dc)}
                className="text-left border border-[#1e314d] bg-[#081221] hover:border-[#14b8a6] rounded p-3 transition-colors cursor-pointer space-y-1"
              >
                <p className="text-xs font-semibold text-[#edf2f7]">{dc.title}</p>
                <p className="text-[11px] text-[#9fb0c7] leading-snug">{dc.expected_behavior}</p>
                <span className="inline-block font-mono-num text-[10px] text-[#d99b43] pt-1">
                  SYNTHETIC DEMO · NON-CLINICAL
                </span>
              </button>
            ))}
          </PanelBody>
        </Panel>
      ) : null}

      <div className="grid gap-8 lg:grid-cols-12 items-start">
        {/* Left: Multi-step clinical input form */}
        <div className="lg:col-span-7 space-y-6">
          {/* Stepper navigation */}
          <nav aria-label="Form steps" className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {CLINICAL_STEPS.map((st, idx) => (
              <button
                key={st.id}
                type="button"
                onClick={() => setStepIdx(idx)}
                className={`text-left px-3 py-2.5 rounded border text-xs transition-colors cursor-pointer ${
                  idx === stepIdx
                    ? "border-[#14b8a6] bg-[#122035] text-[#edf2f7] font-semibold"
                    : "border-[#1e314d] bg-[#0c1626] text-[#9fb0c7] hover:border-[#2d466b]"
                }`}
              >
                {st.title}
              </button>
            ))}
          </nav>

          <Panel>
            <PanelHeader>
              <div>
                <h2 className="text-base font-semibold text-[#edf2f7]">{currentStep.title}</h2>
                <p className="text-xs text-[#9fb0c7] mt-0.5">{currentStep.subtitle}</p>
              </div>
              <span className="font-mono-num text-xs text-[#6c829f]">
                Missing: {missingCount}/13
              </span>
            </PanelHeader>
            <PanelBody className="space-y-5">
              {stepFields.map((field) => {
                const val = features[field.key];
                const isMissing = val === null;
                const isZeroAnomaly =
                  (field.key === "chol" || field.key === "trestbps") && val === 0;

                return (
                  <div key={field.key} className="border border-[#1e314d] bg-[#081221] rounded p-4 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <label htmlFor={`field-${field.key}`} className="text-sm font-medium text-[#edf2f7] flex items-center gap-2">
                        <span>{field.label}</span>
                        {field.unit ? (
                          <span className="font-mono-num text-xs text-[#6c829f]">({field.unit})</span>
                        ) : null}
                        {!field.inShared9 ? (
                          <Badge tone="neutral">Excluded in Shared9</Badge>
                        ) : null}
                      </label>

                      <label className="inline-flex items-center gap-2 text-xs text-[#9fb0c7] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={isMissing}
                          onChange={(e) => {
                            if (e.target.checked) {
                              updateFeature(field.key, null);
                            } else {
                              updateFeature(field.key, DEFAULT_CLINICAL_INPUT[field.key]);
                            }
                          }}
                          className="accent-[#14b8a6]"
                        />
                        Mark unmeasured (missing)
                      </label>
                    </div>

                    {isMissing ? (
                      <div className="rounded border border-dashed border-[#2d466b] px-3 py-2 text-xs font-mono-num text-[#9fb0c7]">
                        NULL (Unmeasured) — will be imputed by All13 pipeline or ignored by Shared9
                      </div>
                    ) : field.kind === "number" ? (
                      <input
                        id={`field-${field.key}`}
                        type="number"
                        min={field.min}
                        max={field.max}
                        step={field.numericStep ?? 1}
                        value={val ?? ""}
                        onChange={(e) => {
                          const raw = e.target.value;
                          if (raw === "") {
                            updateFeature(field.key, null);
                          } else {
                            const num = Number(raw);
                            if (!Number.isNaN(num)) updateFeature(field.key, num);
                          }
                        }}
                        className="w-full rounded border border-[#2d466b] bg-[#060d18] px-3 py-2 text-sm font-mono-num text-[#edf2f7] focus:border-[#14b8a6] focus:outline-none"
                      />
                    ) : (
                      <select
                        id={`field-${field.key}`}
                        value={val ?? ""}
                        onChange={(e) => updateFeature(field.key, Number(e.target.value))}
                        className="w-full rounded border border-[#2d466b] bg-[#060d18] px-3 py-2 text-sm text-[#edf2f7] focus:border-[#14b8a6] focus:outline-none"
                      >
                        {field.options?.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    )}

                    <p className="text-xs text-[#6c829f] flex items-start gap-1.5">
                      <HelpCircle className="h-3.5 w-3.5 shrink-0 mt-0.5 text-[#6c829f]" aria-hidden="true" />
                      <span>{field.tooltip}</span>
                    </p>

                    {isZeroAnomaly && field.zeroWarningHint ? (
                      <p className="text-xs text-[#eab366] flex items-center gap-1.5">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        {field.zeroWarningHint}
                      </p>
                    ) : null}
                  </div>
                );
              })}

              <div className="flex items-center justify-between pt-2">
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={stepIdx === 0}
                  onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
                >
                  Previous Step
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={stepIdx === CLINICAL_STEPS.length - 1}
                  onClick={() => setStepIdx((i) => Math.min(CLINICAL_STEPS.length - 1, i + 1))}
                >
                  Next Step
                </Button>
              </div>
            </PanelBody>
          </Panel>

          {/* Model & Pipeline Controls */}
          <Panel>
            <PanelHeader>
              <span className="text-sm font-semibold text-[#edf2f7]">Model &amp; Preprocessing Configuration</span>
            </PanelHeader>
            <PanelBody className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <label htmlFor="model-select" className="block text-xs font-medium text-[#9fb0c7]">
                    Serving Pipeline Artifact
                  </label>
                  <select
                    id="model-select"
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                    className="w-full rounded border border-[#2d466b] bg-[#060d18] px-3 py-2 text-sm text-[#edf2f7] focus:border-[#14b8a6] focus:outline-none"
                  >
                    {models.length > 0 ? (
                      models.map((m) => (
                        <option key={m.model_id} value={m.model_id}>
                          {m.name} [{m.feature_set}] {m.explainer_supported ? "· SHAP" : ""}
                        </option>
                      ))
                    ) : (
                      <option value="logistic_regression">Logistic Regression [All13]</option>
                    )}
                  </select>
                </div>

                <div className="space-y-1.5">
                  <label htmlFor="threshold-input" className="block text-xs font-medium text-[#9fb0c7]">
                    Decision Cutoff (Prespecified Reference = 0.50)
                  </label>
                  <input
                    id="threshold-input"
                    type="number"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full rounded border border-[#2d466b] bg-[#060d18] px-3 py-2 text-sm font-mono-num text-[#edf2f7]"
                  />
                </div>
              </div>

              <label className="flex items-center gap-2 text-xs text-[#9fb0c7] cursor-pointer">
                <input
                  type="checkbox"
                  checked={zeroAsMissing}
                  onChange={(e) => setZeroAsMissing(e.target.checked)}
                  className="accent-[#14b8a6]"
                />
                Treat physiologically implausible chol=0 / trestbps=0 values as missing (NaN) prior to imputation
              </label>

              <Button
                size="lg"
                onClick={handleSubmit}
                disabled={submitting || Boolean(metaError)}
                className="w-full"
              >
                {submitting ? "Computing Frozen Pipeline Prediction..." : "Run Prediction & Attribution"}
              </Button>
            </PanelBody>
          </Panel>
        </div>

        {/* Right: Prediction & SHAP Results */}
        <div className="lg:col-span-5 space-y-6">
          {submitError ? (
            <StateNotice tone="error" title="Validation or Inference Error" message={submitError} />
          ) : null}

          {!result ? (
            <Panel>
              <PanelBody className="py-12 text-center space-y-3">
                <p className="text-sm font-medium text-[#edf2f7]">Awaiting Clinical Inputs</p>
                <p className="text-xs text-[#9fb0c7] max-w-sm mx-auto leading-relaxed">
                  Select a synthetic educational vignette or adjust parameters across the four steps, then submit to inspect model probability, calibration metadata, and local feature attribution.
                </p>
              </PanelBody>
            </Panel>
          ) : (
            <div className="space-y-5">
              <Panel>
                <PanelHeader>
                  <div>
                    <p className="text-xs font-mono-num text-[#14b8a6]">
                      {result.model_name} · {result.model_version}
                    </p>
                    <h2 className="text-base font-semibold text-[#edf2f7]">Model Output Summary</h2>
                  </div>
                  <Badge tone={result.predicted_class === 1 ? "coral" : "teal"}>
                    Class {result.predicted_class}
                  </Badge>
                </PanelHeader>
                <PanelBody className="space-y-4">
                  <div className="grid grid-cols-2 gap-4">
                    <div className="border border-[#1e314d] bg-[#081221] rounded p-3">
                      <p className="text-[11px] uppercase tracking-wider text-[#6c829f]">Estimated Probability</p>
                      <p className="font-mono-num text-3xl font-semibold text-[#edf2f7] mt-1">
                        {formatPct(result.estimated_probability, 1)}
                      </p>
                    </div>
                    <div className="border border-[#1e314d] bg-[#081221] rounded p-3">
                      <p className="text-[11px] uppercase tracking-wider text-[#6c829f]">Classification Output</p>
                      <p className="text-sm font-medium text-[#edf2f7] mt-1">{result.predicted_label}</p>
                      <p className="font-mono-num text-[11px] text-[#6c829f]">Cutoff {formatMetric(result.classification_threshold, 2)}</p>
                    </div>
                  </div>

                  <div className="space-y-2 text-xs text-[#9fb0c7] border-t border-[#1e314d] pt-3">
                    <div className="flex justify-between">
                      <span>Feature Configuration</span>
                      <span className="font-mono-num text-[#edf2f7]">{result.feature_configuration} ({result.features_used.length} features)</span>
                    </div>
                    <div className="flex justify-between">
                      <span>Calibration Status</span>
                      <span className="font-mono-num text-[#edf2f7]">{result.calibration_status}</span>
                    </div>
                    <div className="flex justify-between">
                      <span>Missing Inputs Imputed</span>
                      <span className="font-mono-num text-[#edf2f7]">
                        {result.missing_features_info.imputed_by_pipeline.length > 0
                          ? result.missing_features_info.imputed_by_pipeline.join(", ")
                          : "None"}
                      </span>
                    </div>
                    {result.missing_features_info.ignored_by_reduced_feature_model.length > 0 ? (
                      <div className="flex justify-between">
                        <span>Ignored by Shared9</span>
                        <span className="font-mono-num text-[#9fb0c7]">
                          {result.missing_features_info.ignored_by_reduced_feature_model.join(", ")}
                        </span>
                      </div>
                    ) : null}
                  </div>

                  {result.input_validation_warnings.length > 0 ? (
                    <StateNotice
                      tone="warning"
                      title="Input & Data Completeness Notices"
                      message={result.input_validation_warnings.join(" ")}
                    />
                  ) : null}
                </PanelBody>
              </Panel>

              <Panel>
                <PanelHeader>
                  <div>
                    <h3 className="text-sm font-semibold text-[#edf2f7]">Local Feature Attribution</h3>
                    {result.explanation.available ? (
                      <p className="font-mono-num text-[11px] text-[#6c829f]">
                        {result.explanation.method} · scale: {result.explanation.scale}
                      </p>
                    ) : null}
                  </div>
                  <Badge tone={result.explanation.available ? "teal" : "amber"}>
                    {result.explanation.status}
                  </Badge>
                </PanelHeader>
                <PanelBody className="space-y-3">
                  {result.explanation.available ? (
                    <>
                      <LocalShapChart
                        contributions={result.explanation.contributions}
                        scale={result.explanation.scale}
                      />
                      <div className="flex justify-between text-[11px] font-mono-num text-[#6c829f] border-t border-[#1e314d] pt-2">
                        <span>Base: {formatMetric(result.explanation.base_value, 4)}</span>
                        <span>Output: {formatMetric(result.explanation.raw_model_output, 4)}</span>
                        <span>|Δ|: {result.explanation.additivity_check_abs_diff?.toExponential(1)}</span>
                      </div>
                    </>
                  ) : (
                    <StateNotice
                      tone="info"
                      title="Analytical SHAP Unavailable for This Architecture"
                      message={
                        result.explanation.reason ||
                        "No exact analytical SHAP explainer is available for this model."
                      }
                    />
                  )}
                  <p className="text-[11px] text-[#6c829f] leading-relaxed">
                    {result.explanation.caveat}
                  </p>
                </PanelBody>
              </Panel>

              <StateNotice tone="info" title="Research Prototype Notice" message={result.disclaimer} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
