"use client";

import { useEffect, useState } from "react";
import { apiClient, ApiClientError } from "@/lib/api-client";
import { CLINICAL_FIELDS, DEFAULT_CLINICAL_INPUT } from "@/lib/clinical-fields";
import { formatMetric, formatPct } from "@/lib/utils";
import type {
  BenchmarkMetricRow,
  ClinicalFeaturesPayload,
  CompareResponse,
  DemoCaseItem,
} from "@/types/api";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Panel, PanelBody, PanelHeader } from "@/components/ui/panel";
import { StateNotice } from "@/components/ui/state-notice";
import { CompareProbabilityChart } from "@/components/charts/ScientificCharts";

export default function ComparePage() {
  const [features, setFeatures] = useState<ClinicalFeaturesPayload>(DEFAULT_CLINICAL_INPUT);
  const [demos, setDemos] = useState<DemoCaseItem[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkMetricRow[]>([]);
  const [compareRes, setCompareRes] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function init() {
      try {
        const [dRes, mRes] = await Promise.all([
          apiClient.getDemoCases(),
          apiClient.getResearchMetrics(),
        ]);
        if (!active) return;
        setDemos(dRes.cases);
        setBenchmarks(mRes.benchmark_v2_summary);
      } catch (err) {
        if (!active) return;
        setError(err instanceof ApiClientError ? err.message : "Unable to load comparison metadata.");
      }
    }
    init();
    return () => {
      active = false;
    };
  }, []);

  async function runCompare(inputPayload: ClinicalFeaturesPayload = features) {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.compare({
        features: inputPayload,
        model_ids: [
          "soft_voting_calibrated",
          "logistic_regression",
          "random_forest",
          "mlp_classifier",
          "logistic_regression_shared9",
          "random_forest_shared9",
          "soft_voting_calibrated_shared9",
        ],
      });
      setCompareRes(res);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Comparison call failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="space-y-2 border-b border-[#1e314d] pb-6">
        <Badge tone="teal">Cross-Model Prediction Comparison</Badge>
        <h1 className="text-3xl font-semibold tracking-tight text-[#edf2f7]">
          Compare Full-Feature &amp; Reduced-Feature Predictions
        </h1>
        <p className="text-sm text-[#9fb0c7] max-w-3xl">
          Inspect how <code className="text-[#edf2f7]">All13</code> and <code className="text-[#edf2f7]">Shared9</code> models respond to identical clinical inputs—especially when auxiliary diagnostic tests are missing.
        </p>
      </div>

      {error ? <StateNotice tone="error" title="Comparison Error" message={error} /> : null}

      {demos.length > 0 ? (
        <div className="flex flex-wrap gap-2 items-center">
          <span className="text-xs text-[#9fb0c7]">Load synthetic vignette:</span>
          {demos.map((d) => (
            <Button
              key={d.case_id}
              variant="secondary"
              size="sm"
              onClick={() => {
                setFeatures(d.clinical_inputs);
                runCompare(d.clinical_inputs);
              }}
            >
              {d.title}
            </Button>
          ))}
        </div>
      ) : null}

      <Panel>
        <PanelHeader>
          <span className="text-sm font-semibold text-[#edf2f7]">Quick Input Editor (Key Predictors)</span>
          <Button size="sm" onClick={() => runCompare()} disabled={loading}>
            {loading ? "Comparing..." : "Run Multi-Model Comparison"}
          </Button>
        </PanelHeader>
        <PanelBody className="grid gap-4 sm:grid-cols-3 lg:grid-cols-5">
          {CLINICAL_FIELDS.filter((f) => ["age", "cp", "thalach", "oldpeak", "ca", "thal"].includes(f.key)).map((f) => (
            <div key={f.key} className="space-y-1">
              <label className="text-xs text-[#9fb0c7] block">{f.label}</label>
              {f.kind === "number" ? (
                <input
                  type="number"
                  value={features[f.key] ?? ""}
                  placeholder="NULL"
                  onChange={(e) =>
                    setFeatures((p) => ({
                      ...p,
                      [f.key]: e.target.value === "" ? null : Number(e.target.value),
                    }))
                  }
                  className="w-full rounded border border-[#2d466b] bg-[#060d18] px-2.5 py-1.5 text-xs font-mono-num text-[#edf2f7]"
                />
              ) : (
                <select
                  value={features[f.key] === null ? "NULL" : String(features[f.key])}
                  onChange={(e) =>
                    setFeatures((p) => ({
                      ...p,
                      [f.key]: e.target.value === "NULL" ? null : Number(e.target.value),
                    }))
                  }
                  className="w-full rounded border border-[#2d466b] bg-[#060d18] px-2.5 py-1.5 text-xs text-[#edf2f7]"
                >
                  <option value="NULL">NULL (Missing)</option>
                  {f.options?.map((o) => (
                    <option key={o.value} value={o.value}>{o.label}</option>
                  ))}
                </select>
              )}
            </div>
          ))}
        </PanelBody>
      </Panel>

      {compareRes ? (
        <div className="space-y-6">
          <Panel>
            <PanelHeader>
              <div>
                <h2 className="text-base font-semibold text-[#edf2f7]">Predicted Probability Across Models</h2>
                <p className="text-xs text-[#9fb0c7]">
                  Note: Predicted probability for this case is distinct from historical cohort accuracy below.
                </p>
              </div>
              <span className="font-mono-num text-xs text-[#14b8a6]">
                Spread: {formatPct(compareRes.summary.probability_spread, 1)}
              </span>
            </PanelHeader>
            <PanelBody>
              <CompareProbabilityChart comparisons={compareRes.comparisons} />
            </PanelBody>
          </Panel>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {compareRes.comparisons.map((c) => (
              <Panel key={c.model_id}>
                <PanelBody className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-[#edf2f7]">{c.model_name}</span>
                    <Badge tone={c.feature_configuration === "Shared9" ? "amber" : "teal"}>
                      {c.feature_configuration}
                    </Badge>
                  </div>
                  <p className="font-mono-num text-2xl font-semibold text-[#edf2f7]">
                    {formatPct(c.estimated_probability, 1)}
                  </p>
                  <p className="text-xs text-[#9fb0c7]">
                    Class {c.predicted_class} · Calibration: <code className="text-[#edf2f7]">{c.calibration_status}</code>
                  </p>
                </PanelBody>
              </Panel>
            ))}
          </div>
        </div>
      ) : null}

      {/* Clearly Separated Historical Cohort Benchmark */}
      {benchmarks.length > 0 ? (
        <Panel>
          <PanelHeader>
            <div>
              <h2 className="text-base font-semibold text-[#edf2f7]">
                Historical Development Cohort Benchmark (Separate Reference Only)
              </h2>
              <p className="text-xs text-[#9fb0c7]">
                Nested 5×3 CV performance on UCI Cleveland (n = 303). Does not represent confidence for any single new input.
              </p>
            </div>
            <Badge tone="neutral">Cleveland n = 303</Badge>
          </PanelHeader>
          <PanelBody className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-[#1e314d] text-[#6c829f]">
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4 text-right">ROC-AUC</th>
                  <th className="py-2 pr-4 text-right">PR-AUC (AP)</th>
                  <th className="py-2 pr-4 text-right">Accuracy</th>
                  <th className="py-2 pr-4 text-right">F1</th>
                  <th className="py-2 text-right">Brier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e314d] font-mono-num">
                {benchmarks.map((b) => (
                  <tr key={b.slug} className="text-[#edf2f7]">
                    <td className="py-2 pr-4 font-sans font-medium">{b.model}</td>
                    <td className="py-2 pr-4 text-right text-[#14b8a6]">{formatMetric(b.roc_auc_mean, 4)}</td>
                    <td className="py-2 pr-4 text-right">{formatMetric(b.pr_auc_mean, 4)}</td>
                    <td className="py-2 pr-4 text-right">{formatMetric(b.accuracy_mean, 4)}</td>
                    <td className="py-2 pr-4 text-right">{formatMetric(b.f1_mean, 4)}</td>
                    <td className="py-2 text-right">{formatMetric(b.brier_mean, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </PanelBody>
        </Panel>
      ) : null}
    </div>
  );
}
