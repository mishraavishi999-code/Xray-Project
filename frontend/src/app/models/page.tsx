"use client";

import { useEffect, useState } from "react";
import { apiClient, ApiClientError } from "@/lib/api-client";
import { formatMetric } from "@/lib/utils";
import type { BenchmarkMetricRow, ModelArtifactMeta } from "@/types/api";
import { Badge } from "@/components/ui/badge";
import { Panel, PanelBody, PanelHeader } from "@/components/ui/panel";
import { StateNotice } from "@/components/ui/state-notice";

export default function ModelsPage() {
  const [filter, setFilter] = useState<"ALL" | "All13" | "Shared9" | "CALIBRATED">("ALL");
  const [models, setModels] = useState<ModelArtifactMeta[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkMetricRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      try {
        const [mRes, bRes] = await Promise.all([apiClient.getModels(), apiClient.getResearchMetrics()]);
        if (!active) return;
        setModels(mRes.models);
        setBenchmarks(bRes.benchmark_v2_summary);
      } catch (err) {
        if (!active) return;
        setError(err instanceof ApiClientError ? err.message : "Failed to load models.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const visibleModels = models.filter((m) => {
    if (filter === "All13") return m.feature_set === "All13";
    if (filter === "Shared9") return m.feature_set === "Shared9";
    if (filter === "CALIBRATED") return m.calibration_method !== null;
    return true;
  });

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1e314d] pb-6">
        <div className="space-y-2">
          <Badge tone="teal">Trusted Artifact Registry</Badge>
          <h1 className="text-3xl font-semibold tracking-tight text-[#edf2f7]">
            Models &amp; Preprocessing Configurations
          </h1>
          <p className="text-sm text-[#9fb0c7] max-w-2xl">
            Every serving artifact is pre-trained strictly on UCI Cleveland (<span className="font-mono-num">n = 303</span>) and verified via SHA-256 checksum at backend startup.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {(["ALL", "All13", "Shared9", "CALIBRATED"] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setFilter(tab)}
              className={`px-3 py-1.5 rounded text-xs font-medium border cursor-pointer ${
                filter === tab
                  ? "bg-[#122035] text-[#2dd4bf] border-[#14b8a6]"
                  : "bg-[#0c1626] text-[#9fb0c7] border-[#1e314d] hover:border-[#2d466b]"
              }`}
            >
              {tab}
            </button>
          ))}
        </div>
      </div>

      {loading ? (
        <StateNotice title="Loading model artifacts" message="Fetching trusted registry metadata from /api/models..." />
      ) : error ? (
        <StateNotice tone="error" title="Unable to Load Registry" message={error} />
      ) : (
        <div className="grid gap-5 md:grid-cols-2">
          {visibleModels.map((m) => {
            const bench = benchmarks.find((b) => b.slug === m.model_id);
            return (
              <Panel key={m.model_id}>
                <PanelHeader>
                  <div>
                    <h2 className="text-base font-semibold text-[#edf2f7]">{m.name}</h2>
                    <p className="font-mono-num text-[11px] text-[#6c829f]">
                      {m.model_id} · {m.version}
                    </p>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Badge tone={m.feature_set === "Shared9" ? "amber" : "teal"}>{m.feature_set}</Badge>
                    {m.explainer_supported ? <Badge tone="neutral">SHAP</Badge> : null}
                  </div>
                </PanelHeader>
                <PanelBody className="space-y-3 text-xs text-[#9fb0c7]">
                  <p className="leading-relaxed">{m.description}</p>
                  <div className="grid grid-cols-2 gap-3 border-t border-[#1e314d] pt-3 font-mono-num">
                    <div>
                      <span className="text-[#6c829f] block">Calibration</span>
                      <span className="text-[#edf2f7]">{m.calibration_status}</span>
                    </div>
                    <div>
                      <span className="text-[#6c829f] block">Family</span>
                      <span className="text-[#edf2f7]">{m.family}</span>
                    </div>
                    <div>
                      <span className="text-[#6c829f] block">Internal CV ROC-AUC</span>
                      <span className="text-[#14b8a6]">
                        {bench ? `${formatMetric(bench.roc_auc_mean, 4)} ± ${formatMetric(bench.roc_auc_std, 4)}` : formatMetric(m.internal_cv_roc_auc_mean, 4)}
                      </span>
                    </div>
                    <div>
                      <span className="text-[#6c829f] block">Internal CV Brier</span>
                      <span className="text-[#edf2f7]">
                        {bench ? formatMetric(bench.brier_mean, 4) : formatMetric(m.internal_cv_brier_mean, 4)}
                      </span>
                    </div>
                  </div>
                  <p className="font-mono-num text-[10px] text-[#6c829f] truncate pt-1 border-t border-[#1e314d]">
                    SHA-256: {m.sha256}
                  </p>
                </PanelBody>
              </Panel>
            );
          })}
        </div>
      )}
    </div>
  );
}
