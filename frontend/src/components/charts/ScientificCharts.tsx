"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  AblationRow,
  BenchmarkMetricRow,
  ExternalValidationRow,
  FeatureContribution,
  PredictResponse,
  ReliabilityBinRow,
} from "@/types/api";

const TOOLTIP_STYLE = {
  backgroundColor: "#091425",
  borderColor: "#2d466b",
  borderRadius: "6px",
  fontSize: "12px",
  color: "#edf2f7",
};

export function BenchmarkBarChart({ data }: { data: BenchmarkMetricRow[] }) {
  const rows = data.map((d) => ({
    name: d.model.replace(" (Calibrated)", " (Cal.)").replace("Support Vector Machine", "SVM RBF"),
    roc_auc: Number(d.roc_auc_mean.toFixed(4)),
    brier: Number(d.brier_mean.toFixed(4)),
  }));

  return (
    <div className="h-80 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 8, right: 20, left: 20, bottom: 8 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" domain={[0.4, 1.0]} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <YAxis type="category" dataKey="name" width={140} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Bar dataKey="roc_auc" name="Mean Outer ROC-AUC" fill="#14b8a6" radius={[0, 3, 3, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ExternalCohortChart({ data }: { data: ExternalValidationRow[] }) {
  const cleaned = data.filter((d) => d.data_mode === "zero_corrected_external");
  const models = Array.from(new Set(cleaned.map((d) => d.model))).filter((m) => m !== "Dummy Classifier");
  const rows = models.map((m) => {
    const findSite = (h: string) => cleaned.find((r) => r.model === m && r.hospital === h)?.roc_auc ?? null;
    return {
      model: m.replace(" (Calibrated)", " (Cal.)").replace("Support Vector Machine", "SVM RBF"),
      Hungary: findSite("Hungary"),
      Switzerland: findSite("Switzerland"),
      "VA Long Beach": findSite("VA Long Beach"),
    };
  });

  return (
    <div className="h-80 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 10, right: 20, left: 0, bottom: 30 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="model" stroke="#9fb0c7" tick={{ fontSize: 10 }} angle={-18} textAnchor="end" interval={0} />
          <YAxis domain={[0.5, 1.0]} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Bar dataKey="Hungary" fill="#14b8a6" radius={[2, 2, 0, 0]} />
          <Bar dataKey="Switzerland" fill="#d99b43" radius={[2, 2, 0, 0]} />
          <Bar dataKey="VA Long Beach" fill="#e06c64" radius={[2, 2, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function FeatureAblationChart({ data, hospital }: { data: AblationRow[]; hospital: string }) {
  const order = ["F0_All13", "F1_No_ca", "F2_No_ca_thal", "F3_No_ca_thal_slope", "F4_Shared9"];
  const sub = data.filter((r) => r.hospital === hospital);
  const rows = order.map((cfg) => {
    const getSens = (m: string) => sub.find((r) => r.feature_set === cfg && r.model === m)?.sensitivity ?? null;
    return {
      config: cfg.replace("F0_", "").replace("F1_", "").replace("F2_", "").replace("F3_", "").replace("F4_", ""),
      "Soft Voting (Calibrated)": getSens("Soft Voting (Calibrated)"),
      "Logistic Regression": getSens("Logistic Regression"),
      "Random Forest": getSens("Random Forest"),
      "MLP Classifier": getSens("MLP Classifier"),
    };
  });

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" />
          <XAxis dataKey="config" stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <YAxis domain={[0.3, 1.0]} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Line type="monotone" dataKey="Soft Voting (Calibrated)" stroke="#14b8a6" strokeWidth={2.2} dot={{ r: 4 }} />
          <Line type="monotone" dataKey="Logistic Regression" stroke="#38bdf8" strokeWidth={2} dot={{ r: 3.5 }} />
          <Line type="monotone" dataKey="Random Forest" stroke="#d99b43" strokeWidth={2} dot={{ r: 3.5 }} />
          <Line type="monotone" dataKey="MLP Classifier" stroke="#e06c64" strokeWidth={1.8} strokeDasharray="4 3" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ReliabilityCurveChart({
  bins,
  cohort,
  model,
}: {
  bins: ReliabilityBinRow[];
  cohort: string;
  model: string;
}) {
  const filtered = bins.filter((b) => b.cohort === cohort && b.model === model);
  const methods: Array<"uncalibrated" | "sigmoid" | "isotonic"> = ["uncalibrated", "sigmoid", "isotonic"];
  const colors = { uncalibrated: "#9fb0c7", sigmoid: "#14b8a6", isotonic: "#d99b43" };

  // Build unified points sorted by mean_predicted per method
  const combined = Array.from({ length: 8 }, (_, idx) => {
    const point: Record<string, number | null> = { bin: idx + 1, ideal: (idx + 0.5) / 8 };
    for (const m of methods) {
      const match = filtered.find((b) => b.calibration === m && b.bin_index === idx);
      point[`${m}_pred`] = match ? Number(match.mean_predicted.toFixed(3)) : null;
      point[m] = match ? Number(match.observed_fraction.toFixed(3)) : null;
    }
    return point;
  });

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={combined} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" />
          <XAxis dataKey="bin" stroke="#9fb0c7" tick={{ fontSize: 11 }} label={{ value: "Quantile Bin", position: "insideBottom", offset: -4, fill: "#6c829f", fontSize: 10 }} />
          <YAxis domain={[0, 1]} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Line type="monotone" dataKey="ideal" name="Ideal Quantile Ref." stroke="#475569" strokeDasharray="4 4" dot={false} />
          {methods.map((m) => (
            <Line key={m} type="monotone" dataKey={m} name={`${m} observed`} stroke={colors[m]} strokeWidth={2} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function LocalShapChart({
  contributions,
  scale,
}: {
  contributions: FeatureContribution[];
  scale: string | null;
}) {
  const rows = [...contributions]
    .slice(0, 10)
    .reverse()
    .map((c) => ({
      label: `${c.feature}${c.is_missing ? " (missing)" : ` = ${c.raw_value}`}`,
      contribution: Number(c.contribution.toFixed(4)),
    }));

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 6, right: 24, left: 20, bottom: 6 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <YAxis type="category" dataKey="label" width={145} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <ReferenceLine x={0} stroke="#6c829f" />
          <Bar dataKey="contribution" name={`SHAP (${scale || "attribution"})`} radius={[2, 2, 2, 2]}>
            {rows.map((entry, idx) => (
              <Cell key={idx} fill={entry.contribution >= 0 ? "#e06c64" : "#14b8a6"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CompareProbabilityChart({ comparisons }: { comparisons: PredictResponse[] }) {
  const rows = comparisons.map((c) => ({
    name: `${c.model_name} (${c.feature_configuration})`,
    probability: Number((c.estimated_probability * 100).toFixed(1)),
    threshold: Number((c.classification_threshold * 100).toFixed(1)),
  }));

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 8, right: 24, left: 20, bottom: 8 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" domain={[0, 100]} unit="%" stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <YAxis type="category" dataKey="name" width={205} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <ReferenceLine x={comparisons[0]?.classification_threshold ? comparisons[0].classification_threshold * 100 : 50} stroke="#d99b43" strokeDasharray="4 4" />
          <Bar dataKey="probability" name="Model Probability (%)" fill="#14b8a6" radius={[0, 3, 3, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function FalseNegativeComparisonChart({
  externals,
  ablation,
  hospital,
}: {
  externals: ExternalValidationRow[];
  ablation: AblationRow[];
  hospital: string;
}) {
  const models = ["MLP Classifier", "Soft Voting (Calibrated)", "Logistic Regression", "Random Forest"];
  const rows = models.map((m) => ({
    model: m.replace(" (Calibrated)", " (Cal.)"),
    "Raw All13": externals.find((r) => r.hospital === hospital && r.model === m && r.data_mode === "raw_external")?.fn ?? null,
    "Zero-Corrected All13": externals.find((r) => r.hospital === hospital && r.model === m && r.data_mode === "zero_corrected_external")?.fn ?? null,
    "Zero-Corrected Shared9": ablation.find((r) => r.hospital === hospital && r.model === m && r.feature_set === "F4_Shared9")?.fn ?? null,
  }));

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="model" stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <YAxis stroke="#9fb0c7" tick={{ fontSize: 11 }} label={{ value: "False Negatives", angle: -90, position: "insideLeft", fill: "#6c829f", fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Bar dataKey="Raw All13" fill="#e06c64" radius={[2, 2, 0, 0]} />
          <Bar dataKey="Zero-Corrected All13" fill="#d99b43" radius={[2, 2, 0, 0]} />
          <Bar dataKey="Zero-Corrected Shared9" fill="#14b8a6" radius={[2, 2, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function FourCohortMetricChart({
  benchmarks,
  externals,
  selectedModels,
  metric,
  dataMode,
}: {
  benchmarks: BenchmarkMetricRow[];
  externals: ExternalValidationRow[];
  selectedModels: string[];
  metric: "roc_auc" | "brier" | "sensitivity" | "specificity" | "f1";
  dataMode: "raw_external" | "zero_corrected_external";
}) {
  const benchMetricKey = `${metric}_mean` as keyof BenchmarkMetricRow;
  const rows = selectedModels
    .filter((m) => m !== "Dummy Classifier")
    .map((m) => {
      const cl = benchmarks.find((b) => b.model === m);
      const getExt = (h: string) =>
        externals.find((e) => e.model === m && e.hospital === h && e.data_mode === dataMode)?.[metric] ?? null;
      return {
        model: m.replace(" (Calibrated)", " (Cal.)").replace("Support Vector Machine", "SVM RBF"),
        "Cleveland (Internal CV)": cl ? Number(Number(cl[benchMetricKey]).toFixed(4)) : null,
        "Hungary (Ext.)": getExt("Hungary"),
        "Switzerland (Ext.)": getExt("Switzerland"),
        "VA Long Beach (Ext.)": getExt("VA Long Beach"),
      };
    });

  return (
    <div className="h-80 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 10, right: 20, left: 0, bottom: 30 }}>
          <CartesianGrid stroke="#1e314d" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="model" stroke="#9fb0c7" tick={{ fontSize: 10 }} angle={-15} textAnchor="end" interval={0} />
          <YAxis domain={[0, 1]} stroke="#9fb0c7" tick={{ fontSize: 11 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Bar dataKey="Cleveland (Internal CV)" fill="#38bdf8" radius={[2, 2, 0, 0]} />
          <Bar dataKey="Hungary (Ext.)" fill="#14b8a6" radius={[2, 2, 0, 0]} />
          <Bar dataKey="Switzerland (Ext.)" fill="#d99b43" radius={[2, 2, 0, 0]} />
          <Bar dataKey="VA Long Beach (Ext.)" fill="#e06c64" radius={[2, 2, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
