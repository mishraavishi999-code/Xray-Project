import type {
  AblationRow,
  BenchmarkMetricRow,
  CalibrationMetricRow,
  ClinicalFeaturesPayload,
  CompareResponse,
  DemoCasesResponse,
  ExplainResponse,
  ExternalValidationRow,
  HealthResponse,
  ManuscriptResponse,
  ModelsListResponse,
  PredictResponse,
  ReliabilityBinRow,
  ResearchFigureItem,
  ResultsManifestResponse,
  SchemaResponse,
  SimulatedMcarRow,
} from "@/types/api";

const API_BASE =
  process.env.NEXT_PUBLIC_CARDIOLENS_API_URL?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000";

export class ApiClientError extends Error {
  status: number;
  details?: unknown;

  constructor(message: string, status: number, details?: unknown) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.details = details;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        ...(init?.headers ?? {}),
      },
      cache: "no-store",
    });
  } catch (err) {
    throw new ApiClientError(
      `Unable to reach CardioLens API at ${API_BASE}. Ensure the FastAPI backend is running.`,
      0,
      err
    );
  }

  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = text;
    }
  }

  if (!response.ok) {
    const detailMsg =
      typeof parsed === "object" && parsed !== null && "detail" in parsed
        ? String((parsed as { detail: unknown }).detail)
        : typeof parsed === "object" && parsed !== null && "message" in parsed
        ? String((parsed as { message: unknown }).message)
        : `HTTP ${response.status}`;
    throw new ApiClientError(detailMsg, response.status, parsed);
  }

  return parsed as T;
}

export const apiClient = {
  baseUrl: API_BASE,

  getHealth: () => requestJson<HealthResponse>("/api/health"),
  getModels: () => requestJson<ModelsListResponse>("/api/models"),
  getModelDetail: (modelId: string) =>
    requestJson<{ model: ModelsListResponse["models"][number]; disclaimer: string }>(
      `/api/models/${encodeURIComponent(modelId)}`
    ),
  getSchema: () => requestJson<SchemaResponse>("/api/schema"),
  getDemoCases: () => requestJson<DemoCasesResponse>("/api/demo-cases"),

  predict: (body: {
    features: ClinicalFeaturesPayload;
    model_id?: string;
    classification_threshold?: number;
    treat_implausible_zeros_as_missing?: boolean;
  }) =>
    requestJson<PredictResponse>("/api/predict", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  compare: (body: {
    features: ClinicalFeaturesPayload;
    model_ids?: string[];
    classification_threshold?: number;
    treat_implausible_zeros_as_missing?: boolean;
  }) =>
    requestJson<CompareResponse>("/api/predict/compare", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  explain: (body: {
    features: ClinicalFeaturesPayload;
    model_id?: string;
    classification_threshold?: number;
    treat_implausible_zeros_as_missing?: boolean;
  }) =>
    requestJson<ExplainResponse>("/api/explain", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  getResearchSummary: () =>
    requestJson<{
      benchmark_info: Record<string, unknown>;
      cross_cohort_info: Record<string, unknown>;
      top_internal_models: BenchmarkMetricRow[];
      external_key_models: ExternalValidationRow[];
      cohort_missingness_audit: Array<{
        hospital: string;
        feature: string;
        missing_n: number;
        missing_pct: number;
      }>;
      zero_value_audit: Array<{
        hospital: string;
        feature: string;
        zero_count: number;
        missing_count: number;
        n: number;
      }>;
      explainability_overview: {
        supported_shap_models: string[];
        unsupported_shap_models: string[];
        caveat: string;
        highlights?: {
          lr_shap_5fold_spearman: number | null;
          rf_shap_5fold_spearman: number | null;
          hungary_lr_ca_mean_abs_shap: number | null;
          hungary_lr_ca_share_pct: number | null;
          max_oof_additivity_error: number | null;
        };
      };
      disclaimer: string;
    }>("/api/research/summary"),

  getResearchManifest: () => requestJson<ResultsManifestResponse>("/api/research/manifest"),
  getManuscript: () => requestJson<ManuscriptResponse>("/api/research/manuscript"),
  downloadUrl: (artifactId: string) =>
    `${API_BASE}/api/research/download/${encodeURIComponent(artifactId)}`,

  getResearchMetrics: () =>
    requestJson<{
      benchmark_v2_summary: BenchmarkMetricRow[];
      benchmark_v2_folds: Array<Record<string, unknown>>;
      legacy_research_benchmark: Array<Record<string, unknown>>;
      legacy_ensemble_comparison: Array<Record<string, unknown>>;
      experiment_info: Record<string, unknown>;
      disclaimer: string;
    }>("/api/research/metrics"),

  getExternalValidation: () =>
    requestJson<{
      external_validation: ExternalValidationRow[];
      paired_ensemble_vs_baselines: Array<Record<string, unknown>>;
      subgroup_audit: Array<Record<string, unknown>>;
      experiment_info: Record<string, unknown>;
      disclaimer: string;
    }>("/api/research/external-validation"),

  getAblation: () =>
    requestJson<{
      feature_ablation: AblationRow[];
      paired_ablation_vs_all13: Array<Record<string, unknown>>;
      simulated_mcar_missingness: SimulatedMcarRow[];
      disclaimer: string;
    }>("/api/research/ablation"),

  getCalibration: () =>
    requestJson<{
      calibration_metrics: CalibrationMetricRow[];
      reliability_bins: ReliabilityBinRow[];
      disclaimer: string;
    }>("/api/research/calibration"),

  getFigures: () =>
    requestJson<{
      count: number;
      figures: ResearchFigureItem[];
      disclaimer: string;
    }>("/api/research/figures"),

  figureUrl: (group: string, filename: string) =>
    `${API_BASE}/api/research/figures/${encodeURIComponent(group)}/${encodeURIComponent(filename)}`,
};
