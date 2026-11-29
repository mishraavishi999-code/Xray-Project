export type ClinicalFeatureKey =
  | "age"
  | "sex"
  | "cp"
  | "trestbps"
  | "chol"
  | "fbs"
  | "restecg"
  | "thalach"
  | "exang"
  | "oldpeak"
  | "slope"
  | "ca"
  | "thal";

export interface ClinicalFeaturesPayload {
  age: number | null;
  sex: 0 | 1 | null;
  cp: 1 | 2 | 3 | 4 | null;
  trestbps: number | null;
  chol: number | null;
  fbs: 0 | 1 | null;
  restecg: 0 | 1 | 2 | null;
  thalach: number | null;
  exang: 0 | 1 | null;
  oldpeak: number | null;
  slope: 1 | 2 | 3 | null;
  ca: 0 | 1 | 2 | 3 | null;
  thal: 3 | 6 | 7 | null;
}

export interface ModelArtifactMeta {
  model_id: string;
  base_slug: string;
  name: string;
  version: string;
  family: string;
  feature_set: "All13" | "Shared9";
  feature_names: ClinicalFeatureKey[];
  calibration_status: string;
  calibration_method: string | null;
  explainer_supported: boolean;
  description: string;
  training_cohort: string;
  training_samples: number;
  internal_cv_roc_auc_mean: number | null;
  internal_cv_brier_mean: number | null;
  artifact_path: string;
  sha256: string;
  disclaimer: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  loaded_models_count: number;
  runtime_training_enabled: boolean;
  disclaimer: string;
}

export interface ModelsListResponse {
  count: number;
  default_model_id: string;
  models: ModelArtifactMeta[];
  disclaimer: string;
}

export interface SchemaResponse {
  all_features: ClinicalFeatureKey[];
  feature_sets: Record<string, ClinicalFeatureKey[]>;
  features: Record<string, unknown>;
  silent_zero_replacement: boolean;
  disclaimer: string;
}

export interface MissingFeaturesInfo {
  missing_input_fields: ClinicalFeatureKey[];
  imputed_by_pipeline: ClinicalFeatureKey[];
  ignored_by_reduced_feature_model: ClinicalFeatureKey[];
  zero_corrected_to_missing: ClinicalFeatureKey[];
  silent_zero_replacement: boolean;
}

export interface ExplanationAvailability {
  available: boolean;
  status: "available" | "unavailable";
  method: string | null;
  scale: string | null;
  reason: string | null;
}

export interface FeatureContribution {
  feature: ClinicalFeatureKey;
  raw_value: number | null;
  is_missing: boolean;
  contribution: number;
  abs_contribution: number;
  direction: "increases_risk" | "decreases_risk" | "neutral";
}

export interface ExplanationDetail {
  available: boolean;
  status: "available" | "unavailable";
  method: string | null;
  scale: string | null;
  reference_distribution: string | null;
  reason: string | null;
  base_value: number | null;
  raw_model_output: number | null;
  additivity_check_abs_diff: number | null;
  contributions: FeatureContribution[];
  caveat: string;
}

export interface PredictResponse {
  model_id: string;
  model_name: string;
  model_version: string;
  feature_configuration: "All13" | "Shared9";
  features_used: ClinicalFeatureKey[];
  predicted_class: 0 | 1;
  predicted_label: string;
  estimated_probability: number;
  calibration_status: string;
  classification_threshold: number;
  input_validation_warnings: string[];
  missing_features_info: MissingFeaturesInfo;
  explanation_availability: ExplanationAvailability;
  disclaimer: string;
}

export interface ExplainResponse extends PredictResponse {
  explanation: ExplanationDetail;
}

export interface CompareResponse {
  comparisons: PredictResponse[];
  summary: {
    n_models: number;
    probability_min: number;
    probability_max: number;
    probability_spread: number;
    unanimous_class: boolean;
  };
  disclaimer: string;
}

export interface DemoCaseItem {
  case_id: string;
  title: string;
  is_synthetic_demo: boolean;
  source_note: string;
  expected_behavior: string;
  clinical_inputs: ClinicalFeaturesPayload;
}

export interface DemoCasesResponse {
  is_synthetic_demo_collection: boolean;
  cases: DemoCaseItem[];
  disclaimer: string;
}

export interface BenchmarkMetricRow {
  model: string;
  slug: string;
  family: string;
  needs_scaling: boolean;
  n_folds: number;
  fit_time_sec_mean: number;
  predict_time_ms_per_sample_mean: number;
  roc_auc_mean: number;
  roc_auc_std: number;
  roc_auc_ci95_nb_lower: number;
  roc_auc_ci95_nb_upper: number;
  roc_auc_oof: number;
  roc_auc_oof_ci95_boot_lower: number;
  roc_auc_oof_ci95_boot_upper: number;
  pr_auc_mean: number;
  accuracy_mean: number;
  balanced_accuracy_mean: number;
  sensitivity_mean: number;
  specificity_mean: number;
  precision_mean: number;
  f1_mean: number;
  mcc_mean: number;
  brier_mean: number;
}

export interface ExternalValidationRow {
  experiment: string;
  data_mode: "raw_external" | "zero_corrected_external";
  hospital: "Hungary" | "Switzerland" | "VA Long Beach";
  model: string;
  slug: string;
  n: number;
  positive_n: number;
  negative_n: number;
  roc_auc: number | null;
  pr_auc: number | null;
  accuracy: number;
  balanced_accuracy: number | null;
  sensitivity: number | null;
  specificity: number | null;
  f1: number;
  brier: number;
  ece: number;
  cal_intercept: number | null;
  cal_slope: number | null;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
  roc_auc_ci95_lower?: number | null;
  roc_auc_ci95_upper?: number | null;
}

export interface AblationRow {
  feature_set: string;
  n_features: number;
  excluded_features: string;
  hospital: string;
  model: string;
  roc_auc: number | null;
  sensitivity: number | null;
  specificity: number | null;
  brier: number;
  fn: number;
  fp: number;
}

export interface SimulatedMcarRow {
  scenario: string;
  missing_rate: number;
  model: string;
  strategy: string;
  roc_auc_mean: number;
  brier_mean: number;
}

export interface CalibrationMetricRow {
  cohort: string;
  data_mode: string;
  model: string;
  calibration: "uncalibrated" | "sigmoid" | "isotonic";
  roc_auc: number | null;
  brier: number;
  log_loss: number;
  ece: number;
  cal_intercept: number | null;
  cal_slope: number | null;
  cal_note: string;
}

export interface ReliabilityBinRow {
  cohort: string;
  data_mode: string;
  model: string;
  calibration: "uncalibrated" | "sigmoid" | "isotonic";
  bin_index: number;
  n: number;
  mean_predicted: number;
  observed_fraction: number;
}

export interface ResearchFigureItem {
  artifact_id?: string;
  group?: "benchmark_v2" | "cross_cohort_v2" | "explainability_v2";
  experiment_id?: string;
  filename: string;
  format: "png" | "svg";
  size_bytes: number;
  relative_path: string;
  caption?: string;
  plain_language_interpretation?: string;
}

export interface ExperimentMetaRecord {
  experiment_id: string;
  title: string;
  evaluation_scope: "internal_cv" | "external_exploratory" | "internal_and_exploratory_explainability";
  cohort: string;
  sample_size: number;
  model_version: string;
  feature_configuration: string;
  primary_metric_definition: string;
  uncertainty_method: string;
  directory: string;
}

export interface AggregateDownloadItem {
  artifact_id: string;
  experiment_id: string;
  kind: "aggregate_table" | "metadata_json" | "figure";
  filename: string;
  relative_path: string;
  format: string;
  size_bytes: number;
  row_count: number | null;
  contains_row_level_patient_data: boolean;
  caption?: string;
  plain_language_interpretation?: string;
  sha256: string;
}

export interface ResultsManifestResponse {
  manifest_version: string;
  model_version: string;
  generated_utc: string;
  excluded_row_level_files: string[];
  privacy_guarantee: string;
  experiments: ExperimentMetaRecord[];
  figure_metadata: Record<string, { caption: string; interpretation: string }>;
  aggregate_downloads: AggregateDownloadItem[];
  manuscript_assets: Array<{
    artifact_id: string;
    filename: string;
    relative_path: string;
    format: string;
    size_bytes: number;
    sha256: string;
  }>;
  disclaimer: string;
}

export interface ManuscriptResponse {
  title: string;
  pdf_available: boolean;
  latex_available: boolean;
  markdown_available: boolean;
  word_count: number;
  sections: {
    abstract: string;
    objectives: string;
    methods: string;
    results: string;
    limitations: string;
    conclusion: string;
  };
  manuscript_assets: ResultsManifestResponse["manuscript_assets"];
  disclaimer: string;
}

