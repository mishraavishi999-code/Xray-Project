import type { ClinicalFeatureKey, ClinicalFeaturesPayload } from "@/types/api";

export interface ClinicalFieldOption {
  value: number;
  label: string;
}

export interface ClinicalFieldMeta {
  key: ClinicalFeatureKey;
  label: string;
  step: "demographics" | "clinical" | "cardiac" | "advanced";
  kind: "number" | "select";
  unit?: string;
  min?: number;
  max?: number;
  numericStep?: number;
  options?: ClinicalFieldOption[];
  tooltip: string;
  inShared9: boolean;
  zeroWarningHint?: string;
}

export const CLINICAL_STEPS: Array<{
  id: ClinicalFieldMeta["step"];
  title: string;
  subtitle: string;
}> = [
  {
    id: "demographics",
    title: "1. Demographics",
    subtitle: "Baseline age and recorded biological sex from the UCI schema.",
  },
  {
    id: "clinical",
    title: "2. Clinical Measurements",
    subtitle: "Resting hemodynamics and blood panels; optional missing values are never converted silently to zero.",
  },
  {
    id: "cardiac",
    title: "3. Cardiac Examination Results",
    subtitle: "Symptom presentation, resting ECG, and exercise stress indicators.",
  },
  {
    id: "advanced",
    title: "4. Advanced Diagnostic Features",
    subtitle: "ST slope, fluoroscopy vessel count (ca), and thallium defect (thal)—often missing outside tertiary centers.",
  },
];

export const CLINICAL_FIELDS: ClinicalFieldMeta[] = [
  {
    key: "age",
    label: "Age",
    step: "demographics",
    kind: "number",
    unit: "years",
    min: 18,
    max: 120,
    numericStep: 1,
    tooltip: "Patient age in completed years (UCI valid range 18–120; Cleveland cohort range 29–77).",
    inShared9: true,
  },
  {
    key: "sex",
    label: "Recorded Sex",
    step: "demographics",
    kind: "select",
    options: [
      { value: 1, label: "Male (1)" },
      { value: 0, label: "Female (0)" },
    ],
    tooltip: "Recorded sex in the historical UCI cohort (0 = female, 1 = male; Cleveland was 68% male).",
    inShared9: true,
  },
  {
    key: "trestbps",
    label: "Resting Blood Pressure",
    step: "clinical",
    kind: "number",
    unit: "mm Hg",
    min: 0,
    max: 260,
    numericStep: 1,
    tooltip: "Resting systolic blood pressure on hospital admission. A value of 0 triggers an implausible-zero data quality warning.",
    inShared9: true,
    zeroWarningHint: "Value 0 mm Hg is physiologically implausible and flagged by the backend.",
  },
  {
    key: "chol",
    label: "Serum Cholesterol",
    step: "clinical",
    kind: "number",
    unit: "mg/dl",
    min: 0,
    max: 700,
    numericStep: 1,
    tooltip: "Total serum cholesterol (mg/dl). Note: historical Switzerland and VA datasets sometimes coded missing cholesterol as 0.",
    inShared9: true,
    zeroWarningHint: "Value 0 mg/dl triggers an implausible-zero alert and can be reclassified as missing.",
  },
  {
    key: "fbs",
    label: "Fasting Blood Sugar > 120 mg/dl",
    step: "clinical",
    kind: "select",
    options: [
      { value: 0, label: "No / <= 120 mg/dl (0)" },
      { value: 1, label: "Yes / > 120 mg/dl (1)" },
    ],
    tooltip: "Binary fasting blood glucose indicator (excluded in Shared9 due to 61% missingness in Switzerland).",
    inShared9: false,
  },
  {
    key: "cp",
    label: "Chest Pain Type",
    step: "cardiac",
    kind: "select",
    options: [
      { value: 1, label: "Typical angina (1)" },
      { value: 2, label: "Atypical angina (2)" },
      { value: 3, label: "Non-anginal pain (3)" },
      { value: 4, label: "Asymptomatic (4)" },
    ],
    tooltip: "Nominal UCI chest pain classification. Asymptomatic (4) frequently aligns with silent ischemia in angiographic cohorts.",
    inShared9: true,
  },
  {
    key: "restecg",
    label: "Resting ECG Results",
    step: "cardiac",
    kind: "select",
    options: [
      { value: 0, label: "Normal (0)" },
      { value: 1, label: "ST-T wave abnormality (1)" },
      { value: 2, label: "Left ventricular hypertrophy (2)" },
    ],
    tooltip: "Resting electrocardiographic classification (nominal categories 0, 1, 2).",
    inShared9: true,
  },
  {
    key: "thalach",
    label: "Maximum Heart Rate Achieved",
    step: "cardiac",
    kind: "number",
    unit: "bpm",
    min: 40,
    max: 240,
    numericStep: 1,
    tooltip: "Peak heart rate recorded during exercise stress testing (beats per minute).",
    inShared9: true,
  },
  {
    key: "exang",
    label: "Exercise-Induced Angina",
    step: "cardiac",
    kind: "select",
    options: [
      { value: 0, label: "No (0)" },
      { value: 1, label: "Yes (1)" },
    ],
    tooltip: "Whether exercise stress induced anginal chest discomfort (0 = no, 1 = yes).",
    inShared9: true,
  },
  {
    key: "oldpeak",
    label: "ST Depression (oldpeak)",
    step: "cardiac",
    kind: "number",
    unit: "mm",
    min: -5.0,
    max: 10.0,
    numericStep: 0.1,
    tooltip: "ST-segment depression induced by exercise relative to rest. Zero is clinically valid here.",
    inShared9: true,
  },
  {
    key: "slope",
    label: "Peak Exercise ST Slope",
    step: "advanced",
    kind: "select",
    options: [
      { value: 1, label: "Upsloping (1)" },
      { value: 2, label: "Flat (2)" },
      { value: 3, label: "Downsloping (3)" },
    ],
    tooltip: "Slope of the peak exercise ST segment (missing in 64.6% Hungary and 51.0% VA Long Beach; excluded in Shared9).",
    inShared9: false,
  },
  {
    key: "ca",
    label: "Fluoroscopy Major Vessels (ca)",
    step: "advanced",
    kind: "select",
    options: [
      { value: 0, label: "0 vessels (0)" },
      { value: 1, label: "1 vessel (1)" },
      { value: 2, label: "2 vessels (2)" },
      { value: 3, label: "3 vessels (3)" },
    ],
    tooltip: "Major vessels (0–3) colored by fluoroscopy. Missing in ~96–99% of external UCI cohorts; excluded in Shared9.",
    inShared9: false,
  },
  {
    key: "thal",
    label: "Thallium Stress Test (thal)",
    step: "advanced",
    kind: "select",
    options: [
      { value: 3, label: "Normal (3)" },
      { value: 6, label: "Fixed defect (6)" },
      { value: 7, label: "Reversible defect (7)" },
    ],
    tooltip: "Nuclear thallium stress perfusion defect code (missing in 90.5% Hungary and 83.0% VA Long Beach; excluded in Shared9).",
    inShared9: false,
  },
];

export const DEFAULT_CLINICAL_INPUT: ClinicalFeaturesPayload = {
  age: 56,
  sex: 1,
  cp: 3,
  trestbps: 132,
  chol: 224,
  fbs: 0,
  restecg: 0,
  thalach: 148,
  exang: 0,
  oldpeak: 0.8,
  slope: 2,
  ca: 0,
  thal: 3,
};
