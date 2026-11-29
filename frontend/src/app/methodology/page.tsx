import { Badge } from "@/components/ui/badge";
import { Panel, PanelBody, PanelHeader } from "@/components/ui/panel";

export default function MethodologyPage() {
  return (
    <div className="mx-auto max-w-5xl px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="space-y-2 border-b border-[#1e314d] pb-6">
        <Badge tone="teal">Biostatistical &amp; Engineering Protocol</Badge>
        <h1 className="text-3xl font-semibold tracking-tight text-[#edf2f7]">
          Study Methodology &amp; Leakage-Prevention Contract
        </h1>
        <p className="text-sm text-[#9fb0c7]">
          Designed in alignment with TRIPOD+AI reporting principles to separate internal model development from exploratory cross-hospital evaluation.
        </p>
      </div>

      <Panel>
        <PanelHeader>
          <span className="text-sm font-semibold text-[#edf2f7]">1. Leakage-Prevention Rules</span>
        </PanelHeader>
        <PanelBody className="space-y-3 text-sm text-[#9fb0c7] leading-relaxed">
          <p>
            All median/mode imputers, <code className="text-[#edf2f7]">StandardScaler</code> parameters, one-hot encoders, randomized hyperparameter searches, and <code className="text-[#edf2f7]">CalibratedClassifierCV</code> sigmoid/isotonic mappings are fitted strictly inside each Cleveland training fold (<code className="text-[#edf2f7]">n = 303</code> total; 5 outer × 3 inner stratified folds, <code className="text-[#edf2f7]">SEED = 42</code>).
          </p>
          <p>
            External hospital datasets (Hungary <code className="text-[#edf2f7]">n = 294</code>, Switzerland <code className="text-[#edf2f7]">n = 123</code>, VA Long Beach <code className="text-[#edf2f7]">n = 200</code>) never participate in model fitting, scaling, tuning, or threshold selection.
          </p>
        </PanelBody>
      </Panel>

      <Panel>
        <PanelHeader>
          <span className="text-sm font-semibold text-[#edf2f7]">2. Correlated CV Uncertainty &amp; Metric Definitions</span>
        </PanelHeader>
        <PanelBody className="space-y-3 text-sm text-[#9fb0c7] leading-relaxed">
          <p>
            Because 5-fold CV training splits share ~75% of patients, CardioLens AI computes 95% fold-level confidence intervals via the <strong>Nadeau &amp; Bengio (2003)</strong> corrected resampled <em>t</em>-interval (<code className="text-[#edf2f7]">df = 4</code>) rather than naive independent-fold standard errors, paired with 2,000-resample stratified bootstrap CIs on pooled out-of-fold predictions.
          </p>
          <p>
            Primary model selection was prespecified as <strong>mean outer-fold ROC-AUC</strong>. PR-AUC is explicitly defined as Average Precision (<code className="text-[#edf2f7]">average_precision_score</code>, baseline = 0.4587 in Cleveland).
          </p>
        </PanelBody>
      </Panel>

      <Panel>
        <PanelHeader>
          <span className="text-sm font-semibold text-[#edf2f7]">3. Exploratory vs. Confirmatory Discipline</span>
        </PanelHeader>
        <PanelBody className="space-y-3 text-sm text-[#9fb0c7] leading-relaxed">
          <p>
            Because external hospital missingness patterns and zero-coded cholesterol anomalies informed the predefined <code className="text-[#edf2f7]">Shared9</code> feature subset, <code className="text-[#edf2f7]">F0–F4</code> ablation ladder, and <code className="text-[#edf2f7]">chol=0</code>/<code className="text-[#edf2f7]">trestbps=0</code> reclassification rules, all external evaluations are labeled <strong>exploratory</strong>. Deployment models are never selected retrospectively from external test outcomes.
          </p>
        </PanelBody>
      </Panel>
    </div>
  );
}
