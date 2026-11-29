import { Badge } from "@/components/ui/badge";
import { Panel, PanelBody, PanelHeader } from "@/components/ui/panel";
import { StateNotice } from "@/components/ui/state-notice";

export default function AboutPage() {
  return (
    <div className="mx-auto max-w-5xl px-4 sm:px-6 lg:px-8 py-10 space-y-8">
      <div className="space-y-2 border-b border-[#1e314d] pb-6">
        <Badge tone="amber">Governance, Ethics &amp; Limitations</Badge>
        <h1 className="text-3xl font-semibold tracking-tight text-[#edf2f7]">
          About CardioLens AI
        </h1>
        <p className="text-sm text-[#9fb0c7]">
          An educational research prototype investigating tabular cardiovascular ML generalizability across historical clinical cohorts.
        </p>
      </div>

      <StateNotice
        tone="warning"
        title="Not a Clinically Validated Diagnostic Tool"
        message="CardioLens AI must never be used to diagnose, triage, or manage patients. Models were trained solely on 303 historical 1988 Cleveland Clinic records and exhibit significant calibration and sensitivity shifts across external hospitals."
      />

      <div className="grid gap-6 md:grid-cols-2">
        <Panel>
          <PanelHeader><span className="text-sm font-semibold text-[#edf2f7]">Cohort Limitations</span></PanelHeader>
          <PanelBody className="space-y-2 text-xs text-[#9fb0c7] leading-relaxed">
            <p>• Historical 1988–1990 cohorts do not reflect modern diagnostic pathways, statin therapy, or contemporary demographics.</p>
            <p>• Cleveland is ~68% male; Switzerland includes only 8 disease-negative patients (0 negative females) and VA Long Beach includes only 6 females.</p>
            <p>• `ca` and `thal` are missing in 83%–99% of external hospital cohorts; `chol=0` occurs in 100% of Switzerland records.</p>
          </PanelBody>
        </Panel>

        <Panel>
          <PanelHeader><span className="text-sm font-semibold text-[#edf2f7]">Privacy &amp; Engineering Guarantees</span></PanelHeader>
          <PanelBody className="space-y-2 text-xs text-[#9fb0c7] leading-relaxed">
            <p>• Zero runtime training: FastAPI loads pre-trained, SHA-256 verified scikit-learn/XGBoost pipelines once at startup.</p>
            <p>• Zero patient PII persistence or request-body logging; no data is transmitted to external cloud APIs.</p>
            <p>• Non-causal interpretability: SHAP values measure statistical model reliance only and never prove clinical causation.</p>
          </PanelBody>
        </Panel>
      </div>
    </div>
  );
}
