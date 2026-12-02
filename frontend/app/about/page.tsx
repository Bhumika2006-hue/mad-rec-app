import type { Metadata } from "next";
export const metadata: Metadata = { title: "Method & limits" };

const LIMITS = [
  ["Not clinically validated", "Evaluated retrospectively on public cohorts only. No prospective or regional validation."],
  ["Not a screening tool", "No claim is made about detecting cancer before diagnosis outside the lung-nodule task, and even that is research-grade."],
  ["External validation is partial", "Lung and pancreatic H&E models and their expression heads were tested on an independent cohort (CPTAC-3), as were the lung squamous and tumour-versus-normal diagnosis checks. The breast, prostate, gastric and endometrial models, colorectal H&E and the CT nodule model have no external cohort yet: no open independent set with slides and labels was available."],
  ["Modalities are fused only where data allow", "H&E, expression, CT, clinical covariates and laboratory findings each have their own model or rule. H&E, expression and clinical covariates are combined by a model that was trained and tested with some inputs deliberately missing. No open cohort has paired CT and slides in useful numbers, so CT is not fused, and free-text pathology reports are not model inputs."],
  ["Does not predict treatment response", "It matches confirmed biomarkers to labelled indications. Knowing a mutation is actionable is not knowing which treatment will work best for a patient."],
  ["Rare fusions are never called from morphology", "ALK, ROS1, RET, NTRK and NRG1 fusions need RNA-based testing. The system routes to it instead of guessing."],
  ["Population coverage", "Public cohorts are largely US and European. Performance in South Asian or non-smoking EGFR-enriched populations is not established."],
  ["Knowledge changes", "Approvals are added and withdrawn. The snapshot date is shown with every plan; always check current prescribing information."],
];
const SOURCES = [
  ["FDA drug labels (openFDA)", "CC0", "Indication text, boxed warnings, label dates. Approval pathway read from the label."],
  ["CIViC", "CC0 1.0", "Predictive evidence items with levels, citations and trial identifiers. Shown as context, never as approval."],
  ["TCGA, CPTAC, LIDC-IDRI", "Open (CC BY / open access)", "Public cohorts (slides, RNA-seq, mutation calls, clinical annotation) used to train the models. CPTAC-3 is the independent external test where stated."],
  ["Pathology image models", "Apache-2.0 / MIT", "H-optimus-0 and Hibou-B, used as fixed feature extractors. Models with non-commercial terms are not used in the product."],
  ["Not used", "n/a", "OncoKB (terms prohibit AI use), COSMIC, ClinPGx, DGIdb-derived records."],
];

export default function About() {
  return (
    <div className="mx-auto max-w-[900px] px-4 py-12 sm:px-6 sm:py-16">
      <p className="eyebrow">Method &amp; limitations</p>
      <h1 className="display mt-3 text-4xl sm:text-5xl">What MAD-REC does, and what it refuses to do.</h1>
      <div className="prose-sm mt-8">
        <p>MAD-REC separates two jobs that are often blurred. A <strong>learned layer</strong> estimates biomarker status from tissue and imaging, with calibrated probabilities and an abstain option. A <strong>deterministic layer</strong> with no learned parameters turns laboratory-confirmed findings into FDA-labelled options with sources.</p>
        <p>The learned layer can raise a hypothesis and recommend a confirmatory test. Only the laboratory result can unlock a drug. This is the central safety property, and it is built into the software and checked by automated tests, including one for an indication the FDA withdrew in September 2026.</p>
      </div>
      <h2 className="display mt-12 text-3xl">Limitations</h2>
      <ul className="mt-5 divide-y hair rounded-xl border hair card">
        {LIMITS.map(([t, d]) => (<li key={t} className="p-5"><h3 className="font-semibold">{t}</h3><p className="mt-1.5 text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>{d}</p></li>))}
      </ul>
      <h2 className="display mt-12 text-3xl">Sources and licences</h2>
      <div className="card mt-5 overflow-x-auto">
        <table className="w-full min-w-[520px] text-left text-sm">
          <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}><th className="p-3 font-medium">Source</th><th className="p-3 font-medium">Licence</th><th className="p-3 font-medium">Use</th></tr></thead>
          <tbody>{SOURCES.map(([s, l, u]) => (<tr key={s} className="border-b hair align-top last:border-0"><td className="p-3 font-medium">{s}</td><td className="mono p-3 text-xs">{l}</td><td className="p-3" style={{ color: "var(--ink-2)" }}>{u}</td></tr>))}</tbody>
        </table>
      </div>
      <h2 className="display mt-12 text-3xl">Privacy</h2>
      <p className="mt-4 text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>There is no account. Requests are processed in memory and nothing is stored on the server. Your case draft lives only in your browser and can be cleared with the reset button. Upload de-identified data only.</p>
    </div>
  );
}
