"use client";
import { ORGAN_NAME } from "@/lib/panels";

type CI = [number, number];
type Dx = {
  task: string; encoder: string; classes: string[]; n: number; counts: Record<string, number>; accuracy: number; accuracy_ci95: CI; macro_auroc: number; macro_auroc_ci95: CI;
  site_only_baseline: { accuracy: number; macro_auroc: number }; serving_192_tiles?: { accuracy: number; macro_auroc: number };
  conformal: { nominal_coverage: number; coverage: number; mean_set_size: number; singleton_rate: number; accuracy_when_singleton: number | null };
  per_class: Record<string, { n: number; auroc: number | null; auroc_ci95: CI | null; recall: number; precision: number }>; confusion: number[][];
  leave_one_collection_out?: Record<string, { n: number; auroc: number; accuracy: number }>;
  external?: { n: number; counts: Record<string, number>; accuracy: number; accuracy_ci95: CI; macro_auroc: number; macro_auroc_ci95: CI; conformal: { coverage: number; mean_set_size: number }; note: string };
};
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const TITLE: Record<string, string> = { origin: "Tissue of origin (tumour type)", lung: "Lung adenocarcinoma versus squamous cell carcinoma", normal: "Tumour versus normal tissue" };

export function DiagnosisSection({ tasks, serving }: { tasks: Record<string, Record<string, Dx>>; serving?: string }) {
  const keys = Object.keys(tasks);
  if (keys.length === 0) return null;
  return (
    <section className="mt-16" id="diagnosis">
      <h2 className="display text-3xl">Diagnosis checks</h2>
      <p className="mt-2 max-w-2xl text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
        Whether a slide is the tumour type it is labelled as, and whether a lung adenocarcinoma could be a squamous carcinoma. Logistic regression on the mean tile embedding, patient-level 5-fold cross-validation,
        temperature scaling and conformal prediction sets. The tissue-source-site baseline shows how much a collection artefact alone could explain.
      </p>
      {keys.map((t) => {
        const enc = tasks[t][serving ?? "h0"] ? (serving ?? "h0") : Object.keys(tasks[t])[0];
        const d = tasks[t][enc];
        return (
          <div key={t} className="mt-6">
            <h3 className="display text-2xl">{TITLE[t] ?? t}</h3>
            <p className="mono mt-1 text-xs" style={{ color: "var(--muted)" }}>{d.n} slides · encoder {enc === "hb" ? "Hibou-B" : "H-optimus-0"} · classes: {d.classes.map((c) => `${ORGAN_NAME[c] ?? c} (${d.counts[c]})`).join(", ")}</p>
            {d.site_only_baseline.accuracy >= d.accuracy && (
              <p className="mt-3 max-w-2xl rounded-md border p-3 text-sm leading-relaxed" style={{ borderColor: "var(--hair)", color: "var(--ink-2)" }}>
                <strong>Read this figure with care.</strong> In TCGA the tissue-source-site code alone predicts this label at least as well as the model ({pct(d.site_only_baseline.accuracy)} versus {pct(d.accuracy)}),
                because contributing sites are largely specific to one tumour type. The cross-validated number therefore cannot separate morphology from a collection artefact{d.external ? "; the external-cohort row (a different consortium, frozen model) is the evidence to rely on" : ", and no independent cohort is available for this task, so it is not claimed as validated"}.
              </p>)}
            <div className="card mt-3 overflow-x-auto">
              <table className="w-full min-w-[560px] text-left text-sm">
                <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Measure", "Value"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
                <tbody>
                  <tr className="border-b hair"><td className="p-3">Cross-validated accuracy [95% CI]</td><td className="mono p-3 text-xs">{pct(d.accuracy)} [{pct(d.accuracy_ci95[0])}, {pct(d.accuracy_ci95[1])}]</td></tr>
                  <tr className="border-b hair"><td className="p-3">Macro-averaged AUROC [95% CI]</td><td className="mono p-3 text-xs">{d.macro_auroc.toFixed(3)} [{d.macro_auroc_ci95[0].toFixed(3)}, {d.macro_auroc_ci95[1].toFixed(3)}]</td></tr>
                  {d.serving_192_tiles && <tr className="border-b hair"><td className="p-3">Under the serving condition (192 tiles)</td><td className="mono p-3 text-xs">accuracy {pct(d.serving_192_tiles.accuracy)}, AUROC {d.serving_192_tiles.macro_auroc.toFixed(3)}</td></tr>}
                  <tr className="border-b hair"><td className="p-3">Tissue-source-site baseline</td><td className="mono p-3 text-xs">accuracy {pct(d.site_only_baseline.accuracy)}, AUROC {d.site_only_baseline.macro_auroc.toFixed(3)}</td></tr>
                  <tr className="border-b hair"><td className="p-3">Conformal sets at {Math.round(d.conformal.nominal_coverage * 100)}% nominal coverage</td><td className="mono p-3 text-xs">coverage {pct(d.conformal.coverage)}, mean set size {d.conformal.mean_set_size.toFixed(2)}, single-class {pct(d.conformal.singleton_rate)}{d.conformal.accuracy_when_singleton != null ? ` (accuracy ${pct(d.conformal.accuracy_when_singleton)})` : ""}</td></tr>
                  {d.external && <tr><td className="p-3">External cohort ({d.external.n} slides, frozen model)</td><td className="mono p-3 text-xs">accuracy {pct(d.external.accuracy)} [{pct(d.external.accuracy_ci95[0])}, {pct(d.external.accuracy_ci95[1])}], AUROC {d.external.macro_auroc.toFixed(3)}</td></tr>}
                </tbody>
              </table>
            </div>
            {d.leave_one_collection_out && (
              <div className="card mt-3 overflow-x-auto">
                <p className="p-3 text-sm" style={{ color: "var(--ink-2)" }}>Leave-one-collection-out: train on three CPTAC-3 collections, test on the held-out fourth (frozen model, different tumour type).</p>
                <table className="w-full min-w-[420px] text-left text-sm">
                  <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Held-out collection", "n", "AUROC", "Accuracy"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
                  <tbody>{Object.entries(d.leave_one_collection_out).map(([c, v]) => (
                    <tr key={c} className="border-b hair last:border-0"><td className="p-3 font-medium">{c.replace("cptac_", "CPTAC-").toUpperCase()}</td><td className="mono p-3 text-xs">{v.n}</td><td className="mono p-3 text-xs">{v.auroc.toFixed(3)}</td><td className="mono p-3 text-xs">{pct(v.accuracy)}</td></tr>))}</tbody>
                </table>
              </div>)}
            <div className="card mt-3 overflow-x-auto">
              <table className="w-full min-w-[560px] text-left text-sm">
                <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Class", "n", "AUROC [95% CI]", "Recall", "Precision"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
                <tbody>
                  {d.classes.map((c) => { const p = d.per_class[c]; return (
                    <tr key={c} className="border-b hair last:border-0"><td className="p-3 font-medium">{ORGAN_NAME[c] ?? c}</td><td className="mono p-3 text-xs">{p.n}</td>
                      <td className="mono p-3 text-xs">{p.auroc != null && p.auroc_ci95 ? `${p.auroc.toFixed(3)} [${p.auroc_ci95[0].toFixed(2)}–${p.auroc_ci95[1].toFixed(2)}]` : "n/a"}</td>
                      <td className="mono p-3 text-xs">{pct(p.recall)}</td><td className="mono p-3 text-xs">{pct(p.precision)}</td></tr>); })}
                </tbody>
              </table>
            </div>
          </div>);
      })}
    </section>
  );
}
