"use client";
import { labelName } from "@/lib/labels";

type CI = [number, number];
type OmLabel = { n: number; positives: number; prevalence: number; omics: { auroc: number; auroc_ci95: CI; ece: number }; conformal?: { abstain_rate: number; accuracy_nonabstained?: number | null } };
type OmMetrics = { n_patients: number; n_genes: number; top_genes: number; excluded_expression_derived_labels?: string[]; labels: Record<string, OmLabel> };
type OmExt = { n_external_patients: number; note: string; labels: Record<string, { n: number; positives: number; auroc: number; auroc_ci95: CI; tcga_cv_auroc: number }> };
type F3 = { labels: Record<string, { n_complete_case: number; complete_case: Record<string, { auroc: number; ci95: CI }>;
  fused_vs_best_single: { best_single: string; delta_auroc: number; ci95: CI; p_one_sided: number };
  sweeps: Record<string, Record<string, Record<string, { auroc_mean: number }>>>; fused_wsi_omics_calibration?: { ece: number; conformal?: { abstain_rate: number; accuracy_nonabstained?: number | null } } }> };
type Wsi = { labels: Record<string, { abmil?: { auroc: number; auroc_ci95: CI } } & Record<string, unknown>> };

const f3 = (x?: number) => (x == null ? "n/a" : x.toFixed(3));
const ci = (a?: { auroc: number; auroc_ci95?: CI; ci95?: CI }) => (a ? `${a.auroc.toFixed(3)} [${(a.auroc_ci95 ?? a.ci95)![0].toFixed(2)}–${(a.auroc_ci95 ?? a.ci95)![1].toFixed(2)}]` : "n/a");
const SINGLE: Record<string, string> = { wsi_only: "H&E", omics_only: "expression", clinical_only: "clinical" };

export function OmicsSection({ omics, external, fusion, wsi }: { omics?: OmMetrics; external?: OmExt; fusion?: F3; wsi?: Wsi }) {
  if (!omics) return null;
  const names = Object.keys(omics.labels);
  return (
    <div className="mt-8">
      <h3 className="display text-2xl">Expression (RNA-seq) heads</h3>
      <p className="mt-2 max-w-2xl text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
        Same patients, folds and protocol as the slide heads: the {omics.top_genes} most variable genes of the training patients, L2 logistic regression, temperature scaling and split-conformal abstention.
        {(omics.excluded_expression_derived_labels ?? []).length > 0 ? <>Labels that are themselves computed from the expression profile ({(omics.excluded_expression_derived_labels ?? []).map(labelName).join(", ")}) are left out, because an expression model would recover them by construction.</> : <>No label here is computed from the expression profile itself, so nothing had to be left out.</>}
      </p>
      <div className="card mt-3 overflow-x-auto">
        <table className="w-full min-w-[720px] text-left text-sm">
          <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>
            {["Biomarker", "Positives / n", "Expression AUROC [95% CI]", "H&E AUROC [95% CI]", "ECE", "Abstains", ...(external ? ["External cohort AUROC"] : [])].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
          <tbody>
            {names.map((n) => {
              const l = omics.labels[n]; const w = wsi?.labels[n]?.abmil; const e = external?.labels[n];
              const none = l.omics.auroc_ci95[0] <= 0.5;
              return (
                <tr key={n} className="border-b hair last:border-0">
                  <td className="p-3 font-medium">{labelName(n)}{none && <span className="ml-2 chip warn !py-0.5 text-[10px]">no signal</span>}</td>
                  <td className="mono p-3 text-xs">{l.positives} / {l.n}</td>
                  <td className="mono p-3 text-xs">{ci(l.omics)}</td>
                  <td className="mono p-3 text-xs">{ci(w)}</td>
                  <td className="mono p-3 text-xs">{f3(l.omics.ece)}</td>
                  <td className="mono p-3 text-xs">{l.conformal ? `${(l.conformal.abstain_rate * 100).toFixed(0)}%` : "n/a"}</td>
                  {external && <td className="mono p-3 text-xs">{e ? ci(e) : "–"}</td>}
                </tr>);
            })}
          </tbody>
        </table>
      </div>
      {external && <p className="mt-2 text-[11px] leading-snug" style={{ color: "var(--muted)" }}>External cohort: {external.n_external_patients} patients (CPTAC-3). {external.note}</p>}

      {fusion && Object.keys(fusion.labels).length > 0 && (
        <>
          <h3 className="display mt-8 text-2xl">Slide + expression + clinical fusion</h3>
          <p className="mt-2 max-w-2xl text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
            Stacking of the out-of-fold slide and expression outputs with age, sex and stage (stage is withheld for labels derived from stage). The dropout-trained stacker sees randomly removed modalities during training.
            Complete-case AUROC is on patients who have both a slide and an expression profile. The last column removes the slide in half of the patients.
          </p>
          <div className="card mt-3 overflow-x-auto">
            <table className="w-full min-w-[820px] text-left text-sm">
              <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>
                {["Biomarker", "n", "H&E only", "Expression only", "Fused (dropout)", "Fused − best single [95% CI]", "Slide missing in 50%: fused / expression only"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
              <tbody>
                {Object.entries(fusion.labels).map(([n, l]) => {
                  const d = l.fused_vs_best_single; const sw = l.sweeps?.wsi_missing?.["0.5"];
                  return (
                    <tr key={n} className="border-b hair last:border-0">
                      <td className="p-3 font-medium">{labelName(n)}</td>
                      <td className="mono p-3 text-xs">{l.n_complete_case}</td>
                      <td className="mono p-3 text-xs">{ci(l.complete_case.wsi_only)}</td>
                      <td className="mono p-3 text-xs">{ci(l.complete_case.omics_only)}</td>
                      <td className="mono p-3 text-xs">{ci(l.complete_case.fused_dropout)}</td>
                      <td className="mono p-3 text-xs">{d.delta_auroc >= 0 ? "+" : ""}{d.delta_auroc.toFixed(3)} [{d.ci95[0].toFixed(3)}, {d.ci95[1].toFixed(3)}] vs {SINGLE[d.best_single] ?? d.best_single}</td>
                      <td className="mono p-3 text-xs">{sw ? `${f3(sw.fused_dropout?.auroc_mean)} / ${f3(sw.omics_only?.auroc_mean)}` : "n/a"}</td>
                    </tr>);
                })}
              </tbody>
            </table>
          </div>
        </>)}
    </div>
  );
}
