"use client";
import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { ApiError, getModels } from "@/lib/api";
import type { ModelsInfo } from "@/lib/types";
import { LABEL_NAMES } from "@/lib/labels";
import { ORGAN_NAME } from "@/lib/panels";
import { OmicsSection } from "@/components/evidence/OmicsSection";
import { DiagnosisSection } from "@/components/evidence/DiagnosisSection";
import { CtSection } from "@/components/evidence/CtSection";

type M = { auroc: number; auroc_ci95: [number, number]; auprc: number; ece: number; brier: number };
type LabelM = {
  n: number; positives: number; prevalence: number; abmil?: M; logreg_meanpool?: M;
  conformal?: { coverage: number; abstain_rate: number; accuracy_nonabstained?: number };
  [k: string]: unknown;
};
type Paired = { delta_auroc: number; ci95: [number, number]; p_one_sided: number };
type OrganM = { organ: string; encoder: string; arch?: string; n_patients: number; alpha: number; n_sites?: number; labels: Record<string, LabelM & { site_only_baseline?: M; paired_vs_meanpool?: Paired; paired_vs_site_only?: Paired }> };
type Fusion = { labels: Record<string, { n: number; excluded_clinical_features: string[]; complete_case: Record<string, { auroc: number; ci95: [number, number] }>; sweeps: Record<string, Record<string, Record<string, { auroc_mean: number }>>>; fused_vs_best_single: { best_single: string; delta_auroc: number; ci95: [number, number]; p_one_sided: number } }> };
type External = { n_external_patients: number; note: string; labels: Record<string, { n: number; positives: number; prevalence?: number; auroc?: number; auroc_ci95?: [number, number]; tcga_cv_auroc?: number; ece?: number; skipped?: string; conformal?: { coverage: number; nominal_coverage: number; abstain_rate: number } }> };
type SubG = Record<string, { n: number; positives: number; auroc?: number; auroc_ci95?: [number, number]; skipped?: string }>;
type Subgroups = { age_split_median: number; min_events: number; labels: Record<string, Record<string, SubG>> };
type Variants = { protocol: string; labels: Record<string, Record<string, unknown>> };
type Extras = { omics?: any; omics_external?: any; fusion3?: any; arch_abmil?: OrganM; arch_meanlr?: OrganM; variants?: Variants; subgroups?: Subgroups; research_encoder?: OrganM; external?: External; site_held_out?: OrganM; fusion?: Fusion; manifest?: { seed: number; lr: number; epochs: number; cohort: { patient_list_sha256: string; n_patients: number }; env: { git_commit: string; torch: string } } };
const pv = (d?: Paired) => (d ? `${d.delta_auroc >= 0 ? "+" : ""}${d.delta_auroc.toFixed(3)} (p=${d.p_one_sided.toFixed(2)})` : "n/a");
const METHOD: Record<string, string> = { wsi_only: "WSI only", clinical_only: "Clinical only", fused_naive: "Fused, naive fill", fused_dropout: "Fused, dropout-trained", routing: "Routing" };

const NAMES = LABEL_NAMES;
const POS = (v: number) => `${((Math.min(Math.max(v, 0.4), 1) - 0.4) / 0.6) * 100}%`;

function Forest({ rows }: { rows: { name: string; m?: M; b?: M }[] }) {
  return (
    <div className="space-y-1.5" role="list">
      <div className="mono relative h-4 text-[10px] sm:ml-[8.5rem] sm:mr-[7.5rem]" style={{ color: "var(--muted)" }} aria-hidden>
        {[0.5, 0.6, 0.7, 0.8, 0.9, 1].map((t) => (<span key={t} className="absolute -translate-x-1/2" style={{ left: POS(t) }}>{t.toFixed(1)}</span>))}
      </div>
      {rows.map((r) => (
        <div key={r.name} role="listitem" className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1 sm:flex">
          <span className="min-w-0 truncate text-xs font-medium sm:w-32 sm:shrink-0" title={r.name}>{r.name}</span>
          <div className="relative order-last col-span-2 h-6 sm:order-none sm:grow">
            <div className="absolute inset-y-[11px] left-0 right-0 border-t border-dashed hair" />
            <div className="absolute inset-y-0 w-px" style={{ left: POS(0.5), background: "var(--line)" }} title="chance (0.5)" />
            {r.b && <span className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rotate-45 border-2" style={{ left: POS(r.b.auroc), borderColor: "var(--muted)" }} title={`Mean-pool baseline ${r.b.auroc.toFixed(3)}`} />}
            {r.m && (
              <>
                <div className="absolute top-1/2 h-[3px] -translate-y-1/2 rounded" style={{ left: POS(r.m.auroc_ci95[0]), width: `calc(${POS(r.m.auroc_ci95[1])} - ${POS(r.m.auroc_ci95[0])})`, background: "var(--heme)", opacity: 0.5 }} />
                <span className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full" style={{ left: POS(r.m.auroc), background: "var(--heme)" }} title={`AUROC ${r.m.auroc.toFixed(3)} [${r.m.auroc_ci95[0].toFixed(3)} to ${r.m.auroc_ci95[1].toFixed(3)}]`} />
              </>
            )}
          </div>
          <span className="mono shrink-0 text-right text-[11px] sm:w-28">{r.m ? `${r.m.auroc.toFixed(2)} [${r.m.auroc_ci95[0].toFixed(2)}–${r.m.auroc_ci95[1].toFixed(2)}]` : "n/a"}</span>
        </div>
      ))}
      {rows.some((r) => r.m && r.m.auroc_ci95[0] <= 0.5) && (
        <p className="pt-2 text-xs leading-snug" style={{ color: "var(--bad)" }}>
          No demonstrated signal beyond chance (95% interval includes 0.5): {rows.filter((r) => r.m && r.m.auroc_ci95[0] <= 0.5).map((r) => r.name).join(", ")}. The app flags these markers and does not offer them as findings.</p>)}
    </div>
  );
}

export default function Evidence() {
  const [info, setInfo] = useState<ModelsInfo | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { getModels().then(setInfo).catch((e) => setErr(e instanceof ApiError ? e.message : "Unavailable")); }, []);
  const ORDER = ["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"];
  const organs = info ? (Object.values(info.metrics) as OrganM[]).filter((o) => o && o.labels).sort((a, b) => ORDER.indexOf(a.organ) - ORDER.indexOf(b.organ)) : [];
  const [sel, setSel] = useState<string | null>(null);
  const shown = organs.filter((o) => o.organ === (sel ?? organs[0]?.organ));
  const extras = (info?.extras ?? {}) as Record<string, Extras>;
  const liveH0 = info?.serving_encoder === "h0";
  return (
    <div className="mx-auto max-w-[1000px] px-4 py-12 sm:px-6 sm:py-16">
      <p className="eyebrow">Measured performance</p>
      <h1 className="display mt-3 max-w-3xl text-4xl sm:text-5xl">What the models achieved, with the uncertainty attached.</h1>
      <p className="mt-4 max-w-2xl text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
        Every figure here comes from testing on patients the model had not seen: public cohorts split so that no patient is in both training and testing (TCGA; pancreatic models also use CPTAC-3), or an independent group where stated. Ranges are 95% confidence intervals.{" "}
        {liveH0 ? "The chart shows the model the live app uses, working on a fixed-size sample of tissue patches from each slide; the larger research model is compared tumour by tumour below. " : "The chart shows the model the live app actually runs, working on a fixed-size sample of tissue patches from each slide. "}Hollow diamonds mark a simpler baseline for comparison.
      </p>
      <div className="card mt-6 max-w-2xl p-4 text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
        <p className="font-semibold" style={{ color: "var(--ink)" }}>How to read this page</p>
        <p className="mt-1">AUROC is a score from 0.5 (no better than a coin flip) to 1.0 (perfect). The range in brackets is how uncertain that score is: a wide range means the result could easily change with more patients. Where the range reaches down to 0.5, the app says there is no demonstrated signal and does not offer that finding. Models that read the tissue slide alone are moderate; models that read gene activity (expression) are much stronger, and both are shown.</p>
      </div>
      <div className="mt-6 flex flex-wrap gap-4 text-xs" style={{ color: "var(--muted)" }}>
        <span className="flex items-center gap-2"><span className="h-3 w-3 rounded-full" style={{ background: "var(--heme)" }} />Main model (AUROC and range)</span>
        <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rotate-45 border-2" style={{ borderColor: "var(--muted)" }} />Simpler baseline</span>
      </div>
      {!info && !err && <p className="mt-10 flex items-center gap-2 text-sm"><Loader2 size={16} className="animate-spin" />Loading results…</p>}
      {err && <p className="card mt-10 p-5 text-sm">The results service is unavailable right now: {err}</p>}
      {info && organs.length === 0 && (
        <p className="card mt-10 p-6 text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>Validation results are published here as each model finishes training and cross-validation. None have been released yet.</p>
      )}
      {organs.length > 1 && (
        <div className="mt-8 flex flex-wrap gap-2" role="tablist" aria-label="Tumour type">
          {organs.map((o) => (
            <button key={o.organ} role="tab" aria-selected={(sel ?? organs[0].organ) === o.organ} onClick={() => setSel(o.organ)}
              className={`chip !py-2 font-semibold ${(sel ?? organs[0].organ) === o.organ ? "heme" : ""}`}>{ORGAN_NAME[o.organ] ?? o.organ}</button>))}
          <a href="#diagnosis" className="chip !py-2 font-semibold">Diagnosis checks</a>
        </div>)}
      {shown.map((o) => {
        const names = Object.keys(o.labels);
        return (
          <section key={o.organ} className="mt-12">
            <h2 className="display text-3xl">{ORGAN_NAME[o.organ] ?? o.organ}</h2>
            <p className="mono mt-1 text-xs" style={{ color: "var(--muted)" }}>{o.n_patients} patients · encoder {o.encoder === "hb" ? "Hibou-B" : "H-optimus-0"} · abstention at {Math.round((1 - o.alpha) * 100)}% coverage</p>
            <div className="card mt-5 p-5">
              <Forest rows={names.map((n) => {
                const l = o.labels[n];
                const srv = Object.entries(l).find(([k]) => k.endsWith("tiles_serving"))?.[1] as M | undefined;
                return { name: NAMES[n] ?? n, m: srv ?? l.abmil, b: l.logreg_meanpool };
              })} />
            </div>
            <div className="card mt-4 overflow-x-auto">
              <table className="w-full min-w-[620px] text-left text-sm">
                <thead>
                  <tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>
                    {["Biomarker", "Positives / n", "AUROC (full bag)", "AUPRC", "ECE", "Abstains", "Accuracy if not abstained"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {names.map((n) => {
                    const l = o.labels[n];
                    return (
                      <tr key={n} className="border-b hair last:border-0">
                        <td className="p-3 font-medium">{NAMES[n] ?? n}</td>
                        <td className="mono p-3 text-xs">{l.positives} / {l.n}</td>
                        <td className="mono p-3 text-xs">{l.abmil ? `${l.abmil.auroc.toFixed(3)} [${l.abmil.auroc_ci95[0].toFixed(2)}–${l.abmil.auroc_ci95[1].toFixed(2)}]` : "n/a"}</td>
                        <td className="mono p-3 text-xs">{l.abmil ? l.abmil.auprc.toFixed(3) : "n/a"} <span style={{ color: "var(--muted)" }}>(prev {(l.prevalence * 100).toFixed(0)}%)</span></td>
                        <td className="mono p-3 text-xs">{l.abmil ? l.abmil.ece.toFixed(3) : "n/a"}</td>
                        <td className="mono p-3 text-xs">{l.conformal ? `${(l.conformal.abstain_rate * 100).toFixed(0)}%` : "n/a"}</td>
                        <td className="mono p-3 text-xs">{l.conformal?.accuracy_nonabstained != null ? `${(l.conformal.accuracy_nonabstained * 100).toFixed(0)}%` : "n/a"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {(() => {
              const ex = extras[o.organ] ?? {};
              return (
                <>
                  {ex.research_encoder && (
                    <div className="card mt-4 overflow-x-auto">
                      <p className="eyebrow p-4 pb-0">Encoder comparison · same patients, same folds</p>
                      <table className="w-full min-w-[560px] text-left text-sm">
                        <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Biomarker", `H-optimus-0 (1.1B${liveH0 ? ", live upload" : ", research"})`, `Hibou-B (86M${liveH0 ? "" : ", live upload"})`, "Difference"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
                        <tbody>{names.map((n) => { const a = ex.research_encoder!.labels[n]?.abmil; const b = o.labels[n]?.abmil; if (!a || !b) return null; const d = a.auroc - b.auroc; return (
                          <tr key={n} className="border-b hair last:border-0"><td className="p-3 font-medium">{NAMES[n] ?? n}</td>
                            <td className="mono p-3 text-xs">{a.auroc.toFixed(3)} [{a.auroc_ci95[0].toFixed(2)}–{a.auroc_ci95[1].toFixed(2)}]</td>
                            <td className="mono p-3 text-xs">{b.auroc.toFixed(3)} [{b.auroc_ci95[0].toFixed(2)}–{b.auroc_ci95[1].toFixed(2)}]</td>
                            <td className="mono p-3 text-xs" style={{ color: d > 0.02 ? "var(--ok)" : "var(--muted)" }}>{d >= 0 ? "+" : ""}{d.toFixed(3)}</td></tr>); })}</tbody>
                      </table>
                      <p className="p-4 text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>{liveH0 ? "The larger encoder is more accurate. The live upload path currently runs it on a GPU; on a free CPU deployment the service automatically falls back to the smaller encoder. Reference cases use precomputed embeddings." : "The larger encoder is more accurate but needs GPU-class compute; the live upload path uses the smaller encoder so it can run on a free CPU. Reference cases use precomputed embeddings and can use either."}</p>
                    </div>
                  )}
                  {ex.external && (
                    <div className="card mt-4 overflow-x-auto">
                      <p className="eyebrow p-4 pb-0">External validation · independent cohort (CPTAC-3, n={ex.external.n_external_patients})</p>
                      <table className="w-full min-w-[620px] text-left text-sm">
                        <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Biomarker", "Positives / n", "External AUROC", "TCGA CV AUROC", "ECE", "Coverage (nominal)"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
                        <tbody>{Object.entries(ex.external.labels).map(([k, l]) => (
                          <tr key={k} className="border-b hair last:border-0">
                            <td className="p-3 font-medium">{NAMES[k] ?? k}</td>
                            <td className="mono p-3 text-xs">{l.positives} / {l.n}{l.prevalence != null ? ` (${Math.round(l.prevalence * 100)}%)` : ""}</td>
                            {l.skipped ? <td className="p-3 text-xs" colSpan={4} style={{ color: "var(--muted)" }}>not estimated: {l.skipped}</td> : (<>
                              <td className="mono p-3 text-xs">{l.auroc!.toFixed(3)} [{l.auroc_ci95![0].toFixed(2)}–{l.auroc_ci95![1].toFixed(2)}]</td>
                              <td className="mono p-3 text-xs">{l.tcga_cv_auroc?.toFixed(3) ?? "n/a"}</td>
                              <td className="mono p-3 text-xs">{l.ece!.toFixed(3)}</td>
                              <td className="mono p-3 text-xs">{l.conformal!.coverage.toFixed(2)} ({l.conformal!.nominal_coverage.toFixed(2)})</td></>)}
                          </tr>))}</tbody>
                      </table>
                      <p className="p-4 text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>{ex.external.note} The external cohort differs in consortium, scanners, sites and label prevalence, so drops in AUROC, calibration or abstention coverage are expected and are reported as found.</p>
                    </div>
                  )}
                  <div className="card mt-4 overflow-x-auto">
                    <p className="eyebrow p-4 pb-0">Could tissue source site explain it?</p>
                    <table className="w-full min-w-[620px] text-left text-sm">
                      <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Biomarker", "Attention", "Site-only baseline", "Mean-pool baseline", "Attention minus site-only", ex.site_held_out ? "Leave-site-out AUROC" : null].filter(Boolean).map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
                      <tbody>{names.map((n) => { const l = o.labels[n]; const ls = ex.site_held_out?.labels[n]?.abmil; return (
                        <tr key={n} className="border-b hair last:border-0">
                          <td className="p-3 font-medium">{NAMES[n] ?? n}</td>
                          <td className="mono p-3 text-xs">{l.abmil?.auroc.toFixed(3) ?? "n/a"}</td>
                          <td className="mono p-3 text-xs">{l.site_only_baseline?.auroc.toFixed(3) ?? "n/a"}</td>
                          <td className="mono p-3 text-xs">{l.logreg_meanpool?.auroc.toFixed(3) ?? "n/a"}</td>
                          <td className="mono p-3 text-xs">{pv(l.paired_vs_site_only)}</td>
                          {ex.site_held_out && <td className="mono p-3 text-xs">{ls ? `${ls.auroc.toFixed(3)} [${ls.auroc_ci95[0].toFixed(2)}–${ls.auroc_ci95[1].toFixed(2)}]` : "n/a"}</td>}
                        </tr>); })}</tbody>
                    </table>
                    <p className="p-4 text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>A site-only baseline predicts each label from the tissue source site alone ({o.n_sites ?? "?"} sites). If it rivals the image model, part of the signal is cohort or scanner confounding rather than biology. Leave-site-out holds every site out as a whole. p is a one-sided paired bootstrap that attention beats the comparator.</p>
                  </div>
                  {ex.fusion && (
                    <details className="card mt-4 p-4">
                      <summary className="cursor-pointer py-2 text-sm font-semibold">Fusion under missing modalities (WSI + age, sex, stage)</summary>
                      <p className="mt-2 text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>Out-of-fold image-model output stacked with clinical covariates. Mean AUROC over 20 random masks when half of one modality is missing. Stage is excluded for the stage-derived label to prevent target leakage.</p>
                      {Object.entries(ex.fusion.labels).map(([k, l]) => (
                        <div key={k} className="mt-4 overflow-x-auto">
                          <p className="text-sm font-medium">{NAMES[k] ?? k} <span className="mono text-[11px]" style={{ color: "var(--muted)" }}>n={l.n}</span></p>
                          <table className="mt-2 w-full min-w-[520px] text-left text-xs">
                            <thead><tr className="border-b hair" style={{ color: "var(--muted)" }}>{["Strategy", "Complete case", "WSI missing 50%", "Clinical missing 50%", "Both missing 50%"].map((h) => <th key={h} className="p-2 font-medium">{h}</th>)}</tr></thead>
                            <tbody>{Object.keys(METHOD).map((m) => (
                              <tr key={m} className="border-b hair last:border-0"><td className="p-2">{METHOD[m]}</td>
                                <td className="mono p-2">{l.complete_case[m].auroc.toFixed(3)} [{l.complete_case[m].ci95[0].toFixed(2)}–{l.complete_case[m].ci95[1].toFixed(2)}]</td>
                                {["wsi_missing", "clinical_missing", "both_missing"].map((sw) => <td key={sw} className="mono p-2">{l.sweeps[sw]["0.5"][m].auroc_mean.toFixed(3)}</td>)}</tr>))}</tbody>
                          </table>
                          <p className="mono mt-1 text-[11px]" style={{ color: "var(--muted)" }}>fused (dropout) minus best single ({METHOD[l.fused_vs_best_single.best_single]}): {l.fused_vs_best_single.delta_auroc >= 0 ? "+" : ""}{l.fused_vs_best_single.delta_auroc.toFixed(3)} [{l.fused_vs_best_single.ci95[0].toFixed(2)}, {l.fused_vs_best_single.ci95[1].toFixed(2)}], p={l.fused_vs_best_single.p_one_sided.toFixed(2)}</p>
                        </div>))}
                    </details>
                  )}
                  {(ex.arch_abmil || ex.variants) && (
                    <details className="card mt-4 p-4">
                      <summary className="cursor-pointer py-2 text-sm font-semibold">Model selection: which head and which features</summary>
                      {ex.arch_abmil && ex.arch_meanlr && (
                        <div className="mt-3 overflow-x-auto">
                          <p className="text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>Both heads are trained on identical folds with Hibou-B features. The head with the higher mean cross-validated AUROC over all markers is kept (rule fixed in advance): <b>{o.arch === "meanlr" ? "mean-pooled logistic regression" : "gated attention MIL"}</b> for this tumour.</p>
                          <table className="mt-2 w-full min-w-[520px] text-left text-xs">
                            <thead><tr className="border-b hair" style={{ color: "var(--muted)" }}>{["Biomarker", "Gated attention MIL", "Mean-pooled logistic regression"].map((h) => <th key={h} className="p-2 font-medium">{h}</th>)}</tr></thead>
                            <tbody>{names.map((n) => { const a = ex.arch_abmil!.labels[n]?.abmil; const m = ex.arch_meanlr!.labels[n]?.abmil; return (
                              <tr key={n} className="border-b hair last:border-0"><td className="p-2 font-medium">{NAMES[n] ?? n}</td>
                                <td className="mono p-2">{a ? `${a.auroc.toFixed(3)} [${a.auroc_ci95[0].toFixed(2)}–${a.auroc_ci95[1].toFixed(2)}]` : "n/a"}</td>
                                <td className="mono p-2">{m ? `${m.auroc.toFixed(3)} [${m.auroc_ci95[0].toFixed(2)}–${m.auroc_ci95[1].toFixed(2)}]` : "n/a"}</td></tr>); })}</tbody>
                          </table>
                        </div>)}
                      {ex.variants && (
                        <div className="mt-4 overflow-x-auto">
                          <p className="text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>Feature variants with one fixed, untuned logistic regression on the same locked folds ({ex.variants.protocol}). Mean features pool all tiles of a slide; the last column adds the spread of tile features.</p>
                          <table className="mt-2 w-full min-w-[620px] text-left text-xs">
                            <thead><tr className="border-b hair" style={{ color: "var(--muted)" }}>{["Biomarker", "Hibou-B mean", "H-optimus-0 mean", "Both concatenated", "H-optimus-0 mean + spread"].map((h) => <th key={h} className="p-2 font-medium">{h}</th>)}</tr></thead>
                            <tbody>{Object.keys(ex.variants.labels).map((n) => { const row = ex.variants!.labels[n] as Record<string, { auroc: number; auroc_ci95: [number, number] }>; return (
                              <tr key={n} className="border-b hair last:border-0"><td className="p-2 font-medium">{NAMES[n] ?? n}</td>
                                {["hb_mean", "h0_mean", "concat_mean", "h0_mean_std"].map((v) => <td key={v} className="mono p-2">{row[v] ? `${row[v].auroc.toFixed(3)} [${row[v].auroc_ci95[0].toFixed(2)}–${row[v].auroc_ci95[1].toFixed(2)}]` : "n/a"}</td>)}</tr>); })}</tbody>
                          </table>
                        </div>)}
                    </details>
                  )}
                  {ex.subgroups && (
                    <details className="card mt-4 p-4">
                      <summary className="cursor-pointer py-2 text-sm font-semibold">Subgroup performance (sex, age, stage, cohort)</summary>
                      <p className="mt-2 text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>Out-of-fold AUROC within each subgroup, with patient count. Age is split at the cohort median ({ex.subgroups.age_split_median.toFixed(0)} years). A dash means fewer than {ex.subgroups.min_events} positives or negatives, too few events for a stable estimate. Race is not analysed because TCGA race data are sparse and skewed.</p>
                      <div className="mt-3 overflow-x-auto">
                        <table className="w-full min-w-[680px] text-left text-xs">
                          <thead><tr className="border-b hair" style={{ color: "var(--muted)" }}>{["Biomarker", "Sex", "Age", "Stage", "Cohort"].map((h) => <th key={h} className="p-2 font-medium">{h}</th>)}</tr></thead>
                          <tbody>{names.filter((n) => ex.subgroups!.labels[n]).map((n) => (
                            <tr key={n} className="border-b align-top hair last:border-0">
                              <td className="p-2 font-medium">{NAMES[n] ?? n}</td>
                              {["sex", "age", "stage", "cohort"].map((g) => {
                                const sg = ex.subgroups!.labels[n][g];
                                return (<td key={g} className="mono p-2">{!sg ? <span style={{ color: "var(--muted)" }}>n/a</span> : Object.entries(sg).map(([sn, v]) => (
                                  <div key={sn} className="[overflow-wrap:anywhere]">{sn}: {v.auroc != null ? `${v.auroc.toFixed(2)} (n=${v.n})` : "–"}</div>))}</td>);
                              })}
                            </tr>))}</tbody>
                        </table>
                      </div>
                    </details>
                  )}
                  <OmicsSection omics={ex.omics} external={ex.omics_external} fusion={ex.fusion3} wsi={(ex.research_encoder && info?.serving_encoder === "h0" ? ex.research_encoder : o) as never} />
                  {ex.manifest && <p className="mono mt-3 text-[11px] leading-relaxed [overflow-wrap:anywhere]" style={{ color: "var(--muted)" }}>Run details for researchers: seed {ex.manifest.seed} · lr {ex.manifest.lr} · cohort sha256 {ex.manifest.cohort.patient_list_sha256.slice(0, 12)} · commit {ex.manifest.env.git_commit.slice(0, 8)} · torch {ex.manifest.env.torch}</p>}
                </>
              );
            })()}
          </section>
        );
      })}
      {info?.diagnosis && <DiagnosisSection tasks={info.diagnosis as never} serving={info.serving_encoder} />}
      {info && <CtSection />}
      <section className="mt-14 max-w-3xl text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
        <h2 className="eyebrow mb-2">Reading these numbers</h2>
        <p>AUROC does not say how often a positive call is right; that depends on prevalence (shown with AUPRC). Labels come from sequencing calls in surgically resected, mostly US and European cohorts, so performance in other populations or on biopsies may be lower. TCGA slides were scanned at several sites; external-cohort validation is reported as it becomes available. Not for clinical use.</p>
      </section>
    </div>
  );
}
