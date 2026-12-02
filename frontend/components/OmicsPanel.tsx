"use client";
import { ORGAN_NAME } from "@/lib/panels";
import { reliability, pct } from "@/lib/plain";
import { useState } from "react";
import { AlertCircle, CheckCircle2, CircleSlash, Dna, Loader2, Upload, X } from "lucide-react";
import { ApiError, analyzeOmics } from "@/lib/api";
import { labelName } from "@/lib/labels";
import type { BiomarkerResult, OmicsResult, Organ, SlideResult } from "@/lib/types";

const DEC = {
  likely_positive: { t: "Likely positive", cls: "eosin", Icon: CheckCircle2 },
  likely_negative: { t: "Likely negative", cls: "heme", Icon: CircleSlash },
  abstain: { t: "Abstains", cls: "warn", Icon: AlertCircle },
} as const;

function Bar({ p, q }: { p: number; q: number }) {
  return (
    <div className="relative h-2 w-full rounded-full" style={{ background: "var(--bg-2)" }} aria-hidden>
      <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${p * 100}%`, background: "var(--heme)" }} />
      <div className="absolute -top-1 h-4 w-px" style={{ left: `${q * 100}%`, background: "var(--muted)" }} />
      <div className="absolute -top-1 h-4 w-px" style={{ left: `${(1 - q) * 100}%`, background: "var(--muted)" }} />
    </div>
  );
}

export function OmicsPanel({ organ, slide, onInfer }: { organ: Organ; slide: SlideResult | null; onInfer: (gene: string, alteration: string) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [useSlide, setUseSlide] = useState(true);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [res, setRes] = useState<OmicsResult | null>(null);
  const [added, setAdded] = useState<string[]>([]);
  const slideOk = !!slide && slide.organ === organ;

  async function run() {
    if (!file) return;
    setBusy(true); setMsg(null); setRes(null); setAdded([]);
    try {
      const wsi = useSlide && slideOk ? Object.fromEntries(slide!.results.map((r) => [r.label, r.probability])) : undefined;
      setRes(await analyzeOmics(file, organ, wsi));
    } catch (e) { setMsg(e instanceof ApiError ? e.message : "Something went wrong."); }
    finally { setBusy(false); }
  }

  return (
    <section className="card p-5 sm:p-6" aria-label="Expression analysis">
      <div className="flex items-center gap-2"><Dna size={18} style={{ color: "var(--heme)" }} /><h2 className="font-semibold">Expression (RNA-seq) analysis</h2></div>
      <p className="mt-1.5 text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
        Upload a bulk-tumour gene-expression table (gene symbols with an expression value per gene, such as TPM; for example the standard TCGA/GDC gene-expression file). Expression separates many mutation-defined tumour states far better than morphology does. Estimates are hypotheses until confirmed by a laboratory assay.
      </p>
      <div className="mt-4 space-y-3">
        <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed p-5 text-center text-sm hair hover:bg-[var(--bg-2)]">
          <Upload size={20} style={{ color: "var(--heme)" }} />
          <span className="font-medium">{file ? file.name : "Choose an expression table"}</span>
          <span className="text-xs" style={{ color: "var(--muted)" }}>{file ? `${(file.size / 1e6).toFixed(1)} MB` : ".tsv .csv .txt (optionally .gz), up to 40 MB"}</span>
          <input type="file" className="sr-only" accept=".tsv,.csv,.txt,.gz" disabled={busy} onChange={(e) => { setFile(e.target.files?.[0] ?? null); setRes(null); setMsg(null); }} />
        </label>
        {slideOk && (
          <label className="flex items-start gap-2 text-xs leading-snug">
            <input type="checkbox" className="mt-0.5" checked={useSlide} onChange={(e) => setUseSlide(e.target.checked)} />
            <span>Combine with the slide result above for the same patient (WSI + expression stacker, measured under missing data on the Evidence page).</span>
          </label>)}
        <button className="btn w-full" disabled={!file || busy || (file?.size ?? 0) > 40e6} onClick={run}>
          {busy ? <><Loader2 size={16} className="animate-spin" />Analysing…</> : "Analyse expression"}</button>
        {msg && <p role="alert" className="flex items-start gap-2 rounded-lg p-3 text-sm" style={{ background: "var(--bad-soft)", color: "var(--bad)" }}><AlertCircle size={16} className="mt-0.5 shrink-0" />{msg}
          <button className="ml-auto" aria-label="Dismiss" onClick={() => setMsg(null)}><X size={14} /></button></p>}
      </div>

      {res && (
        <div className="mt-6">
          {res.origin && !res.origin.agrees && (
            <p className="mb-3 flex items-start gap-2 rounded-lg p-3 text-sm leading-snug" style={{ background: "var(--warn-soft)", color: "var(--warn)" }} role="alert">
              <AlertCircle size={16} className="mt-0.5 shrink-0" />
              <span>This expression profile does not look like {ORGAN_NAME[res.origin.selected_organ] ?? res.origin.selected_organ}. {res.origin.set.length === 0 || Math.max(...res.origin.probs) < 0.6
                ? <>Its closest match is {ORGAN_NAME[res.origin.top] ?? res.origin.top} ({Math.round(Math.max(...res.origin.probs) * 100)}%), but the model is not confident.</>
                : <>It looks more like {ORGAN_NAME[res.origin.top] ?? res.origin.top}.</>} Check that the right tumour type and the right patient file are selected before reading the estimates below.</span>
            </p>)}
          <p className="eyebrow mb-3">Expression estimates{res.gene_coverage < 0.999 ? ` · ${Math.round(res.gene_coverage * 100)}% of the needed genes were found in your file` : ""}</p>
          <ul className="space-y-3">
            {res.results.map((b: BiomarkerResult & { fused?: NonNullable<OmicsResult["results"][number]["fused"]> }) => {
              const d = b.validation?.no_signal ? { t: "No signal", cls: "warn", Icon: AlertCircle } : DEC[b.decision];
              const f = b.fused && b.fused.uses_slide ? b.fused : null;
              const fd = f ? DEC[f.decision] : null;
              return (
                <li key={b.label} className="rounded-xl border p-3.5 hair">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-semibold">{labelName(b.label)}</span>
                    <span className={`chip ${d.cls}`}><d.Icon size={12} />{d.t}</span>
                  </div>
                  {b.validation?.no_signal && <p className="mt-2 rounded-lg p-2 text-xs leading-snug" style={{ background: "var(--bad-soft)", color: "var(--bad)" }}>This marker could not be predicted better than chance in testing, so this estimate should not be used.</p>}
                  <div className={`mt-2.5 ${b.validation?.no_signal ? "opacity-50" : ""}`}><Bar p={b.probability} q={b.conformal_q} /></div>
                  <div className="mt-1.5 flex flex-wrap justify-between gap-x-4 text-[11px]" style={{ color: "var(--muted)" }}>
                    <span>Estimated likelihood: {pct(b.probability)}</span>
                    {b.validation && <span>Reliability of this check: {reliability(b.validation.auroc).label}</span>}
                  </div>
                  {f && fd && (
                    <div className="mt-2.5 rounded-lg p-2.5 text-xs leading-snug" style={{ background: "var(--bg-2)" }}>
                      <span className={`chip ${fd.cls} mr-2`}><fd.Icon size={12} />{fd.t}</span>
                      Slide and expression combined: estimated likelihood {pct(f.probability)}
                    </div>)}
                  {b.inferred_finding && (
                    <button className="mt-1.5 inline-flex min-h-[40px] items-center text-left text-xs font-semibold underline-offset-4 hover:underline disabled:opacity-60" style={{ color: "var(--heme)" }}
                      disabled={added.includes(b.label)} onClick={() => { onInfer(b.inferred_finding!.gene, b.inferred_finding!.alteration); setAdded([...added, b.label]); }}>
                      {added.includes(b.label) ? "Added to case as inferred" : "Add to case as inferred finding (needs confirmation)"}</button>)}
                </li>);
            })}
          </ul>
          <p className="mt-3 text-[11px] leading-snug" style={{ color: "var(--muted)" }}>&ldquo;Abstains&rdquo; means the evidence is not strong enough to call it either way. These are research estimates from tumour gene activity; confirm with a laboratory test.</p>
        </div>)}
    </section>
  );
}
