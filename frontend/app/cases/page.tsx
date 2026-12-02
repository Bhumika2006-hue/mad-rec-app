"use client";
import { LABEL_NAMES } from "@/lib/labels";
import { ORGAN_NAME } from "@/lib/panels";
import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { Overlay } from "@/components/SlideOverlay";
import type { SlideResult } from "@/lib/types";
import { API } from "@/lib/api";

interface IndexRow { id: string; organ: string; patient: string; why: string; lead: { label: string; p: number; decision: string; truth: number | null } }
interface Case { id: string; organ: string; patient: string; cohort: string; why: string; provenance: string; results: (SlideResult["results"][number] & { truth: number | null })[]; slide: SlideResult["slide"] }

const ORGAN = ORGAN_NAME;
const NAMES = LABEL_NAMES;
const DEC: Record<string, string> = { likely_positive: "Likely positive", likely_negative: "Likely negative", abstain: "Abstains" };

function verdict(decision: string, truth: number | null, organ?: string) {
  if (truth == null) return { t: "no truth available", cls: "" };
  if (decision === "abstain") return { t: "abstained", cls: "warn" };
  const hit = (decision === "likely_positive") === (truth === 1);
  const ref = organ && ["PDAC", "BRCA", "PRAD", "STAD", "UCEC"].includes(organ) ? "reference label" : "sequencing";
  return hit ? { t: `matches ${ref}`, cls: "ok" } : { t: `disagrees with ${ref}`, cls: "bad" };
}

export default function Cases() {
  const [rows, setRows] = useState<IndexRow[] | null>(null);
  const [sel, setSel] = useState<Case | null>(null);
  const [busy, setBusy] = useState(false);
  const [opacity, setOpacity] = useState(0.55);
  const [src, setSrc] = useState<"api" | "static">("static");
  useEffect(() => {
    (async () => {
      try { const r = await fetch(`${API}/api/cases`); if (r.ok) { const j = await r.json(); if (j.cases?.length) { setSrc("api"); setRows(j.cases); return; } } } catch { /* fall back to the bundled cases */ }
      try { const r = await fetch("/cases/index.json"); setRows(r.ok ? await r.json() : []); } catch { setRows([]); }
    })();
  }, []);
  const open = async (id: string) => { setBusy(true); try { setSel(await (await fetch(src === "api" ? `${API}/api/cases/${id}` : `/cases/${id}.json`)).json()); } finally { setBusy(false); } };
  return (
    <div className="mx-auto max-w-[1100px] px-4 py-12 sm:px-6 sm:py-16">
      <p className="eyebrow">Reference cases</p>
      <h1 className="display mt-3 max-w-3xl text-4xl sm:text-5xl">Real patients the models never trained on.</h1>
      <p className="mt-4 max-w-2xl text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
        Each case is a public TCGA or CPTAC diagnostic slide. The prediction comes from a version of the model that did <em>not</em> see that patient during training, shown next to the laboratory result (for pancreatic cases, the basal-like or classical call derived from tumour RNA-seq).
        Cases are chosen by a fixed rule: confident hits, confident rejections, and the hardest misses, so the failures are shown as plainly as the successes.
      </p>
      {rows === null && <p className="mt-10 flex items-center gap-2 text-sm"><Loader2 className="animate-spin" size={16} />Loading…</p>}
      {rows && rows.length === 0 && <p className="card mt-10 p-6 text-sm" style={{ color: "var(--ink-2)" }}>The reference-case service is not reachable right now (the analysis server may be starting up). Reload in a minute; nothing is cached here, so cases always come from the current validated models.</p>}
      <div className="mt-8 grid gap-6 lg:grid-cols-[320px_1fr]">
        <ul className="space-y-2.5">
          {rows?.map((r) => {
            const v = verdict(r.lead.decision, r.lead.truth, r.organ);
            return (
              <li key={r.id}>
                <button onClick={() => open(r.id)} className="card w-full p-4 text-left transition-transform hover:-translate-y-0.5" aria-pressed={sel?.id === r.id}
                  style={sel?.id === r.id ? { outline: "2px solid var(--heme)" } : undefined}>
                  <div className="flex items-center justify-between gap-2"><span className="mono text-xs">{r.patient}</span><span className={`chip ${v.cls}`}>{v.t}</span></div>
                  <p className="mt-1.5 text-sm font-medium">{ORGAN[r.organ as keyof typeof ORGAN]}</p>
                  <p className="mt-0.5 text-xs" style={{ color: "var(--muted)" }}>{NAMES[r.lead.label] ?? r.lead.label}: p = {r.lead.p.toFixed(2)} · {r.why}</p>
                </button>
              </li>);
          })}
        </ul>
        <div className="min-w-0">
          {busy && <p className="flex items-center gap-2 text-sm"><Loader2 className="animate-spin" size={16} />Loading case…</p>}
          {sel && !busy && (
            <div className="card space-y-6 p-5 sm:p-6">
              <div><p className="eyebrow">{sel.cohort} · {sel.why}</p><h2 className="display mt-1 text-3xl">{sel.patient}</h2></div>
              <div>
                <div className="mb-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs" style={{ color: "var(--muted)" }}><span className="eyebrow">Attention overlay</span>
                  <label className="flex items-center gap-2">overlay <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(parseFloat(e.target.value))} aria-label="Overlay opacity" className="w-24 sm:w-32" /></label></div>
                <Overlay r={{ slide: sel.slide } as SlideResult} opacity={opacity} />
                <p className="mono mt-2 text-[11px]" style={{ color: "var(--muted)" }}>{sel.slide.tiles_analysed} of {sel.slide.tissue_tiles} tissue tiles · {sel.slide.mpp} µm/px</p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[520px] text-left text-sm">
                  <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Biomarker", "Calibrated p", "Model call", "Sequencing", "Outcome"].map((h) => <th key={h} className="p-2.5 font-medium">{h}</th>)}</tr></thead>
                  <tbody>{sel.results.map((b) => { const v = verdict(b.decision, b.truth, sel.organ); return (
                    <tr key={b.label} className="border-b hair last:border-0">
                      <td className="p-2.5 font-medium">{NAMES[b.label] ?? b.label}</td><td className="mono p-2.5 text-xs">{b.probability.toFixed(2)}</td>
                      <td className="p-2.5 text-xs">{DEC[b.decision]}</td><td className="mono p-2.5 text-xs">{b.truth == null ? "n/a" : b.truth ? "positive" : "negative"}</td>
                      <td className="p-2.5"><span className={`chip ${v.cls}`}>{v.t}</span></td></tr>); })}</tbody>
                </table>
              </div>
              <p className="text-[11px] leading-relaxed" style={{ color: "var(--muted)" }}>{sel.provenance} A single case says little about overall performance; see the Performance page for cohort-level results with confidence intervals.</p>
            </div>)}
          {!sel && !busy && rows && rows.length > 0 && <p className="card p-8 text-center text-sm" style={{ color: "var(--muted)" }}>Select a case to see the slide, attention map and result.</p>}
        </div>
      </div>
    </div>
  );
}
