"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { Loader2, Plus, Trash2, RotateCcw, FlaskConical, Check, FileUp, ScanLine } from "lucide-react";
import { ApiError, getTherapy } from "@/lib/api";
import { ALTERATION_HINTS, ASSAYS, GENE_RE, ORGANS, PANEL } from "@/lib/panels";
import type { Assay, FindingIn, Organ, SlideResult, TherapyReport } from "@/lib/types";
import { ResultView } from "@/components/ResultView";
import { SlidePanel } from "@/components/SlidePanel";
import { CtPanel } from "@/components/CtPanel";
import { OmicsPanel } from "@/components/OmicsPanel";

interface Row extends FindingIn { id: number }
const STORE = "madrec.case.v1";
let seq = 1;

const EXAMPLE: { organ: Organ; rows: Omit<Row, "id">[]; tested: string[] } = {
  organ: "LUAD",
  rows: [{ gene: "EGFR", alteration: "Exon 19 deletion", assay: "NGS_DNA", source: "reported" }],
  tested: ["ALK", "ROS1", "KRAS"],
};

export default function Workspace() {
  const [organ, setOrgan] = useState<Organ>("LUAD");
  const [rows, setRows] = useState<Row[]>([]);
  const [tested, setTested] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [report, setReport] = useState<TherapyReport | null>(null);
  const [slide, setSlide] = useState<SlideResult | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    try {
      const s = JSON.parse(localStorage.getItem(STORE) ?? "null");
      if (s?.organ) { setOrgan(s.organ); setRows((s.rows ?? []).map((r: Omit<Row, "id">) => ({ ...r, id: seq++ }))); setTested(s.tested ?? []); }
    } catch { /* storage unavailable: start empty */ }
  }, []);
  useEffect(() => {
    try { localStorage.setItem(STORE, JSON.stringify({ organ, rows: rows.map(({ id, ...r }) => r), tested })); } catch { /* ignore */ }
  }, [organ, rows, tested]);

  const panel = PANEL[organ];
  const invalid = useMemo(() => rows.some((r) => !GENE_RE.test(r.gene.trim()) || !r.alteration.trim()), [rows]);
  const addRow = (gene = "", source: "reported" | "model" = "reported") => setRows((r) => [...r, { id: seq++, gene, alteration: "", assay: "NGS_DNA", source }]);
  const patch = (id: number, p: Partial<Row>) => setRows((rs) => rs.map((r) => (r.id === id ? { ...r, ...p } : r)));
  const changeOrgan = (o: Organ) => { setOrgan(o); setSlide(null); setReport(null); setErr(null); setTested((t) => t.filter((g) => PANEL[o].includes(g))); };
  const reset = () => { setRows([]); setTested([]); setReport(null); setErr(null); };
  const loadExample = () => { setOrgan(EXAMPLE.organ); setRows(EXAMPLE.rows.map((r) => ({ ...r, id: seq++ }))); setTested(EXAMPLE.tested); setReport(null); setErr(null); };

  async function run() {
    setBusy(true); setErr(null);
    try {
      const findings = rows.map(({ id, ...r }) => ({ ...r, gene: r.gene.trim().toUpperCase(), alteration: r.alteration.trim(), assay: (r.source === "model" ? "MODEL" : r.assay) as Assay }));
      const rep = await getTherapy(organ, findings, tested);
      setReport(rep);
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
    } catch (e) { setErr(e instanceof ApiError ? e.message : "Something went wrong."); setReport(null); }
    finally { setBusy(false); }
  }

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 sm:py-14">
      <header className="max-w-2xl">
        <p className="eyebrow">Case workspace</p>
        <h1 className="display mt-3 text-4xl sm:text-5xl">Build the case. Get a sourced plan.</h1>
        <p className="mt-4 text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
          Enter results exactly as they were reported. Drugs are matched only to findings from a laboratory assay. Anything inferred by a model is treated as a hypothesis and routed to confirmatory testing.
        </p>
      </header>

      <div className="mt-10 grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-[minmax(0,430px)_minmax(0,1fr)] lg:items-start">
        <div className="min-w-0 space-y-6 lg:sticky lg:top-24 lg:max-h-[calc(100vh-7rem)] lg:overflow-y-auto lg:pr-1">
        <section className="card p-5 sm:p-6" aria-label="Case inputs">
          <fieldset>
            <legend className="label">Tumour type</legend>
            <div className="grid grid-cols-2 gap-1.5 rounded-xl p-1 min-[420px]:grid-cols-4" style={{ background: "var(--bg-2)" }} role="radiogroup">
              {ORGANS.map((o) => (
                <button key={o.id} role="radio" aria-checked={organ === o.id} onClick={() => changeOrgan(o.id)}
                  className="rounded-lg px-2 py-2.5 text-[13px] font-semibold transition-colors"
                  style={organ === o.id ? { background: "var(--card)", color: "var(--heme)", boxShadow: "var(--shadow)" } : { color: "var(--ink-2)" }}>{o.short}</button>))}
            </div>
            <p className="mt-2 text-xs" style={{ color: "var(--muted)" }}>{ORGANS.find((o) => o.id === organ)?.name}</p>
          </fieldset>

          <div className="mt-6">
            <div className="flex items-center justify-between"><p className="label !mb-0">Molecular findings</p>
              <button className="chip heme !py-2 font-semibold" onClick={() => addRow()}>+ Add finding</button></div>
            {rows.length === 0 && <p className="mt-3 rounded-lg border border-dashed p-4 text-sm hair" style={{ color: "var(--muted)" }}>No findings yet. Add a laboratory result, or load the example.</p>}
            <ul className="mt-3 space-y-3">
              {rows.map((r) => (
                <li key={r.id} className="rounded-xl border p-3 hair">
                  <div className="grid grid-cols-[1fr_1.4fr_auto] gap-2">
                    <div><label className="label" htmlFor={`g${r.id}`}>Gene</label>
                      <input id={`g${r.id}`} list={`gl-${organ}`} className="field mono uppercase" value={r.gene} maxLength={12} onChange={(e) => patch(r.id, { gene: e.target.value })} placeholder="EGFR" autoComplete="off" /></div>
                    <div><label className="label" htmlFor={`a${r.id}`}>Alteration</label>
                      <input id={`a${r.id}`} list={`al-${r.id}`} className="field" value={r.alteration} maxLength={80} onChange={(e) => patch(r.id, { alteration: e.target.value })} placeholder="L858R" autoComplete="off" />
                      <datalist id={`al-${r.id}`}>{(ALTERATION_HINTS[r.gene.trim().toUpperCase()] ?? []).map((h) => <option key={h} value={h} />)}</datalist></div>
                    <button className="mt-5 grid h-11 w-11 shrink-0 place-items-center self-start rounded-lg hover:bg-[var(--bg-2)]" aria-label="Remove finding" onClick={() => setRows(rows.filter((x) => x.id !== r.id))}><Trash2 size={16} /></button>
                  </div>
                  <div className="mt-2.5 grid grid-cols-2 gap-2">
                    <div><label className="label" htmlFor={`s${r.id}`}>Source</label>
                      <select id={`s${r.id}`} className="field" value={r.source} onChange={(e) => patch(r.id, { source: e.target.value as "reported" | "model" })}>
                        <option value="reported">Laboratory result</option><option value="model">Model inference</option></select></div>
                    <div><label className="label" htmlFor={`as${r.id}`}>Assay</label>
                      <select id={`as${r.id}`} className="field" disabled={r.source === "model"} value={r.source === "model" ? "MODEL" : r.assay} onChange={(e) => patch(r.id, { assay: e.target.value as Assay })}>
                        {r.source === "model" ? <option value="MODEL">n/a</option> : ASSAYS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}</select></div>
                  </div>
                  {r.gene && !GENE_RE.test(r.gene.trim()) && <p className="mt-2 text-xs" style={{ color: "var(--bad)" }}>Use a gene symbol such as EGFR (letters, digits, hyphen).</p>}
                </li>))}
            </ul>
            <datalist id={`gl-${organ}`}>{panel.map((g) => <option key={g} value={g} />)}</datalist>
          </div>

          <div className="mt-6">
            <p className="label">Tested, no alteration found</p>
            <p className="mb-2.5 text-xs leading-snug" style={{ color: "var(--muted)" }}>Wild-type status is only assumed for genes you mark here. It is what allows, for example, RAS wild-type to be established in colorectal cancer.</p>
            <div className="flex flex-wrap gap-2">
              {panel.map((g) => {
                const on = tested.includes(g);
                return (<button key={g} aria-pressed={on} onClick={() => setTested(on ? tested.filter((x) => x !== g) : [...tested, g])} className={`chip mono !py-2.5 ${on ? "ok" : ""}`}>{on && <Check size={12} />}{g}</button>);
              })}
            </div>
          </div>

          {err && <p role="alert" className="mt-5 rounded-lg p-3 text-sm" style={{ background: "var(--bad-soft)", color: "var(--bad)" }}>{err}</p>}
          <div className="mt-6 flex flex-wrap gap-2">
            <button className="btn grow" disabled={busy || invalid} onClick={run}>{busy ? <><Loader2 size={16} className="animate-spin" />Matching…</> : <><FlaskConical size={16} />Generate plan</>}</button>
            <button className="btn ghost" onClick={loadExample} title="Load example inputs"><FileUp size={15} />Example</button>
            <button className="btn ghost" onClick={reset} aria-label="Clear case"><RotateCcw size={15} /></button>
          </div>
          <p className="mt-3 text-[11px] leading-snug" style={{ color: "var(--muted)" }}>Inputs stay in your browser draft and are sent only to compute the plan. Nothing is stored on the server. Example inputs are illustrative, not a real patient.</p>
        </section>
        <SlidePanel organ={organ} onResult={setSlide} onInfer={(g, a) => setRows((rs) => [...rs, { id: seq++, gene: g, alteration: a, assay: "NGS_DNA", source: "model" }])} />
        <OmicsPanel organ={organ} slide={slide} onInfer={(g, a) => setRows((rs) => [...rs, { id: seq++, gene: g, alteration: a, assay: "NGS_DNA", source: "model" }])} />
        {organ === "LUAD" && <CtPanel />}
        </div>

        <div ref={resultRef} className="min-w-0 scroll-mt-24" aria-live="polite">
          {busy && !report && <div className="card flex items-center gap-3 p-6 text-sm"><Loader2 className="animate-spin" size={18} />Matching findings against the knowledge base…</div>}
          {!report && !busy && (
            <div className="card p-8 text-center sm:p-12">
              <FlaskConical size={30} className="mx-auto" style={{ color: "var(--heme)" }} />
              <h2 className="display mt-4 text-3xl">Your plan appears here.</h2>
              <p className="mx-auto mt-3 max-w-md text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>Matched FDA-labelled options with the verbatim indication, exclusions, the follow-up tests still needed, and supporting CIViC evidence, each with its source.</p>
            </div>)}
          {report && <ResultView r={report} />}
        </div>
      </div>
    </div>
  );
}
