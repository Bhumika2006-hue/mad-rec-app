"use client";
import { reliability, pct } from "@/lib/plain";
import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, CircleSlash, Loader2, ScanLine, Upload, X } from "lucide-react";
import { ApiError, getJob, getModels, uploadSlide } from "@/lib/api";
import type { BiomarkerResult, ModelsInfo, Organ, SlideResult } from "@/lib/types";
import { Overlay } from "@/components/SlideOverlay";
import { LABEL_NAMES } from "@/lib/labels";
import { ORGAN_NAME } from "@/lib/panels";

const NAMES = LABEL_NAMES;
const DEC = {
  likely_positive: { t: "Likely positive", cls: "eosin", Icon: CheckCircle2 },
  likely_negative: { t: "Likely negative", cls: "heme", Icon: CircleSlash },
  abstain: { t: "Abstains", cls: "warn", Icon: AlertCircle },
} as const;

function Bar({ p, q }: { p: number; q: number }) {
  return (
    <div className="relative h-2 w-full rounded-full" style={{ background: "var(--bg-2)" }} aria-hidden>
      <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${p * 100}%`, background: "var(--heme)" }} />
      <div className="absolute -top-1 h-4 w-px" style={{ left: `${q * 100}%`, background: "var(--muted)" }} title="abstention band" />
      <div className="absolute -top-1 h-4 w-px" style={{ left: `${(1 - q) * 100}%`, background: "var(--muted)" }} />
    </div>
  );
}

export function SlidePanel({ organ, onInfer, onResult }: { organ: Organ; onInfer: (gene: string, alteration: string) => void; onResult?: (r: SlideResult | null) => void }) {
  const [info, setInfo] = useState<ModelsInfo | null>(null);
  const [infoErr, setInfoErr] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [mpp, setMpp] = useState("");
  const [phase, setPhase] = useState<"idle" | "uploading" | "queued" | "running" | "done" | "error">("idle");
  const [frac, setFrac] = useState(0);
  const [stage, setStage] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [res, setRes] = useState<SlideResult | null>(null);
  const [opacity, setOpacity] = useState(0.6);
  const [added, setAdded] = useState<string[]>([]);
  const alive = useRef(true);
  useEffect(() => () => { alive.current = false; }, []);
  useEffect(() => { getModels().then(setInfo).catch((e) => setInfoErr(e instanceof ApiError ? e.message : "Unavailable")); }, []);

  const isImage = !!file && /\.(png|jpe?g)$/i.test(file.name);
  const ready = info?.ready && info.organs.includes(organ);

  const run = useCallback(async () => {
    if (!file) return;
    setMsg(null); setRes(null); onResult?.(null); setAdded([]); setPhase("uploading"); setFrac(0);
    try {
      const { job_id } = await uploadSlide(file, organ, mpp ? parseFloat(mpp) : null, setFrac);
      setPhase("queued");
      for (;;) {
        await new Promise((r) => setTimeout(r, 1800));
        if (!alive.current) return;
        const j = await getJob(job_id);
        setStage(j.stage); setFrac(j.progress);
        if (j.status === "running") setPhase("running"); else if (j.status === "queued") setPhase("queued");
        if (j.status === "error") { setPhase("error"); setMsg(j.error ?? "Analysis failed."); return; }
        if (j.status === "done" && j.result) { setRes(j.result); onResult?.(j.result); setPhase("done"); return; }
      }
    } catch (e) { setPhase("error"); setMsg(e instanceof ApiError ? e.message : "Something went wrong."); }
  }, [file, organ, mpp, onResult]);

  const busy = phase === "uploading" || phase === "queued" || phase === "running";
  return (
    <section className="card p-5 sm:p-6" aria-label="H&E slide analysis">
      <div className="flex items-center gap-2"><ScanLine size={18} style={{ color: "var(--heme)" }} /><h2 className="font-semibold">H&amp;E slide analysis</h2></div>
      <p className="mt-1.5 text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
        Estimates biomarker status from how the tissue looks, with a stated confidence. Results are hypotheses that need laboratory confirmation. To keep results quick, a sample of {info?.tile_budget ?? 192} small tissue patches from the slide is analysed, not the whole slide.
      </p>

      {!info && !infoErr && <p className="mt-4 flex items-center gap-2 text-sm"><Loader2 size={15} className="animate-spin" />Checking analysis service…</p>}
      {infoErr && <p className="mt-4 text-sm" style={{ color: "var(--warn)" }}>Analysis service unavailable right now: {infoErr}</p>}
      {info && !info.ready && <p className="mt-4 rounded-lg p-3 text-sm" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>{info.state === "loading" ? "The analysis models are loading. Try again in a minute." : (info.error ?? "Slide analysis is not available yet.")}</p>}
      {info?.ready && !ready && <p className="mt-4 text-sm" style={{ color: "var(--warn)" }}>No validated model is available for this tumour type yet.</p>}

      {ready && (
        <div className="mt-4 space-y-3">
          <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed p-6 text-center text-sm hair hover:bg-[var(--bg-2)]">
            <Upload size={20} style={{ color: "var(--heme)" }} />
            <span className="font-medium">{file ? file.name : "Choose a slide or image region"}</span>
            <span className="text-xs" style={{ color: "var(--muted)" }}>{file ? `${(file.size / 1e6).toFixed(1)} MB` : `.svs .tif .ndpi .scn .mrxs .dcm or PNG/JPEG, up to ${info?.max_upload_mb} MB`}</span>
            <input type="file" className="sr-only" accept=".svs,.tif,.tiff,.ndpi,.scn,.mrxs,.dcm,.png,.jpg,.jpeg" disabled={busy}
              onChange={(e) => { const f = e.target.files?.[0] ?? null; setFile(f); setPhase("idle"); setRes(null); setMsg(f && f.size > (info?.max_upload_mb ?? 400) * 1e6 ? `This file is over ${info?.max_upload_mb} MB. Crop a region of interest and upload that.` : null); }} />
          </label>
          {isImage && (<div><label className="label" htmlFor="mpp">Pixel size in µm (optional)</label>
            <input id="mpp" className="field" inputMode="decimal" placeholder="0.5" value={mpp} onChange={(e) => setMpp(e.target.value)} />
            <p className="mt-1 text-[11px]" style={{ color: "var(--muted)" }}>Plain images carry no scale. Enter it for correct magnification; 0.5 (20×) is assumed if left blank.</p></div>)}
          <button className="btn w-full" disabled={!file || busy || (!!file && file.size > (info?.max_upload_mb ?? 400) * 1e6)} onClick={run}>
            {busy ? <><Loader2 size={16} className="animate-spin" />{phase === "uploading" ? "Uploading" : phase === "queued" ? "Waiting in queue" : stage || "Analysing"}…</> : "Analyse slide"}</button>
          {busy && <div className="h-1.5 overflow-hidden rounded-full" style={{ background: "var(--bg-2)" }}><div className="h-full rounded-full transition-all" style={{ width: `${Math.max(3, frac * 100)}%`, background: "var(--heme)" }} /></div>}
          {msg && <p role="alert" className="flex items-start gap-2 rounded-lg p-3 text-sm" style={{ background: "var(--bad-soft)", color: "var(--bad)" }}><AlertCircle size={16} className="mt-0.5 shrink-0" />{msg}<button className="ml-auto" aria-label="Dismiss" onClick={() => setMsg(null)}><X size={14} /></button></p>}
        </div>
      )}

      {res && (
        <div className="mt-6 space-y-6">
          <div>
            <div className="mb-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs" style={{ color: "var(--muted)" }}>
              <span className="eyebrow">Where the model looked</span>
              <label className="flex items-center gap-2">overlay <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(parseFloat(e.target.value))} aria-label="Overlay opacity" className="w-24 sm:w-32" /></label>
            </div>
            <Overlay r={res} opacity={opacity} />
            <p className="mt-2 text-[11px]" style={{ color: "var(--muted)" }}>Looked at {res.slide.tiles_analysed.toLocaleString()} of {res.slide.tissue_tiles.toLocaleString()} small tissue patches. Brighter overlay = more influence on the result. Analysis took {Math.round(res.seconds)} s.</p>
          </div>

          <div>
            <p className="eyebrow mb-3">Biomarker estimates</p>
            <ul className="space-y-3">
              {res.results.map((b: BiomarkerResult) => {
                const d = b.validation?.no_signal ? { t: "No signal", cls: "warn", Icon: AlertCircle } : DEC[b.decision];
                return (
                  <li key={b.label} className="rounded-xl border p-3.5 hair">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm font-semibold">{NAMES[b.label] ?? b.label}</span>
                      <span className={`chip ${d.cls}`}><d.Icon size={12} />{d.t}</span>
                    </div>
                    {b.validation?.no_signal && (
                      <p className="mt-2 rounded-lg p-2 text-xs leading-snug" style={{ background: "var(--bad-soft)", color: "var(--bad)" }}>
                        This marker could not be predicted better than chance in testing, so this estimate should not be used.</p>)}
                    <div className={`mt-2.5 ${b.validation?.no_signal ? "opacity-50" : ""}`}><Bar p={b.probability} q={b.conformal_q} /></div>
                    <div className="mt-1.5 flex flex-wrap justify-between gap-x-4 text-[11px]" style={{ color: "var(--muted)" }}>
                      <span>Estimated likelihood: {pct(b.probability)}</span>
                      {b.validation && <span>Reliability of this check: {reliability(b.validation.auroc).label}</span>}
                    </div>
                    {b.inferred_finding && (
                      <button className="mt-1.5 inline-flex min-h-[40px] items-center text-left text-xs font-semibold underline-offset-4 hover:underline disabled:opacity-60" style={{ color: "var(--heme)" }}
                        disabled={added.includes(b.label)} onClick={() => { onInfer(b.inferred_finding!.gene, b.inferred_finding!.alteration); setAdded([...added, b.label]); }}>
                        {added.includes(b.label) ? "Added to case as inferred" : "Add to case as inferred finding (needs confirmation)"}</button>)}
                  </li>);
              })}
            </ul>
            <p className="mt-3 text-[11px] leading-snug" style={{ color: "var(--muted)" }}>
              &ldquo;Abstains&rdquo; means the evidence is not strong enough to call it either way. The grey marks on each bar show that uncertain zone. Only part of the slide is analysed, so a full review can differ. These are research estimates; confirm with a laboratory test.</p>
          </div>

          {res.diagnosis && Object.keys(res.diagnosis).length > 0 && (
            <div>
              <p className="eyebrow mb-3">Diagnosis checks</p>
              <ul className="space-y-3">
                {Object.entries(res.diagnosis).map(([task, d]) => {
                  const order = d.probs.map((p, i) => ({ p, c: d.classes[i] })).sort((a, b) => b.p - a.p).slice(0, task === "origin" ? 4 : 2);
                  const v = d.validation;
                  return (
                    <li key={task} className="rounded-xl border p-3.5 hair">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-sm font-semibold">{task === "origin" ? "Tissue of origin (tumour type)" : task === "normal" ? "Tumour versus normal tissue" : "Lung adenocarcinoma vs squamous carcinoma"}</span>
                        {task === "origin" && d.agrees !== undefined && (
                          <span className={`chip ${d.agrees ? "heme" : "warn"}`}>{d.agrees ? <CheckCircle2 size={12} /> : <AlertCircle size={12} />}{d.agrees ? "Consistent with selection" : "Does not match selection"}</span>)}
                      </div>
                      {task === "origin" && d.agrees === false && (
                        <p className="mt-2 rounded-lg p-2 text-xs leading-snug" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>
                          {d.set.length === 0 || Math.max(...d.probs) < 0.6
                            ? <>The slide does not clearly look like {ORGAN_NAME[organ] ?? organ}. Its closest match is {ORGAN_NAME[d.top] ?? d.top} ({(Math.max(...d.probs) * 100).toFixed(0)}%), but the model is not confident. </>
                            : <>The slide looks more like {ORGAN_NAME[d.top] ?? d.top} than {ORGAN_NAME[organ] ?? organ}. </>}
                          Check that the right tumour type is selected before reading the biomarker estimates.</p>)}
                      <ul className="mt-2.5 space-y-1.5">
                        {order.map((o) => (
                          <li key={o.c} className="flex items-center gap-2 text-xs">
                            <span className="w-44 shrink-0 truncate sm:w-56">{ORGAN_NAME[o.c] ?? o.c}</span>
                            <div className="h-2 flex-1 rounded-full" style={{ background: "var(--bg-2)" }}><div className="h-full rounded-full" style={{ width: `${o.p * 100}%`, background: d.set.includes(o.c) ? "var(--heme)" : "var(--muted)" }} /></div>
                            <span className="mono w-10 text-right">{(o.p * 100).toFixed(0)}%</span>
                          </li>))}
                      </ul>
                      <p className="mt-2 text-[11px] leading-snug" style={{ color: "var(--muted)" }}>
                        {d.set.length ? <>Most likely: {d.set.map((c) => ORGAN_NAME[c] ?? c).join(" or ")}.</> : <>The model cannot commit to a single answer.</>}
                        {v.accuracy !== undefined && <> On {v.n} test slides it was right about {Math.round(v.accuracy * 100)}% of the time.</>}
                        {v.external && <> On {v.external.n} slides from an independent group it was right about {Math.round(v.external.accuracy * 100)}% of the time.</>}
                      </p>
                    </li>);
                })}
              </ul>
            </div>)}

          <div>
            <p className="eyebrow mb-3">Patches that influenced the result most</p>
            <div className="grid grid-cols-4 gap-2">
              {res.top_tiles.map((t, i) => (
                // eslint-disable-next-line @next/next/no-img-element
                <figure key={i} className="overflow-hidden rounded-lg border hair"><img src={`data:image/jpeg;base64,${t.image_b64}`} alt={`High-attention tile ${i + 1}`} className="aspect-square w-full object-cover" />
                  <figcaption className="px-1.5 py-1 text-[10px]" style={{ color: "var(--muted)" }}>#{i + 1}</figcaption></figure>))}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
