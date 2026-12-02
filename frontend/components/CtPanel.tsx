"use client";
import { reliability, pct, agreement } from "@/lib/plain";
import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, CircleSlash, Crosshair, Loader2, Scan, Upload } from "lucide-react";
import { API, ApiError } from "@/lib/api";

interface CtMeta { ct_id: string; slices: number; height: number; width: number; spacing_mm: number[] }
interface CtInfo { ready: boolean; state?: "loading" | "ready" | "unavailable"; error: string | null; max_upload_mb: number; metrics: { cnn?: { auroc: number; auroc_ci95: [number, number] }; diameter_only_baseline?: { auroc: number }; n_nodules?: number } }
interface CtResult {
  probability: number; decision: "likely_suspicious" | "likely_benign_appearing" | "abstain"; ensemble: number; spread: number; conformal_q: number; alpha: number;
  previews: string[]; note: string | null; label: string;
  validation: { auroc: number | null; auroc_ci95: [number, number] | null; n: number | null; diameter_baseline_auroc: number | null };
}
const DEC = {
  likely_suspicious: { t: "Suspicious appearance", cls: "eosin", Icon: CheckCircle2 },
  likely_benign_appearing: { t: "Benign-appearing", cls: "heme", Icon: CircleSlash },
  abstain: { t: "Abstains", cls: "warn", Icon: AlertCircle },
} as const;

function upload(file: File, onProgress: (f: number) => void): Promise<CtMeta> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest(); const fd = new FormData(); fd.append("file", file);
    xhr.open("POST", `${API}/api/ct`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onerror = () => reject(new ApiError(0, "Upload failed. Check your connection."));
    xhr.onload = () => {
      let b: { detail?: unknown } & Partial<CtMeta> = {};
      try { b = JSON.parse(xhr.responseText); } catch { /* proxy error page */ }
      if (xhr.status === 200 && b.ct_id) return resolve(b as CtMeta);
      reject(new ApiError(xhr.status, typeof b.detail === "string" ? b.detail : xhr.status === 413 ? "File too large for the server." : `Upload failed (${xhr.status}).`));
    };
    xhr.send(fd);
  });
}

export function CtPanel() {
  const [info, setInfo] = useState<CtInfo | null>(null);
  const [infoErr, setInfoErr] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [phase, setPhase] = useState<"idle" | "uploading" | "viewing" | "scoring">("idle");
  const [frac, setFrac] = useState(0);
  const [msg, setMsg] = useState<string | null>(null);
  const [meta, setMeta] = useState<CtMeta | null>(null);
  const [k, setK] = useState(0);
  const [lung, setLung] = useState(true);
  const [pt, setPt] = useState<{ x: number; y: number; z: number } | null>(null);
  const [res, setRes] = useState<CtResult | null>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  useEffect(() => { fetch(`${API}/api/ct/info`).then((r) => r.json()).then(setInfo).catch(() => setInfoErr("Unavailable")); }, []);

  const go = useCallback(async () => {
    if (!file) return;
    setMsg(null); setRes(null); setPt(null); setPhase("uploading"); setFrac(0);
    try { const m = await upload(file, setFrac); setMeta(m); setK(Math.floor(m.slices / 2)); setPhase("viewing"); }
    catch (e) { setPhase("idle"); setMsg(e instanceof ApiError ? e.message : "Upload failed."); }
  }, [file]);

  const onClick = (e: React.MouseEvent<HTMLImageElement>) => {
    if (!meta || !imgRef.current) return;
    const r = imgRef.current.getBoundingClientRect();
    setPt({ x: Math.round(((e.clientX - r.left) / r.width) * meta.width), y: Math.round(((e.clientY - r.top) / r.height) * meta.height), z: k });
    setRes(null); setMsg(null);
  };
  const score = async () => {
    if (!meta || !pt) return;
    setPhase("scoring"); setMsg(null);
    try {
      const r = await fetch(`${API}/api/ct/${meta.ct_id}/score`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(pt) });
      const b = await r.json();
      if (!r.ok) throw new ApiError(r.status, typeof b.detail === "string" ? b.detail : "Scoring failed.");
      setRes(b);
    } catch (e) { setMsg(e instanceof ApiError ? e.message : "Scoring failed."); }
    setPhase("viewing");
  };
  const keys = (e: React.KeyboardEvent) => { if (!meta) return; if (e.key === "ArrowUp" || e.key === "ArrowRight") setK((v) => Math.min(meta.slices - 1, v + 1)); if (e.key === "ArrowDown" || e.key === "ArrowLeft") setK((v) => Math.max(0, v - 1)); };

  const m = info?.metrics;
  const url = meta ? `${API}/api/ct/${meta.ct_id}/slice/${k}?level=${lung ? -600 : 40}&width=${lung ? 1500 : 400}` : "";
  return (
    <section className="card p-5 sm:p-6" aria-label="Chest CT nodule analysis">
      <div className="flex items-center gap-2"><Scan size={18} style={{ color: "var(--heme)" }} /><h2 className="font-semibold">Chest CT nodule analysis</h2></div>
      <p className="mt-1.5 text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
        Scores how suspicious a selected lung nodule looks to a radiologist-trained model. It is not a diagnosis. Upload a DICOM series (.zip) or NIfTI, scroll to the nodule and click it.
      </p>
      {!info && !infoErr && <p className="mt-4 flex items-center gap-2 text-sm"><Loader2 size={15} className="animate-spin" />Checking CT service…</p>}
      {infoErr && <p className="mt-4 text-sm" style={{ color: "var(--warn)" }}>CT service unavailable right now.</p>}
      {info && !info.ready && <p className="mt-4 rounded-lg p-3 text-sm" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>{info.state === "loading" ? "The CT model is loading. Try again in a minute." : (info.error ?? "CT analysis is not available yet.")}</p>}

      {info?.ready && !meta && (
        <div className="mt-4 space-y-3">
          <label className="flex cursor-pointer flex-col items-center gap-2 rounded-xl border border-dashed p-6 text-center text-sm hair hover:bg-[var(--bg-2)]">
            <Upload size={20} style={{ color: "var(--heme)" }} />
            <span className="font-medium">{file ? file.name : "Choose a CT series"}</span>
            <span className="text-xs" style={{ color: "var(--muted)" }}>{file ? `${(file.size / 1e6).toFixed(1)} MB` : `.zip of DICOM, .nii or .nii.gz, up to ${info.max_upload_mb} MB`}</span>
            <input type="file" className="sr-only" accept=".zip,.nii,.gz" disabled={phase === "uploading"} onChange={(e) => { setFile(e.target.files?.[0] ?? null); setMsg(null); }} />
          </label>
          <button className="btn w-full" disabled={!file || phase === "uploading" || (!!file && file.size > info.max_upload_mb * 1e6)} onClick={go}>
            {phase === "uploading" ? <><Loader2 size={16} className="animate-spin" />Uploading…</> : "Load scan"}</button>
          {phase === "uploading" && <div className="h-1.5 overflow-hidden rounded-full" style={{ background: "var(--bg-2)" }}><div className="h-full rounded-full transition-all" style={{ width: `${Math.max(3, frac * 100)}%`, background: "var(--heme)" }} /></div>}
        </div>
      )}
      {msg && <p role="alert" className="mt-3 flex items-start gap-2 rounded-lg p-3 text-sm" style={{ background: "var(--bad-soft)", color: "var(--bad)" }}><AlertCircle size={16} className="mt-0.5 shrink-0" />{msg}</p>}

      {meta && (
        <div className="mt-4 space-y-3" onKeyDown={keys}>
          <div className="relative overflow-hidden rounded-lg border bg-black hair" tabIndex={0} aria-label="CT slice viewer. Use arrow keys or the slider to scroll, click to mark the nodule."
            onWheel={(e) => setK((v) => Math.max(0, Math.min(meta.slices - 1, v + (e.deltaY > 0 ? 1 : -1))))}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img ref={imgRef} src={url} alt={`Axial CT slice ${k + 1} of ${meta.slices}`} className="block h-auto w-full cursor-crosshair select-none" draggable={false} onClick={onClick} />
            {pt && pt.z === k && <span className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2" style={{ left: `${(pt.x / meta.width) * 100}%`, top: `${(pt.y / meta.height) * 100}%` }}><Crosshair size={26} color="#ff5c8a" /></span>}
            <span className="mono absolute left-2 top-2 rounded bg-black/60 px-1.5 py-0.5 text-[10px] text-white">{k + 1}/{meta.slices}</span>
          </div>
          <div className="flex items-center gap-3">
            <input type="range" min={0} max={meta.slices - 1} value={k} onChange={(e) => setK(parseInt(e.target.value))} className="grow" aria-label="Slice" />
            <button className="chip" onClick={() => setLung(!lung)}>{lung ? "Lung window" : "Soft-tissue window"}</button>
          </div>
          <p className="text-[11px]" style={{ color: "var(--muted)" }}>{meta.width}×{meta.height}×{meta.slices} · {meta.spacing_mm.map((s) => s.toFixed(2)).join(" × ")} mm · scan is held in memory for 25 minutes, never stored.</p>
          <div className="flex gap-2">
            <button className="btn grow" disabled={!pt || phase === "scoring"} onClick={score}>{phase === "scoring" ? <><Loader2 size={16} className="animate-spin" />Scoring…</> : pt ? `Score nodule at slice ${pt.z + 1}` : "Click a nodule to select it"}</button>
            <button className="btn ghost" onClick={() => { setMeta(null); setFile(null); setPt(null); setRes(null); setPhase("idle"); }}>New scan</button>
          </div>
        </div>
      )}

      {res && (() => {
        const d = DEC[res.decision];
        return (
          <div className="mt-6 space-y-4">
            {res.note && <p className="rounded-lg p-3 text-sm" style={{ background: "var(--warn-soft)", color: "var(--warn)" }}>{res.note}</p>}
            <div className="rounded-xl border p-4 hair">
              <div className="flex flex-wrap items-center justify-between gap-2"><span className="text-sm font-semibold">Nodule suspicion</span><span className={`chip ${d.cls}`}><d.Icon size={12} />{d.t}</span></div>
              <div className="relative mt-3 h-2 rounded-full" style={{ background: "var(--bg-2)" }}>
                <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${res.probability * 100}%`, background: "var(--heme)" }} />
                <div className="absolute -top-1 h-4 w-px" style={{ left: `${res.conformal_q * 100}%`, background: "var(--muted)" }} />
                <div className="absolute -top-1 h-4 w-px" style={{ left: `${(1 - res.conformal_q) * 100}%`, background: "var(--muted)" }} />
              </div>
              <p className="mt-2 text-xs" style={{ color: "var(--muted)" }}>Estimated chance this nodule looks suspicious: {pct(res.probability)}. {agreement(res.spread)}</p>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {["Axial", "Coronal", "Sagittal"].map((n, i) => (
                <figure key={n} className="overflow-hidden rounded-lg border hair">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={`data:image/png;base64,${res.previews[i]}`} alt={`${n} view of the analysed 64 mm region`} className="aspect-square w-full" />
                  <figcaption className="mono px-1.5 py-1 text-[10px]" style={{ color: "var(--muted)" }}>{n}</figcaption></figure>))}
            </div>
            <p className="text-[11px] leading-snug" style={{ color: "var(--muted)" }}>
              This is how suspicious the nodule looks to a model trained on radiologists&rsquo; ratings. It is not a diagnosis and is not a pathology result.
              {res.validation.auroc != null && <> Reliability of this check: {reliability(res.validation.auroc).label}. Nodule size on its own is also a strong signal, so read the score together with the size.</>}
              &ldquo;Abstains&rdquo; means the evidence is not strong enough to call it either way.</p>
          </div>
        );
      })()}
    </section>
  );
}
