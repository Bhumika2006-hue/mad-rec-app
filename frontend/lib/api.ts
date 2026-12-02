import type { FindingIn, JobStatus, KbInfo, ModelsInfo, OmicsResult, Organ, TherapyReport } from "./types";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "https://bhumika-tewari-282006-mad-rec-api.hf.space";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(path: string, init?: RequestInit, timeoutMs = 45000): Promise<T> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(`${API}${path}`, { ...init, signal: ctl.signal, headers: { "content-type": "application/json", ...(init?.headers ?? {}) } });
    if (!r.ok) {
      let detail = "";
      try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* ignore */ }
      if (r.status === 429) throw new ApiError(429, "Too many requests. Please wait a moment and try again.");
      if (r.status === 422) throw new ApiError(422, "Some inputs were not valid. " + detail.slice(0, 200));
      throw new ApiError(r.status, detail || `Request failed (${r.status})`);
    }
    return (await r.json()) as T;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if ((e as Error).name === "AbortError") throw new ApiError(0, "The service is waking up or busy. Please try again in a few seconds.");
    throw new ApiError(0, "Could not reach the analysis service. Check your connection and try again.");
  } finally { clearTimeout(t); }
}

export const getKb = () => call<KbInfo>("/api/kb");
export const getTherapy = (organ: Organ, findings: FindingIn[], testedGenes: string[]) =>
  call<TherapyReport>("/api/therapy", { method: "POST", body: JSON.stringify({ organ, findings, tested_genes: testedGenes }) });

export const getModels = () => call<ModelsInfo>("/api/models");
export const getJob = (id: string) => call<JobStatus>(`/api/jobs/${id}`);

/** Upload with real progress (fetch cannot report upload progress, XHR can). */
export function uploadSlide(file: File, organ: Organ, mpp: number | null, onProgress: (f: number) => void): Promise<{ job_id: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const fd = new FormData();
    fd.append("organ", organ); if (mpp) fd.append("mpp", String(mpp)); fd.append("file", file);
    xhr.open("POST", `${API}/api/slide`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onerror = () => reject(new ApiError(0, "Upload failed. Check your connection, or try a smaller region of the slide."));
    xhr.ontimeout = () => reject(new ApiError(0, "Upload timed out."));
    xhr.onload = () => {
      let body: { detail?: unknown; job_id?: string } = {};
      try { body = JSON.parse(xhr.responseText); } catch { /* non-JSON proxy error */ }
      if (xhr.status === 200 && body.job_id) return resolve({ job_id: body.job_id });
      const d = typeof body.detail === "string" ? body.detail : xhr.status === 413 ? "File too large for the server. Crop a region of interest instead." : `Upload failed (${xhr.status}).`;
      reject(new ApiError(xhr.status, d));
    };
    xhr.send(fd);
  });
}

/** Expression (RNA-seq) table -> calibrated biomarker estimates; optional slide probabilities enable the WSI + expression fusion. */
export async function analyzeOmics(file: File, organ: Organ, wsi?: Record<string, number>): Promise<OmicsResult> {
  const fd = new FormData();
  fd.append("organ", organ); fd.append("file", file);
  if (wsi && Object.keys(wsi).length) fd.append("wsi_json", JSON.stringify(wsi));
  const ctl = new AbortController(); const t = setTimeout(() => ctl.abort(), 120000);
  try {
    const r = await fetch(`${API}/api/omics`, { method: "POST", body: fd, signal: ctl.signal });
    if (!r.ok) {
      let detail = ""; try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* ignore */ }
      throw new ApiError(r.status, detail || (r.status === 413 ? "File too large." : `Request failed (${r.status})`));
    }
    return (await r.json()) as OmicsResult;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    throw new ApiError(0, (e as Error).name === "AbortError" ? "The service is busy. Please try again." : "Could not reach the analysis service.");
  } finally { clearTimeout(t); }
}
