"""MAD-REC backend (research use only). FastAPI service deployed as a Hugging Face Docker Space.

No login and no persistent patient data: requests are processed in memory; nothing is written to disk.
Every response that contains a therapy option carries label provenance and the research-use disclaimer.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict, deque
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from therapy.engine import DISCLAIMER, TherapyEngine
from therapy.normalize import Finding

ORIGINS = [o for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o]
ORGANS = ("LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC")
OrganT = Literal["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"]
ASSAYS = ("NGS_DNA", "NGS_RNA", "PCR", "FISH", "IHC", "MSI_PCR", "GERMLINE", "PSMA_PET", "MODEL", "UNKNOWN")

app = FastAPI(title="MAD-REC API", version="0.1.0", docs_url="/docs", redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_origin_regex=os.environ.get("ALLOWED_ORIGIN_REGEX"),
                   allow_methods=["GET", "POST"], allow_headers=["*"], max_age=600)
engine = TherapyEngine()

# ---- tiny in-memory rate limiter (per client IP): protects the free CPU Space from abuse
_HITS: dict[str, deque] = defaultdict(deque)
RATE, WINDOW = int(os.environ.get("RATE_LIMIT", "60")), 60.0


@app.middleware("http")
async def guard(request: Request, call_next):
    ip = (request.headers.get("x-forwarded-for", request.client.host if request.client else "?")).split(",")[0].strip()
    now = time.time()
    q = _HITS[ip]
    while q and now - q[0] > WINDOW:
        q.popleft()
    if request.url.path.startswith("/api") and len(q) >= RATE:
        return JSONResponse({"detail": "Rate limit exceeded. Please retry shortly."}, status_code=429,
                            headers={"Retry-After": "30"})
    q.append(now)
    if len(_HITS) > 5000:
        _HITS.clear()
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


class FindingIn(BaseModel):
    gene: str = Field(min_length=1, max_length=12, pattern=r"^[A-Za-z0-9\-]+$")
    alteration: str = Field(min_length=1, max_length=80)
    assay: Literal[ASSAYS] = "UNKNOWN"  # type: ignore[valid-type]
    source: Literal["reported", "model"] = "reported"

    @field_validator("alteration")
    @classmethod
    def clean(cls, v: str) -> str:
        return " ".join(v.split())


class TherapyRequest(BaseModel):
    organ: OrganT
    findings: list[FindingIn] = Field(default_factory=list, max_length=40)
    tested_genes: list[str] = Field(default_factory=list, max_length=60)
    stage: str | None = Field(default=None, max_length=16)


@app.get("/health")
def health():
    return {"status": "ok", "kb": {k: engine.meta.get(k) for k in ("built_at", "approvals_verified", "civic_rows_kept")}}


@app.get("/api/kb")
def kb_info():
    rows = engine.db.execute("SELECT id, brand, drug, organ, approval_type, label_date, alterations, requires FROM approval ORDER BY organ, drug").fetchall()
    return {"meta": engine.meta, "approvals": [{**dict(r), "alterations": json.loads(r["alterations"] or "[]"), "requires": json.loads(r["requires"] or "[]")} for r in rows], "disclaimer": DISCLAIMER}


@app.post("/api/therapy")
def therapy(req: TherapyRequest):
    findings = [Finding(f.gene.upper(), f.alteration, f.assay, f.source) for f in req.findings]
    rep = engine.recommend(req.organ, findings, {g.upper() for g in req.tested_genes}).to_dict()
    payload = json.dumps(req.model_dump(), sort_keys=True)
    rep["audit"] = {"input_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                    "kb_built_at": engine.meta.get("built_at"), "engine": "mad-rec-therapy-0.1.0"}
    return rep


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    return JSONResponse({"detail": "Internal error. No patient data was stored."}, status_code=500)


# ---------------------------------------------------------------- slide analysis (async jobs, in memory only)
import queue
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import File, Form, UploadFile

from .wsi import IMAGE_EXT, SLIDE_EXT, SlideError


class _Unavailable:
    ready, heads, metrics, state = False, {}, {}, "unavailable"

    def __init__(self, error: str):
        self.error = error

    def analyze(self, *a, **k):
        raise SlideError(self.error)


def get_engine():
    """Load the slide engine lazily so the API still starts (and CI runs) without torch installed."""
    try:
        from .slide_engine import get_engine as _ge
        return _ge()
    except Exception as e:
        return _Unavailable(f"Slide analysis is unavailable on this server ({type(e).__name__}).")

MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "400")) * 1024 * 1024
JOBS: dict[str, dict] = {}
JOBQ: "queue.Queue[str]" = queue.Queue(maxsize=3)
JOB_TTL = 1800.0


def _worker():
    while True:
        jid = JOBQ.get()
        job = JOBS.get(jid)
        if not job:
            continue
        eng = get_engine()          # fetched per job: never cache an engine that was unavailable at import time
        job["status"] = "running"

        def progress(stage: str, frac: float):
            job["stage"], job["progress"] = stage, round(frac, 3)
        try:
            job["result"] = eng.analyze(job["path"], job["organ"], job["mpp"], progress)
            job["status"], job["progress"] = "done", 1.0
        except SlideError as e:
            job["status"], job["error"] = "error", str(e)
        except Exception:
            import traceback
            traceback.print_exc()   # server-side log only; the user sees a generic message and no data is stored
            job["status"], job["error"] = "error", "The slide could not be analysed. No data was stored."
        finally:
            try:
                Path(job["path"]).unlink(missing_ok=True)
            except OSError:
                pass
            job["finished"] = time.time()


threading.Thread(target=_worker, daemon=True).start()


def _gc():
    now = time.time()
    for k in [k for k, v in JOBS.items() if v.get("finished") and now - v["finished"] > JOB_TTL]:
        JOBS.pop(k, None)


@app.get("/api/models")
def models_info():
    eng = get_engine()
    return {"ready": eng.ready, "state": eng.state, "error": eng.error, "organs": sorted(eng.heads) if eng.ready else [],
            "serving_encoder": getattr(eng, "key", None), "metrics": getattr(eng, "metrics", {}), "extras": getattr(eng, "extras", {}), "diagnosis": getattr(eng, "dx_all", {}), "tile_budget": int(os.environ.get("TILE_BUDGET", "192")),
            "max_upload_mb": MAX_UPLOAD // (1024 * 1024),
            "formats": sorted(SLIDE_EXT | IMAGE_EXT)}


# ---------------------------------------------------------------- expression (RNA-seq) analysis
MAX_OMICS_UPLOAD = int(os.environ.get("MAX_OMICS_UPLOAD_MB", "40")) * 1024 * 1024


@app.post("/api/omics")
async def omics_analyze(organ: OrganT = Form(...), file: UploadFile = File(...), wsi_json: str | None = Form(default=None)):
    """Score a bulk-tumour expression table (TPM, HGNC symbols). Optional `wsi_json` = {label: probability} from the slide result of the same
    patient: the WSI + expression stacker is then applied. Processed in memory; nothing is stored."""
    from . import omics as om
    eng = get_engine()
    oe = om.get_omics(getattr(eng, "key", None) or "hb")
    if not oe.ready:
        raise HTTPException(503, "The expression models are not available on this server yet.")
    raw = await file.read(MAX_OMICS_UPLOAD + 1)
    if len(raw) > MAX_OMICS_UPLOAD:
        raise HTTPException(413, f"File too large. The limit is {MAX_OMICS_UPLOAD // (1024 * 1024)} MB.")
    wsi = None
    if wsi_json:
        try:
            wsi = {str(k): float(v) for k, v in json.loads(wsi_json).items() if 0.0 <= float(v) <= 1.0}
        except Exception:
            raise HTTPException(422, "wsi_json must be a JSON object mapping label to a probability.")
    try:
        return oe.predict(organ, om.parse_table(raw), wsi)
    except om.OmicsError as e:
        raise HTTPException(422, str(e))


@app.post("/api/slide")
async def slide_upload(organ: OrganT = Form(...), mpp: float | None = Form(default=None),
                       file: UploadFile = File(...)):
    _gc()
    eng = get_engine()
    if not eng.ready:
        raise HTTPException(503, eng.error or "The analysis models are still loading. Please retry in a minute.")
    if mpp is not None and not (0.05 <= mpp <= 2.0):
        raise HTTPException(422, "Resolution must be between 0.05 and 2.0 micrometres per pixel.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SLIDE_EXT | IMAGE_EXT:
        raise HTTPException(415, "Unsupported file type. Use .svs, .tif/.tiff, .ndpi, .scn, .mrxs, .dcm, or a PNG/JPEG region.")
    if JOBQ.full():
        raise HTTPException(429, "The analysis queue is full. Please try again in a few minutes.")
    fd, path = tempfile.mkstemp(suffix=ext, prefix="madrec_")
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(4 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, f"File too large. The limit is {MAX_UPLOAD // (1024 * 1024)} MB; crop a region of interest instead.")
                out.write(chunk)
    except HTTPException:
        Path(path).unlink(missing_ok=True)
        raise
    jid = uuid.uuid4().hex
    JOBS[jid] = {"status": "queued", "stage": "queued", "progress": 0.0, "organ": organ, "mpp": mpp, "path": path,
                 "created": time.time(), "size_mb": round(size / 1e6, 1)}
    JOBQ.put_nowait(jid)
    return {"job_id": jid, "queue_position": JOBQ.qsize()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    j = JOBS.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown or expired job.")
    out = {k: j.get(k) for k in ("status", "stage", "progress", "error", "size_mb")}
    if j["status"] == "done":
        out["result"] = j["result"]
    return out


# ---------------------------------------------------------------- CT nodule scoring (in-memory sessions)
from fastapi import Response

from . import ct as ctmod


class _CtUnavailable:
    ready, metrics, state = False, {}, "unavailable"

    def __init__(self, error: str):
        self.error = error


def get_ct():
    try:
        from .ct_engine import get_ct_engine
        return get_ct_engine()
    except Exception as e:
        return _CtUnavailable(f"CT scoring is unavailable on this server ({type(e).__name__}).")


MAX_CT_UPLOAD = int(os.environ.get("MAX_CT_UPLOAD_MB", "300")) * 1024 * 1024


@app.get("/api/ct/info")
def ct_info():
    e = get_ct()
    return {"ready": e.ready, "state": e.state, "error": e.error, "metrics": e.metrics, "max_upload_mb": MAX_CT_UPLOAD // (1024 * 1024),
            "formats": [".zip (DICOM series)", ".nii", ".nii.gz"]}


@app.post("/api/ct")
async def ct_upload(file: UploadFile = File(...)):
    if not get_ct().ready:
        raise HTTPException(503, get_ct().error or "The CT model is still loading. Please retry in a minute.")
    buf = bytearray()
    while chunk := await file.read(4 << 20):
        buf += chunk
        if len(buf) > MAX_CT_UPLOAD:
            raise HTTPException(413, f"File too large. The limit is {MAX_CT_UPLOAD // (1024 * 1024)} MB.")
    try:
        cid, meta = await _run_blocking(ctmod.load_upload, bytes(buf), file.filename or "")
    except ctmod.CtError as e:
        raise HTTPException(422, str(e))
    except Exception:
        raise HTTPException(422, "The CT could not be read. No data was stored.")
    return {"ct_id": cid, **meta}


async def _run_blocking(fn, *a):
    import anyio
    return await anyio.to_thread.run_sync(fn, *a)


@app.get("/api/ct/{ct_id}/slice/{k}")
def ct_slice(ct_id: str, k: int, level: float = -600, width: float = 1500):
    try:
        return Response(ctmod.slice_png(ct_id, k, max(-1500, min(level, 1500)), max(100, min(width, 4000))), media_type="image/png",
                        headers={"Cache-Control": "private, max-age=300"})
    except ctmod.CtError as e:
        raise HTTPException(404, str(e))


class CtScoreReq(BaseModel):
    x: int = Field(ge=0, le=2048)
    y: int = Field(ge=0, le=2048)
    z: int = Field(ge=0, le=2048)


@app.post("/api/ct/{ct_id}/score")
async def ct_score(ct_id: str, req: CtScoreReq):
    eng = get_ct()
    if not eng.ready:
        raise HTTPException(503, eng.error or "The CT model is still loading.")
    try:
        crop = await _run_blocking(ctmod.crop_at, ct_id, req.x, req.y, req.z)
    except ctmod.CtError as e:
        raise HTTPException(422, str(e))
    note = ctmod.region_note(float(crop.mean()))
    res = await _run_blocking(eng.score, crop)
    m = eng.metrics.get("cnn", {})
    res.update({"previews": ctmod.crop_preview(crop), "note": note, "label": "radiologist-rated suspicion of malignancy (not pathology)",
                "validation": {"auroc": m.get("auroc"), "auroc_ci95": m.get("auroc_ci95"), "n": eng.metrics.get("n_nodules"),
                               "diameter_baseline_auroc": eng.metrics.get("diameter_only_baseline", {}).get("auroc")}})
    return res


# ---------------------------------------------------------------- reference cases (real held-out slides, served from the model repo)
@app.get("/api/cases")
def cases_index():
    eng = get_engine()
    return {"cases": getattr(eng, "cases_index", [])}


@app.get("/api/cases/{case_id}")
def case_detail(case_id: str):
    import re
    if not re.fullmatch(r"[A-Za-z0-9\-]{3,60}", case_id):
        raise HTTPException(404, "Unknown case.")
    eng = get_engine()
    c = eng.get_case(case_id) if hasattr(eng, "get_case") else None
    if not c:
        raise HTTPException(404, "Unknown case.")
    return c
