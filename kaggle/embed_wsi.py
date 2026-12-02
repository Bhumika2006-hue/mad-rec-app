# MAD-REC whole-slide embedding kernel (runs on Kaggle, 2x T4).
#
# For each assigned TCGA slide: stream from the open GDC API -> tissue mask -> tile at 0.5 um/px (224 px)
# -> frozen H-optimus-0 (research encoder) + Hibou-B (CPU-serving encoder) embeddings -> delete slide.
# Artifacts and logs are pushed to a private Hugging Face dataset; nothing is read back via kernel output.
#
# The CONFIG line below is replaced by kaggle/make_kernels.py for each shard.
CONFIG = {"shard": 0, "nshards": 1, "cohorts": ["TCGA-LUAD"], "tile_cap": 1500, "bench_n": 0,
          "hf_repo": "bhumika-tewari-282006/mad-rec-wsi-embeddings", "run_name": "dev", "max_hours": 10.5,
          "emb_dir": "emb", "idc_manifest": [], "reverse": False, "caps": {}}  # CONFIG

import hashlib, io, json, os, queue, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openslide-python", "openslide-bin",
                "huggingface_hub", "scikit-image", "idc-index"], check=False)

import numpy as np
import requests
import torch
from huggingface_hub import HfApi, hf_hub_download, login

T0 = time.time()


def find_token() -> str:
    if os.environ.get("HF_TOKEN"):  # Colab / local runs: token lives only in the process environment
        return os.environ["HF_TOKEN"].strip()
    import glob
    hits = glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)
    print("input tree:", [str(p) for p in Path("/kaggle/input").glob("*")][:10], "token hits:", hits, flush=True)
    if not hits:
        raise FileNotFoundError("hf_token.txt not found under /kaggle/input")
    return Path(hits[0]).read_text().strip()


TOKEN = find_token()
login(token=TOKEN, add_to_git_credential=False)
api = HfApi(token=TOKEN)
REPO, RUN = CONFIG["hf_repo"], CONFIG["run_name"]
WORK = Path("/tmp/work"); WORK.mkdir(exist_ok=True)
OUT = WORK / "emb"; OUT.mkdir(exist_ok=True)
LOG = WORK / f"{RUN}.log"
GDC = "https://api.gdc.cancer.gov"


def log(*a):
    line = f"[{time.time()-T0:8.0f}s] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def push(final=False):
    try:
        if any(OUT.glob("*.npz")):
            api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(OUT), path_in_repo=CONFIG["emb_dir"],
                              commit_message=f"{RUN}: embeddings")
        api.upload_file(path_or_fileobj=str(LOG), path_in_repo=f"logs/{RUN}.log", repo_id=REPO, repo_type="dataset",
                        commit_message=f"{RUN}: log")
        for p in OUT.glob("*.npz"):
            p.unlink()
    except Exception as e:  # keep files for the next push attempt
        log("push failed, will retry:", repr(e)[:200])


api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
log("start", json.dumps(CONFIG), "gpus", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch", torch.__version__)
push()  # early marker so progress is visible in the private HF log
import atexit, traceback


def _crash(exc_type, exc, tb):
    log("CRASH", "".join(traceback.format_exception(exc_type, exc, tb))[-1800:])
    push()
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _crash


# ---------------------------------------------------------------- slide list (GDC, open access, one DX slide per patient)
def list_slides():
    out = []
    for proj in CONFIG["cohorts"]:
        flt = {"op": "and", "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [proj]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
            {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}}]}
        r = requests.post(f"{GDC}/files", json={"filters": flt, "size": 2000,
                          "fields": "file_id,file_name,file_size,cases.submitter_id"}, timeout=120).json()["data"]["hits"]
        by_patient = {}
        for h in sorted(r, key=lambda h: h["file_name"]):
            by_patient.setdefault(h["cases"][0]["submitter_id"], h)  # DX1 sorts first
        items = sorted(by_patient.items())
        cap = (CONFIG.get("caps") or {}).get(proj)
        if cap and len(items) > cap:          # fixed, reproducible subsample: lowest md5(patient) first
            items = sorted(sorted(items, key=lambda kv: hashlib.md5(kv[0].encode()).hexdigest())[:cap])
        out += [{"project": proj, "patient": p, "file_id": h["file_id"], "size": h["file_size"]} for p, h in items]
    return out


if CONFIG["idc_manifest"]:   # external cohort: DICOM slide microscopy from the NCI Imaging Data Commons
    slides = [{"project": "CPTAC-LUAD", "patient": m["patient"], "file_id": m["series_uid"], "size": m["size_mb"] * 1e6, "idc": True}
              for m in sorted(CONFIG["idc_manifest"], key=lambda m: m["patient"])]
else:
    slides = list_slides()
slides = [s for i, s in enumerate(slides) if i % CONFIG["nshards"] == CONFIG["shard"]]
if CONFIG["bench_n"]:
    slides = slides[: CONFIG["bench_n"]]
done = set()
try:
    for f in api.list_repo_files(REPO, repo_type="dataset"):
        if f.startswith(CONFIG["emb_dir"] + "/") and f.endswith(".npz"):
            done.add(f.split("__")[-1][:-4])
except Exception as e:
    log("could not list existing files", repr(e)[:100])
todo = [s for s in slides if s["file_id"] not in done]
if CONFIG.get("reverse"):
    todo = todo[::-1]      # cooperative worker: start from the far end of the list
log(f"shard slides={len(slides)} already_done={len(slides)-len(todo)} todo={len(todo)}")

# ---------------------------------------------------------------- models
import timm
from safetensors.torch import load_file
from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel


def load_hibou(repo="histai/hibou-b"):
    """Load Hibou-B into transformers' native DINOv2-with-registers class (no remote code, which breaks on
    recent transformers). The checkpoint uses classic DINOv2 tensor names; they are renamed 1:1 and the fused
    SwiGLU input projection is split into gate/up. A key mismatch after the remap is a hard error."""
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    c = Dinov2WithRegistersConfig(
        hidden_size=cfg["hidden_size"], num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
        mlp_ratio=cfg["mlp_ratio"], layerscale_value=cfg["layerscale_value"], use_swiglu_ffn=cfg["use_swiglu_ffn"],
        num_register_tokens=cfg["num_register_tokens"], patch_size=cfg["patch_size"], image_size=cfg["image_size"],
        qkv_bias=cfg["qkv_bias"], layer_norm_eps=cfg["layer_norm_eps"], drop_path_rate=0.0, hidden_act=cfg["hidden_act"])
    m = Dinov2WithRegistersModel(c)
    sd = load_file(hf_hub_download(repo, "model.safetensors"))
    new = {}
    for k, v in sd.items():
        k = k.removeprefix("dinov2.")
        k = (k.replace("attention.attention.query", "attention.q_proj").replace("attention.attention.key", "attention.k_proj")
              .replace("attention.attention.value", "attention.v_proj").replace("attention.output.dense", "attention.o_proj")
              .replace("mlp.weights_out", "mlp.down_proj"))
        if ".mlp.weights_in." in k:
            gate, up = v.chunk(2, dim=0)  # HF SwiGLU: silu(x1) * x2 with [x1, x2] = weights_in(x).chunk(2)
            new[k.replace("weights_in", "gate_proj")], new[k.replace("weights_in", "up_proj")] = gate.contiguous(), up.contiguous()
        else:
            new[k] = v
    res = m.load_state_dict(new, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"Hibou key mismatch: missing={res.missing_keys[:5]} unexpected={res.unexpected_keys[:5]}")
    pre = json.load(open(hf_hub_download(repo, "preprocessor_config.json")))
    return m, pre["image_mean"], pre["image_std"]

dev = "cuda"
h0 = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5, dynamic_img_size=False)
h0 = torch.nn.DataParallel(h0.to(dev).eval()) if torch.cuda.device_count() > 1 else h0.to(dev).eval()
hb, hb_mean, hb_std = load_hibou()
hb = hb.to(dev).eval()
M0 = torch.tensor([0.707223, 0.578729, 0.703617], device=dev).view(1, 3, 1, 1)
S0 = torch.tensor([0.211883, 0.230117, 0.177517], device=dev).view(1, 3, 1, 1)
MB = torch.tensor(hb_mean, device=dev).view(1, 3, 1, 1)
SB = torch.tensor(hb_std, device=dev).view(1, 3, 1, 1)
log("hibou-b loaded natively; mean/std", hb_mean, hb_std)
log("models loaded; vram used GB", [round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())])


@torch.no_grad()
def embed(batch_u8: np.ndarray):
    x = torch.from_numpy(batch_u8).to(dev).permute(0, 3, 1, 2).float() / 255.0
    with torch.autocast("cuda", dtype=torch.float16):
        a = h0((x - M0) / S0)
        b = hb(pixel_values=(x - MB) / SB).pooler_output
    return a.float().cpu().numpy().astype(np.float16), b.float().cpu().numpy().astype(np.float16)


# ---------------------------------------------------------------- slide handling
import openslide
from PIL import Image
from skimage.filters import threshold_otsu

TILE, TARGET_MPP = 224, 0.5


def download_idc(s):
    import shutil
    from idc_index import IDCClient
    d = WORK / ("idc_" + s["patient"])
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for attempt in range(4):
        try:
            IDCClient().download_from_selection(seriesInstanceUID=[s["file_id"]], downloadDir=str(d), quiet=True, show_progress_bar=False)
            files = sorted(d.rglob("*.dcm"), key=lambda f: f.stat().st_size)
            if files:
                s["_dir"] = str(d)
                return files[-1]            # OpenSlide opens the series from its largest (base-level) instance
        except Exception as e:
            log("idc download retry", s["patient"], attempt, repr(e)[:100])
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("idc download failed")


def download(s):
    if s.get("idc"):
        return download_idc(s)
    p = WORK / f"{s['file_id']}.svs"
    for attempt in range(5):
        try:
            with requests.get(f"{GDC}/data/{s['file_id']}", stream=True, timeout=120) as r:
                r.raise_for_status()
                with p.open("wb") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
            if p.stat().st_size > 0.95 * s["size"]:
                return p
        except Exception as e:
            log("download retry", s["file_id"][:8], attempt, repr(e)[:80])
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("download failed")


def tissue_tiles(slide):
    mpp0 = float(slide.properties.get("openslide.mpp-x") or (0.25 if slide.properties.get("openslide.objective-power") == "40" else 0.5))
    lvl = slide.get_best_level_for_downsample(max(1.0, TARGET_MPP / mpp0))
    ds = slide.level_downsamples[lvl]
    mpp_l = mpp0 * ds
    read_px = int(round(TILE * TARGET_MPP / mpp_l))  # pixels to read at level lvl for a 0.5 um/px 224 tile
    # tissue mask from a ~1500px thumbnail
    th = slide.get_thumbnail((1500, 1500)).convert("RGB")
    hsv = np.asarray(th.convert("HSV"))[..., 1].astype(np.uint8)
    thr = threshold_otsu(hsv)
    mask = hsv > max(thr, 20)
    sx = slide.dimensions[0] / th.size[0]; sy = slide.dimensions[1] / th.size[1]
    step0 = read_px * ds  # tile size in level-0 pixels
    coords = []
    for y0 in range(0, slide.dimensions[1] - int(step0), int(step0)):
        for x0 in range(0, slide.dimensions[0] - int(step0), int(step0)):
            tx0, ty0 = int(x0 / sx), int(y0 / sy); tx1, ty1 = max(tx0 + 1, int((x0 + step0) / sx)), max(ty0 + 1, int((y0 + step0) / sy))
            if mask[ty0:ty1, tx0:tx1].mean() >= 0.6:
                coords.append((x0, y0))
    return coords, lvl, read_px, mpp0, th, step0


def read_tile(slide, xy, lvl, read_px):
    im = slide.read_region(xy, lvl, (read_px, read_px)).convert("RGB")
    if read_px != TILE:
        im = im.resize((TILE, TILE), Image.BILINEAR)
    return np.asarray(im)


def process(s, path):
    t = {}
    t0 = time.time()
    slide = openslide.OpenSlide(str(path))
    coords, lvl, read_px, mpp0, th, step0 = tissue_tiles(slide)
    tb = io.BytesIO(); th.save(tb, format="JPEG", quality=82); thumb = np.frombuffer(tb.getvalue(), dtype=np.uint8)
    dims = list(slide.dimensions)
    n_all = len(coords)
    if n_all == 0:
        raise RuntimeError("no tissue")
    if n_all > CONFIG["tile_cap"]:
        rng = random.Random(int(hashlib.md5(s["file_id"].encode()).hexdigest()[:8], 16))
        coords = sorted(rng.sample(coords, CONFIG["tile_cap"]))
    t["mask"] = time.time() - t0
    A, B, tt, te = [], [], 0.0, 0.0
    pool = ThreadPoolExecutor(6)
    BS = 96
    for i in range(0, len(coords), BS):
        t1 = time.time()
        batch = np.stack(list(pool.map(lambda c: read_tile(slide, c, lvl, read_px), coords[i:i + BS])))
        tt += time.time() - t1
        t2 = time.time()
        a, b = embed(batch)
        te += time.time() - t2
        A.append(a); B.append(b)
    pool.shutdown()
    slide.close()
    np.savez(OUT / f"{s['patient']}__{s['file_id']}.npz", h0=np.concatenate(A), hb=np.concatenate(B),
             xy=np.array(coords, dtype=np.int32), thumb=thumb, meta=json.dumps({"mpp0": mpp0, "dims": dims, "thumb_size": list(th.size), "tile_l0": float(step0), "level": lvl, "read_px": read_px,
                                                                   "n_tissue_tiles": n_all, "n_used": len(coords),
                                                                   "file_id": s["file_id"], "patient": s["patient"], "project": s["project"]}))
    t.update(tile=tt, embed=te, n_tiles=len(coords), n_all=n_all)
    return t


# prefetch next slide download while the GPU works on the current one
q: "queue.Queue" = queue.Queue(maxsize=2)


_last_refresh = [time.time()]


def refresh_done():
    """Cooperative workers: pick up slides other workers have uploaded since start (checked every 5 min)."""
    if time.time() - _last_refresh[0] < 300:
        return
    _last_refresh[0] = time.time()
    try:
        for f in api.list_repo_files(REPO, repo_type="dataset"):
            if f.startswith(CONFIG["emb_dir"] + "/") and f.endswith(".npz"):
                done.add(f.split("__")[-1][:-4])
    except Exception as e:
        log("done-refresh failed", repr(e)[:80])


def producer():
    for s in todo:
        refresh_done()
        if s["file_id"] in done:
            continue
        try:
            t0 = time.time()
            p = download(s)
            q.put((s, p, time.time() - t0))
        except Exception as e:
            q.put((s, None, repr(e)[:100]))
    q.put(None)


threading.Thread(target=producer, daemon=True).start()
n_ok = n_fail = since_push = 0
while True:
    if time.time() - T0 > CONFIG["max_hours"] * 3600:
        log("time budget reached; stopping cleanly")
        break
    item = q.get()
    if item is None:
        break
    s, p, dl = item
    if p is None:
        n_fail += 1; log("FAILED download", s["file_id"], dl); continue
    try:
        t = process(s, p)
        n_ok += 1; since_push += 1
        log(f"ok {s['patient']} dl={dl:.0f}s mask={t['mask']:.0f}s tile={t['tile']:.0f}s embed={t['embed']:.0f}s tiles={t['n_tiles']}/{t['n_all']} size={p.stat().st_size/1e6:.0f}MB")
    except Exception as e:
        n_fail += 1; log("FAILED process", s["patient"], repr(e)[:150])
    finally:
        p.unlink(missing_ok=True)
        if s.get("_dir"):
            import shutil
            shutil.rmtree(s["_dir"], ignore_errors=True)
    if since_push >= (5 if CONFIG["bench_n"] else 25):
        push(); since_push = 0
push(final=True)
log(f"done ok={n_ok} failed={n_fail} total_s={time.time()-T0:.0f}")
push(final=True)
