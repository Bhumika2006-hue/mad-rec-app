"""Builds the unattended cloud pipeline ("auto chain") that finishes MAD-REC without any local terminal.

Situation when this was written (2026-11-17): the weekly 30 h Kaggle GPU quota of all four accounts is spent (resets Saturday 05:30 IST = 00:00 UTC), so the plan is
CPU-first now and GPU-heavy work scheduled by self-chaining kernels for Saturday. Credentials only come from private Kaggle datasets in the same account
(madrec-hf-cred = HF token; madrec-kaggle-cred = that account's own Kaggle key, used only to push the next kernel of the same account).

NOW (pushed by hand, CPU, no GPU quota):
  auto-omics            RNA-seq matrices for STAD/UCEC/LUSC + CPTAC-3 pancreas and lung -> HF dataset mad-rec-omics
  cpu-new-<BRCA|PRAD|STAD|UCEC>  autopilot with the mean-pooled logistic head only (--archs meanlr): first usable models + all evaluation stages
  cpu-old               expression heads and 3-modality fusion for LUAD/CRC/PDAC (the existing slide heads stay live)
  cpu-dx                diagnosis heads (tissue of origin, lung adenocarcinoma vs squamous) once the new-tumour embeddings exist (tumour-vs-normal is skipped until its embeddings exist)
  sched-<account> x4    sleep-chain (relaunch themselves every ~10.5 h) until Saturday 2026-11-21 00:25 UTC, then push the account's GPU kernel
SATURDAY (pushed from the cloud; folders stored in the model repo under _automation/):
  gpu-a (account A)          full autopilot (both heads, both encoders) LUAD, CRC, PDAC with the extended labels  -> pushes gpu-post
  gpu-b (bittubhaimbbs)      full autopilot BRCA, PRAD, STAD, UCEC
  gpu-embed-1 / -2           CPTAC-3 tumour/normal/lung-squamous slides (IDC) split in two halves; part 1 also embeds the remaining TCGA slides of the new tumours; relaunch themselves (max 2x)
  gpu-post (CPU)             waits for the others, then multiplicity analysis, leakage audit, autopilot DX (all diagnosis tasks incl. tumour-vs-normal), model card, Space restart
Every stage is idempotent and mirrors its status to _jobs/<name>.json|.log in the model repo; any kernel can be re-pushed by hand from kaggle/_gen/<user>-<name>/.
Usage: HF_TOKEN=... python kaggle/make_auto_chain.py   (writes kaggle/_gen/<user>-<name>/ and uploads the cloud-pushed folders to the model repo)
"""
import json
import os
import re
from pathlib import Path

root = Path(__file__).resolve().parent.parent
GEN = root / "kaggle/_gen"
FILES = ["abmil.py", "train_heads.py", "fusion_eval.py", "eval_external.py", "build_reference_cases.py", "publish_models.py", "autopilot.py", "subgroup_eval.py",
         "variants_eval.py", "train_omics.py", "fusion_multi.py", "train_dx.py", "multiplicity.py", "leakage_audit.py", "omics_fetch.py", "pdac_subtype.py"]
blobs = {f: (root / "pipelines" / f).read_text() for f in FILES}
embed_src = (root / "kaggle/embed_wsi.py").read_text()
dx_manifest = json.loads((root / "data/external/cptac_normal_manifest.json").read_text())
CAPS = {"TCGA-BRCA": 350, "TCGA-UCEC": 350, "TCGA-LUSC": 250}
MODEL_REPO = "bhumika-tewari-282006/mad-rec-biomarker-heads"


def embed_variant(**kw):
    base = {"shard": 0, "nshards": 1, "cohorts": [], "tile_cap": 1500, "bench_n": 0, "hf_repo": "bhumika-tewari-282006/mad-rec-wsi-embeddings", "run_name": "auto",
            "max_hours": 5.0, "emb_dir": "emb", "idc_manifest": [], "reverse": False, "caps": {}}
    base.update(kw)
    return re.sub(r"^CONFIG = \{.*?# CONFIG$", lambda m: "CONFIG = " + repr(base) + "  # CONFIG", embed_src, flags=re.S | re.M)


PRE = r'''
import glob, json, os, shutil, subprocess, sys, time, traceback, collections
from pathlib import Path
T0 = time.time()
NAME = "__NAME__"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "scikit-learn", "pandas", "idc-index", "openslide-python", "openslide-bin", "scikit-image"], check=False)
os.environ["HF_TOKEN"] = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
BLOBS = json.loads(__BLOBS__)
Path("/tmp/mr").mkdir(exist_ok=True)
for n, src in BLOBS.items():
    Path("/tmp/mr", n).write_text(src)
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"]); REPO = "__REPO__"; EMB = "bhumika-tewari-282006/mad-rec-wsi-embeddings"
LOG = Path(f"/tmp/{NAME}.log"); STAT = {"steps": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
py = sys.executable
def log(*x):
    line = "[%6.1f min] " % ((time.time() - T0) / 60) + " ".join(str(i) for i in x); print(line, flush=True); LOG.open("a").write(line + "\n")
def sync():
    try:
        STAT["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        api.upload_file(path_or_fileobj=json.dumps(STAT, indent=1).encode(), path_in_repo=f"_jobs/{NAME}.json", repo_id=REPO, repo_type="model")
        api.upload_file(path_or_fileobj=str(LOG), path_in_repo=f"_jobs/{NAME}.log", repo_id=REPO, repo_type="model")
    except Exception as e:
        print("sync failed", repr(e)[:100], flush=True)
def step(name, cmd):
    log("STEP", name); t = time.time(); tail = collections.deque(maxlen=60)
    try:
        pr = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        last = time.time()
        for line in pr.stdout:
            print(line, end="", flush=True); tail.append(line.rstrip()[:300])
            if time.time() - last > 600:
                log("...", tail[-1][:150]); sync(); last = time.time()
        rc = pr.wait()
    except Exception:
        log(traceback.format_exc()[-300:]); rc = -1
    if rc != 0:
        log("LAST OUTPUT LINES: " + " || ".join(list(tail)[-25:]))
    STAT["steps"][name] = {"ok": rc == 0, "minutes": round((time.time() - t) / 60, 1)}; log("DONE", name, rc); sync()
    return rc == 0
def hf_count(prefix, repo=EMB, repo_type="dataset"):
    try:
        return len([f for f in api.list_repo_files(repo, repo_type=repo_type) if f.startswith(prefix)])
    except Exception:
        return -1
def wait_until(desc, cond, max_h, poll=300):
    t = time.time()
    while time.time() - t < max_h * 3600:
        try:
            if cond():
                log("wait ok:", desc); return True
        except Exception as e:
            log("wait check failed", repr(e)[:100])
        log("waiting for", desc); sync(); time.sleep(poll)
    log("wait timed out:", desc); return False
def push_next(dirname, attempts=30):
    """Download the next kernel's folder from the model repo and push it with the Kaggle API (retry while the GPU-session cap is hit)."""
    from huggingface_hub import snapshot_download
    d = Path("/tmp/next"); shutil.rmtree(d, ignore_errors=True)
    snapshot_download(REPO, repo_type="model", local_dir=str(d), allow_patterns=[f"_automation/{dirname}/*"], token=os.environ["HF_TOKEN"])
    kdir = d / "_automation" / dirname
    cred = glob.glob("/kaggle/input/**/kaggle.json", recursive=True)
    if not cred:
        log("no kaggle credentials dataset mounted: cannot chain", dirname); return False
    cfg = Path("/tmp/kcfg"); cfg.mkdir(exist_ok=True); shutil.copy(cred[0], cfg / "kaggle.json"); (cfg / "kaggle.json").chmod(0o600)
    subprocess.run([py, "-m", "pip", "install", "-q", "kaggle"], check=False)
    for i in range(attempts):
        r = subprocess.run(f"KAGGLE_CONFIG_DIR=/tmp/kcfg kaggle kernels push -p {kdir}", shell=True, capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip().splitlines()[-1:]
        log("push", dirname, "attempt", i, out)
        if r.returncode == 0 and "successfully" in (r.stdout + r.stderr):
            return True
        time.sleep(150)
    return False
'''

RESET_UTC = "2026-11-21 00:25:00"        # Kaggle weekly quota resets Saturday 05:30 IST (= 00:00 UTC); 25 min margin
# Kaggle usernames of the fleet; set KAGGLE_ACCOUNT_A / _C / _D to the real usernames (the second account is bittubhaimbbs)
ACCT_A = os.environ.get("KAGGLE_ACCOUNT_A", "account-a")
ACCT_C = os.environ.get("KAGGLE_ACCOUNT_C", "account-c")
ACCT_D = os.environ.get("KAGGLE_ACCOUNT_D", "account-d")
ACCTS = [ACCT_A, "bittubhaimbbs", ACCT_C, ACCT_D]


def body_omics():
    return r"""
for p in ("TCGA-STAD", "TCGA-UCEC", "TCGA-LUSC"):
    step(f"omics_{p}", f"{py} /tmp/mr/omics_fetch.py --project {p} --out /tmp/om/tcga")
step("omics_cptac_pda", f"{py} /tmp/mr/omics_fetch.py --project CPTAC-3 --site Pancreas --out /tmp/om/pda")
step("omics_cptac_lung", f"{py} /tmp/mr/omics_fetch.py --project CPTAC-3 --site 'Bronchus and lung' --out /tmp/om/lung")
from huggingface_hub import HfApi as _H
a2 = _H(token=os.environ["HF_TOKEN"]); R = "bhumika-tewari-282006/mad-rec-omics"
for sub, dest in (("tcga", "omics"), ("pda", "omics_cptac_pda"), ("lung", "omics_cptac_lung")):
    for f in glob.glob(f"/tmp/om/{sub}/*.npz"):
        a2.upload_file(path_or_fileobj=f, path_in_repo=f"{dest}/{os.path.basename(f)}", repo_id=R, repo_type="dataset"); log("uploaded", dest, os.path.basename(f))
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
"""


OM = '"bhumika-tewari-282006/mad-rec-omics"'


def body_cpu_new(organ):
    return rf"""
wait_until("expression matrix", lambda: hf_count("omics/omics_tcga_{organ.lower()}.npz", {OM}) >= 1, 3.0, 300)
step("{organ}_meanlr_autopilot", f"{{py}} /tmp/mr/autopilot.py --organ {organ} --scripts /tmp/mr --archs meanlr --max-wait-h 7.0")
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
"""


def body_cpu_old():
    return rf"""
wait_until("CPTAC expression matrices", lambda: hf_count("omics_cptac_lung/", {OM}) >= 1 and hf_count("omics_cptac_pda/", {OM}) >= 1, 2.5, 180)
for o in ("LUAD", "CRC", "PDAC"):
    step(f"{{o}}_expression_refresh", f"{{py}} /tmp/mr/autopilot.py --organ {{o}} --scripts /tmp/mr --only omics,fusion3,finish")
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
"""


def body_cpu_dx():
    return r"""
import csv, io
def _ready():
    t = api.hf_hub_download if False else None
    from huggingface_hub import hf_hub_download
    rows = list(csv.DictReader(open(hf_hub_download("bhumika-tewari-282006/mad-rec-cohort-labels", "labels/labels.csv", repo_type="dataset", token=os.environ["HF_TOKEN"]))))
    org = {r["patient"]: r["organ"] for r in rows}
    have = collections.Counter(org.get(f.split("/")[-1].split("__")[0], "?") for f in api.list_repo_files(EMB, repo_type="dataset") if f.startswith("emb/"))
    log("embedded per organ:", dict(have))
    return all(have[o] >= n for o, n in (("BRCA", 330), ("PRAD", 380), ("STAD", 390), ("UCEC", 330), ("LUSC", 240)))
wait_until("new-tumour embeddings", _ready, 9.0, 600)
step("DX_autopilot_cpu", f"{py} /tmp/mr/autopilot.py --organ DX --scripts /tmp/mr --max-wait-h 0.1")
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
"""


def body_sched(target):
    return rf"""
import datetime
T = datetime.datetime.strptime("{RESET_UTC}", "%Y-%m-%d %H:%M:%S")
now = datetime.datetime.utcnow()
log("now (UTC)", now, "| GPU quota reset expected after", T)
if now < T:
    remain = (T - now).total_seconds()
    nap = min(remain, 10.5 * 3600)
    log("sleeping", round(nap / 3600, 2), "h"); sync(); time.sleep(nap)
    if datetime.datetime.utcnow() < T:
        STAT["relaunched"] = push_next("sched-{target[1]}"); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync(); sys.exit(0)
ok = push_next("{target[0]}", attempts=90)
STAT["pushed_{target[0]}"] = ok
if not ok:
    STAT["relaunched"] = push_next("sched-{target[1]}")
STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
"""


def body_gpu_a(nxt="gpu-post"):
    return r"""
for o in ("LUAD", "CRC", "PDAC"):
    step(f"{o}_autopilot", f"{py} /tmp/mr/autopilot.py --organ {o} --scripts /tmp/mr --max-wait-h 0.2")
STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); STAT["pushed_next"] = push_next("__NXT__"); sync()
""".replace("__NXT__", nxt)


def body_gpu_b(nxt=None):
    tail = f'STAT["pushed_next"] = push_next("{nxt}")\n' if nxt else ""
    return r"""
for o in ("BRCA", "PRAD", "STAD", "UCEC"):
    step(f"{o}_autopilot", f"{py} /tmp/mr/autopilot.py --organ {o} --scripts /tmp/mr --max-wait-h 4.5")
STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
""" + tail


def body_gpu_embed(k, name=None):
    name = name or f"gpu-embed-{k}"
    tcga = 'step("embed_tcga_remainder", f"{py} /tmp/mr/embed_tcga_rest.py")\n' if k in (0, 1) else ""
    return rf"""
step("embed_cptac_dx_part{k}", f"{{py}} /tmp/mr/embed_dx.py")
{tcga}need = {{m["patient"] for m in json.loads(Path("/tmp/mr/dx_manifest.json").read_text())}}
have = {{f.split("/")[-1].split("__")[0] for f in api.list_repo_files(EMB, repo_type="dataset") if f.startswith("emb_cptac_dx/")}}
left = len(need - have); STAT["dx_remaining"] = left; log("CPTAC dx slides of this part remaining:", left)
try:
    from huggingface_hub import hf_hub_download
    n = json.load(open(hf_hub_download(REPO, "_automation/{name}_relaunches.json", repo_type="model", token=os.environ["HF_TOKEN"], force_download=True)))["n"]
except Exception:
    n = 0
if left > 3 and n < 2:
    api.upload_file(path_or_fileobj=json.dumps({{"n": n + 1}}).encode(), path_in_repo="_automation/{name}_relaunches.json", repo_id=REPO, repo_type="model")
    STAT["relaunched"] = push_next("{name}")
STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
"""


def body_gpu_post(jobs=("gpu-b", "gpu-embed-1", "gpu-embed-2"), since="2026-11-21"):
    return ("""
JOBS = %r\nSINCE = %r\n""" % (jobs, since)) + r"""
def _jobs_done():
    from huggingface_hub import hf_hub_download
    ok = True
    for j in JOBS:
        try:
            st = json.load(open(hf_hub_download(REPO, f"_jobs/{j}.json", repo_type="model", token=os.environ["HF_TOKEN"], force_download=True)))
            ok &= "finished" in st and st["started"] > SINCE
        except Exception:
            ok = False
    return ok
wait_until("GPU jobs " + ",".join(JOBS), _jobs_done, 9.0, 600)
wait_until("CPTAC dx embeddings", lambda: hf_count("emb_cptac_dx/") >= 535, 1.0, 300)
from huggingface_hub import hf_hub_download, snapshot_download
aud = Path("/tmp/audit"); aud.mkdir(exist_ok=True)
snapshot_download("bhumika-tewari-282006/mad-rec-cohort-labels", repo_type="dataset", local_dir="/tmp/lab", token=os.environ["HF_TOKEN"], allow_patterns=["labels/*", "external/*"])
specs = []
for o in ("LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"):
    for mod, fn in (("wsi", "oof_h0.csv"), ("expression", "oof_omics.csv")):
        try:
            specs.append(f"{o}:{mod}:" + hf_hub_download(REPO, f"{o}/{fn}", token=os.environ["HF_TOKEN"]))
        except Exception as e:
            log("no", o, fn, repr(e)[:80])
step("multiplicity", f"{py} /tmp/mr/multiplicity.py --oof {' '.join(specs)} --out /tmp/audit/multiplicity.json")
step("leakage_audit", f"{py} /tmp/mr/leakage_audit.py --labels /tmp/lab/labels/labels.csv --splits /tmp/lab/labels/splits.json --external-dir /tmp/lab/external --out /tmp/audit/leakage_audit.json")
for f in ("multiplicity.json", "leakage_audit.json"):
    if (aud / f).exists():
        api.upload_file(path_or_fileobj=str(aud / f), path_in_repo=f"audit/{f}", repo_id=REPO, repo_type="model")
step("DX_autopilot", f"{py} /tmp/mr/autopilot.py --organ DX --scripts /tmp/mr --max-wait-h 0.1")
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
log("CHAIN COMPLETE", STAT["all_ok"]); sync()
"""


def body_fix(organ):
    return rf"""
step("{organ}_full_cpu_rerun", f"{{py}} /tmp/mr/autopilot.py --organ {organ} --scripts /tmp/mr --archs abmil,meanlr --max-wait-h 0.1")
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync()
"""


def body_now_post():
    """Unattended finisher for the 'now' chain. Everything is state based so it can relaunch itself (Kaggle CPU sessions end after 12 h):
    wait for now-b / now-embed / fix-luad, top up missing embeddings once on the GPU, repair any organ whose autopilot had a failed stage or
    that has gained many slides, then multiplicity + leakage audit + DX autopilot (card + Space restart), then disarm the Saturday safety net."""
    return r"""
import csv, datetime
from huggingface_hub import hf_hub_download
RUN_ID = str(time.time()); JOBS = ("now-b", "now-embed", "fix-luad"); SINCE = "2026-11-17"
def jobj(j):
    try:
        return json.load(open(hf_hub_download(REPO, f"_jobs/{j}.json", repo_type="model", token=os.environ["HF_TOKEN"], force_download=True)))
    except Exception:
        return None
def state(name, default):
    try:
        return json.load(open(hf_hub_download(REPO, f"_automation/{name}.json", repo_type="model", token=os.environ["HF_TOKEN"], force_download=True)))
    except Exception:
        return default
def save_state(name, obj):
    api.upload_file(path_or_fileobj=json.dumps(obj).encode(), path_in_repo=f"_automation/{name}.json", repo_id=REPO, repo_type="model")
me = jobj("now-post")
if me and "finished" not in me and me.get("run_id") != RUN_ID:           # single-instance lock (now-b also pushes this kernel at its end)
    try:
        age = (datetime.datetime.utcnow() - datetime.datetime.strptime(me["updated"], "%Y-%m-%d %H:%M:%S")).total_seconds()
    except Exception:
        age = 1e9
    if age < 3600:
        print("another now-post instance is alive: exiting"); sys.exit(0)
STAT["run_id"] = RUN_ID; sync()
def over():
    return time.time() - T0 > 9.0 * 3600
def relaunch():
    log("session budget used: relaunching now-post")
    STAT["relaunched"] = push_next("now-post"); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); sync(); sys.exit(0)
def jobs_done():
    for j in JOBS:
        st = jobj(j)
        if not st or "finished" not in st or st["started"] <= SINCE or st.get("relaunched"):
            return False
    return True
while not jobs_done():
    if over():
        relaunch()
    log("waiting for jobs", JOBS); sync(); time.sleep(600)
def counts():
    rows = list(csv.DictReader(open(hf_hub_download("bhumika-tewari-282006/mad-rec-cohort-labels", "labels/labels.csv", repo_type="dataset", token=os.environ["HF_TOKEN"], force_download=True))))
    org = {r["patient"]: r["organ"] for r in rows}
    have = collections.Counter(org.get(f.split("/")[-1].split("__")[0], "?") for f in api.list_repo_files(EMB, repo_type="dataset") if f.startswith("emb/") and f.endswith(".npz"))
    return have, hf_count("emb_cptac_dx/")
have, dx = counts(); log("embedded:", dict(have), "dx", dx)
short = dx < 535 or have["LUSC"] < 240 or have["UCEC"] < 330
pushes = state("now-post_pushes", {"n": 0})
if short and pushes["n"] < 1:                                             # one GPU top-up (the quota is shared with now-a/b)
    pushes["n"] += 1; save_state("now-post_pushes", pushes)
    ok_push = push_next("now-embed", attempts=60); STAT["embed_topup_pushed"] = ok_push
    if ok_push:
        save_state("now-post_t_push", {"t": time.strftime("%Y-%m-%d %H:%M:%S")})
    sync()
tp = state("now-post_t_push", None)
if short and tp:
    def topped():
        st = jobj("now-embed")
        return bool(st) and "finished" in st and not st.get("relaunched") and st["started"] >= tp["t"]
    while not topped():
        if over():
            relaunch()
        log("waiting for the embedding top-up"); sync(); time.sleep(600)
    have, dx = counts(); log("after top-up:", dict(have), "dx", dx)
rep = state("now-post_repairs", {"done": []})
for o in ("LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"):
    st = jobj(f"autopilot-{o}") or {}
    failed = [k for k, v in st.get("stages", {}).items() if not v.get("ok")]
    grew = have.get(o, 0) >= st.get("slides_used", 0) + 30 and o in ("BRCA", "PRAD", "STAD", "UCEC")
    if (failed or grew or not st.get("finished")) and o not in rep["done"]:
        log("repair rerun", o, "failed stages:", failed, "grew:", grew)
        rep["done"].append(o); save_state("now-post_repairs", rep)
        step(f"{o}_repair_cpu", f"{py} /tmp/mr/autopilot.py --organ {o} --scripts /tmp/mr --archs abmil,meanlr --max-wait-h 0.1")
        if over():
            relaunch()
from huggingface_hub import snapshot_download
aud = Path("/tmp/audit"); aud.mkdir(exist_ok=True)
snapshot_download("bhumika-tewari-282006/mad-rec-cohort-labels", repo_type="dataset", local_dir="/tmp/lab", token=os.environ["HF_TOKEN"], allow_patterns=["labels/*", "external/*"])
specs = []
for o in ("LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"):
    for mod, fn in (("wsi", "oof_h0.csv"), ("expression", "oof_omics.csv")):
        try:
            specs.append(f"{o}:{mod}:" + hf_hub_download(REPO, f"{o}/{fn}", token=os.environ["HF_TOKEN"], force_download=True))
        except Exception as e:
            log("no", o, fn, repr(e)[:80])
step("multiplicity", f"{py} /tmp/mr/multiplicity.py --oof {' '.join(specs)} --out /tmp/audit/multiplicity.json")
step("leakage_audit", f"{py} /tmp/mr/leakage_audit.py --labels /tmp/lab/labels/labels.csv --splits /tmp/lab/labels/splits.json --external-dir /tmp/lab/external --out /tmp/audit/leakage_audit.json")
for f in ("multiplicity.json", "leakage_audit.json"):
    if (aud / f).exists():
        api.upload_file(path_or_fileobj=str(aud / f), path_in_repo=f"audit/{f}", repo_id=REPO, repo_type="model")
step("DX_autopilot", f"{py} /tmp/mr/autopilot.py --organ DX --scripts /tmp/mr --max-wait-h 0.1")
have, dx = counts()
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["complete_data"] = (dx >= 535 and have["LUSC"] >= 240 and have["UCEC"] >= 330)
if STAT["all_ok"] and STAT["complete_data"]:                              # nothing left for the Saturday safety net to do: disarm it
    for n in ("gpu-a", "gpu-b", "gpu-embed-1", "gpu-embed-2", "gpu-post"):
        try:
            api.delete_folder(f"_automation/{n}", repo_id=REPO, repo_type="model"); log("disarmed", n)
        except Exception as e:
            log("disarm failed", n, repr(e)[:80])
STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
log("CHAIN COMPLETE", STAT["all_ok"], "complete_data", STAT["complete_data"]); sync()
"""


def body_fix_final():
    return r"""
from huggingface_hub import hf_hub_download, snapshot_download
def jobj(j):
    try:
        return json.load(open(hf_hub_download(REPO, f"_jobs/{j}.json", repo_type="model", token=os.environ["HF_TOKEN"], force_download=True)))
    except Exception:
        return None
def done():
    return all((jobj(j) or {}).get("started", "0") > "2026-11-18" and "finished" in (jobj(j) or {}) for j in ("fix-luad", "fix-ucec"))
wait_until("fix-luad + fix-ucec", done, 10.0, 300)
aud = Path("/tmp/audit"); aud.mkdir(exist_ok=True)
snapshot_download("bhumika-tewari-282006/mad-rec-cohort-labels", repo_type="dataset", local_dir="/tmp/lab", token=os.environ["HF_TOKEN"], allow_patterns=["labels/*", "external/*"])
specs = []
for o in ("LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"):
    for mod, fn in (("wsi", "oof_h0.csv"), ("expression", "oof_omics.csv")):
        specs.append(f"{o}:{mod}:" + hf_hub_download(REPO, f"{o}/{fn}", token=os.environ["HF_TOKEN"], force_download=True))
step("multiplicity", f"{py} /tmp/mr/multiplicity.py --oof {' '.join(specs)} --out /tmp/audit/multiplicity.json")
step("leakage_audit", f"{py} /tmp/mr/leakage_audit.py --labels /tmp/lab/labels/labels.csv --splits /tmp/lab/labels/splits.json --external-dir /tmp/lab/external --out /tmp/audit/leakage_audit.json")
for f in ("multiplicity.json", "leakage_audit.json"):
    if (aud / f).exists():
        api.upload_file(path_or_fileobj=str(aud / f), path_in_repo=f"audit/{f}", repo_id=REPO, repo_type="model")
step("card", f"{py} /tmp/mr/publish_models.py --repo {REPO} --card-from-hub")
try:
    api.restart_space("bhumika-tewari-282006/mad-rec-api"); log("space restart requested")
except Exception as e:
    log("space restart failed", repr(e)[:150])
STAT["all_ok"] = all(v["ok"] for v in STAT["steps"].values()); STAT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
log("FIX CHAIN COMPLETE", STAT["all_ok"]); sync()
"""


# name -> (account, gpu, mounts kaggle creds, body)
K = {"fix-luad": (ACCT_A, False, False, body_fix("LUAD")), "fix-ucec": ("bittubhaimbbs", False, False, body_fix("UCEC")), "fix-final": (ACCT_C, False, False, body_fix_final()), "auto-omics": ("bittubhaimbbs", False, False, body_omics()),
     "cpu-new-BRCA": (ACCT_A, False, False, body_cpu_new("BRCA")), "cpu-new-PRAD": ("bittubhaimbbs", False, False, body_cpu_new("PRAD")),
     "cpu-new-STAD": (ACCT_C, False, False, body_cpu_new("STAD")), "cpu-new-UCEC": (ACCT_D, False, False, body_cpu_new("UCEC")),
     "cpu-old": (ACCT_A, False, False, body_cpu_old()), "cpu-dx": (ACCT_C, False, False, body_cpu_dx()),
     "gpu-a": (ACCT_A, True, True, body_gpu_a()), "gpu-b": ("bittubhaimbbs", True, False, body_gpu_b()),
     "gpu-embed-1": (ACCT_C, True, True, body_gpu_embed(1)), "gpu-embed-2": (ACCT_D, True, True, body_gpu_embed(2)),
     "gpu-post": (ACCT_A, False, True, body_gpu_post())}
SCHED = {ACCT_A: ("gpu-a", ACCT_A), "bittubhaimbbs": ("gpu-b", "bittubhaimbbs"), ACCT_C: ("gpu-embed-1", ACCT_C), ACCT_D: ("gpu-embed-2", ACCT_D)}
K.update({"now-a": ("bhumikatewari282006", True, True, body_gpu_a("now-b")), "now-b": ("bhumikatewari282006", True, True, body_gpu_b("now-post")),
          "now-embed": ("bhumikatewari282006", True, True, body_gpu_embed(0, "now-embed")),
          "now-post": ("bhumikatewari282006", False, True, body_now_post())})
for acct, tgt in SCHED.items():
    K[f"sched-{acct}"] = (acct, False, True, body_sched(tgt))
CLOUD_PUSHED = {"now-b", "now-post", "now-embed", "gpu-a", "gpu-b", "gpu-embed-1", "gpu-embed-2", "gpu-post"} | {f"sched-{a}" for a in ACCTS}     # stored in the model repo, pushed from inside the cloud


def build(name):
    user, gpu, creds, body = K[name]
    b = dict(blobs)
    if name == "now-embed":
        part = sorted(dx_manifest, key=lambda m: m["patient"])
        b["embed_dx.py"] = embed_variant(run_name="now-dx", cohorts=[], emb_dir="emb_cptac_dx", idc_manifest=part, max_hours=6.5)
        b["dx_manifest.json"] = json.dumps(part)
        b["embed_tcga_rest.py"] = embed_variant(run_name="now-rest", cohorts=["TCGA-LUSC", "TCGA-PRAD", "TCGA-STAD", "TCGA-UCEC", "TCGA-BRCA"], caps=CAPS, reverse=True, max_hours=4.0)
    elif name.startswith("gpu-embed-"):
        k = int(name[-1])
        part = [m for i, m in enumerate(sorted(dx_manifest, key=lambda m: m["patient"])) if i % 2 == k - 1]
        b["embed_dx.py"] = embed_variant(run_name=f"auto-dx{k}", cohorts=[], emb_dir="emb_cptac_dx", idc_manifest=part, max_hours=6.5)
        b["dx_manifest.json"] = json.dumps(part)
        if k == 1:
            b["embed_tcga_rest.py"] = embed_variant(run_name="auto-rest", cohorts=["TCGA-LUSC", "TCGA-PRAD", "TCGA-STAD", "TCGA-UCEC", "TCGA-BRCA"], caps=CAPS, reverse=True, max_hours=4.0)
    pre = PRE.replace("__NAME__", name).replace("__BLOBS__", repr(json.dumps(b))).replace("__REPO__", MODEL_REPO)
    code = pre + body
    d = GEN / f"{user}-{name}"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.py").write_text(code)
    srcs = [f"{user}/madrec-hf-cred"] + ([f"{user}/madrec-kaggle-cred"] if creds else [])
    meta = {"id": f"{user}/madrec-{name}", "title": f"madrec-{name}", "code_file": f"{name}.py", "language": "python", "kernel_type": "script", "is_private": "true",
            "enable_gpu": "true" if gpu else "false", "enable_internet": "true", "dataset_sources": srcs, "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    compile(code, name, "exec")                    # fail here, not in the cloud
    return d


if __name__ == "__main__":
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    for n in K:
        d = build(n); print("built", d)
        if n in CLOUD_PUSHED:                              # kernels pushed from inside the cloud: their folders live in the model repo
            for f in d.iterdir():
                api.upload_file(path_or_fileobj=str(f), path_in_repo=f"_automation/{n}/{f.name}", repo_id=MODEL_REPO, repo_type="model", commit_message=f"automation: {n}")
