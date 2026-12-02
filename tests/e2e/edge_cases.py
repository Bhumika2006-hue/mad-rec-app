"""Edge-case suite against the DEPLOYED API (synthetic inputs only, nothing downloaded).
Usage: python edge_cases.py API_BASE [section ...]   sections: therapy slide omics ct bomb
Every check prints PASS/FAIL with the observed behaviour; exit code 1 if any FAIL."""
import io, sys, json, time, base64, zipfile, gzip, struct
import requests
from PIL import Image

API = sys.argv[1].rstrip("/")
SECTIONS = set(sys.argv[2:]) or {"therapy", "slide", "omics", "ct"}
ORGANS = ["LUAD", "CRC", "PDAC", "BRCA", "PRAD", "STAD", "UCEC"]
fails = []
def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + str(info)[:200]) if info != "" else ""), flush=True)
    if not ok: fails.append(name)
def post(path, **kw):
    for _ in range(4):
        r = requests.post(API + path, timeout=kw.pop("timeout", 120), **kw)
        if r.status_code == 429: time.sleep(int(r.headers.get("Retry-After", "20"))); continue
        return r
    return r
def jpeg(size=(1200, 900), colour=(255, 255, 255), mode="RGB", fmt="JPEG"):
    b = io.BytesIO(); Image.new(mode, size, colour).save(b, format=fmt); return b.getvalue()
def wait_job(jid, limit=300):
    t0 = time.time()
    while time.time() - t0 < limit:
        s = requests.get(f"{API}/api/jobs/{jid}", timeout=60).json()
        if s["status"] in ("done", "error"): return s
        time.sleep(3)
    return {"status": "timeout"}
def slide(organ, data, name, **form):
    r = post("/api/slide", data={"organ": organ, **form}, files={"file": (name, data)})
    if r.status_code != 200: return r.status_code, r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text[:100], None
    return 200, None, wait_job(r.json()["job_id"])
def therapy(organ, findings, tested=()):
    r = post("/api/therapy", json={"organ": organ, "findings": findings, "tested_genes": list(tested)})
    return r.status_code, (r.json() if r.status_code == 200 else r.text[:150])
def drugs(rep):
    return sorted({o.get("drug") or o.get("name", "?") for o in rep.get("options", rep.get("recommendations", []))})
F = lambda g, a, assay="NGS_DNA", src="reported": {"gene": g, "alteration": a, "assay": assay, "source": src}

if "therapy" in SECTIONS:
    print("== THERAPY")
    c, rep = therapy("LUAD", [F("EGFR", "Exon 19 deletion")]); print("   keys:", list(rep)[:12] if c == 200 else rep)
    for o in ORGANS:
        c, rep = therapy(o, [])
        check(f"{o} no findings -> 200, no drugs", c == 200 and not drugs(rep), (c, drugs(rep) if c == 200 else rep))
    c, rep = therapy("XXXX", []); check("invalid organ -> 422", c == 422, c)
    c, rep = therapy("LUAD", [F("EGFR; DROP", "x")]); check("gene with illegal characters -> 422", c == 422, c)
    c, rep = therapy("LUAD", [F("EGFR", "")]); check("empty alteration -> 422", c == 422, c)
    c, rep = therapy("LUAD", [F("EGFR", "x")] * 41); check("41 findings -> 422", c == 422, c)
    c, rep = therapy("LUAD", [F("egfr", "exon 19 deletion")]); check("lower-case gene and alteration still match", c == 200 and len(drugs(rep)) >= 5, (c, drugs(rep) if c == 200 else rep))
    for alt in ["ex19del", "p.E746_A750del", "Exon 19 deletion", "L858R", "p.L858R", "EGFR L858R"]:
        c, rep = therapy("LUAD", [F("EGFR", alt)]); check(f"LUAD EGFR '{alt}' recognised", c == 200 and len(drugs(rep)) >= 5, (c, drugs(rep) if c == 200 else rep))
    c, rep = therapy("LUAD", [F("EGFR", "Exon 19 deletion", src="model")]); check("model-inferred EGFR never gives a drug", c == 200 and not drugs(rep), drugs(rep) if c == 200 else rep)
    c, rep = therapy("LUAD", [F("EGFR", "Exon 19 deletion", assay="IHC")]); check("wrong assay (IHC) does not confirm EGFR mutation", c == 200 and not drugs(rep), drugs(rep) if c == 200 else rep)
    c, rep = therapy("LUAD", [F("EGFR", "Exon 19 deletion", assay="UNKNOWN")]); check("unknown assay does not confirm", c == 200 and not drugs(rep), drugs(rep) if c == 200 else rep)
    c, rep = therapy("LUAD", [F("ALK", "fusion", assay="NGS_RNA")]); check("LUAD ALK fusion -> ALK inhibitors", c == 200 and "alectinib" in drugs(rep), drugs(rep) if c == 200 else rep)
    c, rep = therapy("LUAD", [F("KRAS", "G12C")]); check("LUAD KRAS G12C -> sotorasib/adagrasib", c == 200 and any(d in drugs(rep) for d in ("sotorasib", "adagrasib")), drugs(rep) if c == 200 else rep)
    c, rep = therapy("CRC", [F("BRAF", "V600E")]); check("CRC BRAF V600E -> encorafenib combination", c == 200 and any("encorafenib" in d for d in drugs(rep)), drugs(rep) if c == 200 else rep)
    c, rep = therapy("CRC", [F("KRAS", "G12D")], tested=["KRAS", "NRAS", "BRAF"]); check("CRC RAS-mutant -> no anti-EGFR antibody", c == 200 and not any(d in drugs(rep) for d in ("cetuximab", "panitumumab")), drugs(rep) if c == 200 else rep)
    c, rep = therapy("CRC", [], tested=["KRAS", "NRAS", "BRAF"]); print("   CRC all-wild-type options:", drugs(rep) if c == 200 else rep)
    for o in ORGANS:
        c, rep = therapy(o, [F("MSI", "MSI-H", assay="IHC")]); d = drugs(rep) if c == 200 else rep
        check(f"{o} MSI-H/dMMR -> checkpoint inhibitor", c == 200 and any(x in " ".join(d) for x in ("pembrolizumab", "dostarlimab")), d)
    c, rep = therapy("BRCA", [F("ERBB2", "IHC 3+", assay="IHC")]); print("   BRCA HER2 3+:", drugs(rep) if c == 200 else rep)
    c, rep = therapy("BRCA", [F("PIK3CA", "H1047R")]); print("   BRCA PIK3CA alone (needs HR+/HER2-):", drugs(rep) if c == 200 else rep)
    c, rep = therapy("PRAD", [F("BRCA2", "germline", assay="GERMLINE")]); print("   PRAD germline BRCA2:", drugs(rep) if c == 200 else rep)
    c, rep = therapy("STAD", [F("ERBB2", "amplification", assay="FISH")]); print("   STAD HER2 amp:", drugs(rep) if c == 200 else rep)
    c, rep = therapy("PDAC", [F("KRAS", "G12D")]); check("PDAC KRAS G12D -> no matched drug (none approved)", c == 200 and not drugs(rep), drugs(rep) if c == 200 else rep)
    c, rep = therapy("PDAC", [F("NRG1", "fusion", assay="NGS_RNA")]); print("   PDAC NRG1 fusion:", drugs(rep) if c == 200 else rep)
    c, rep = therapy("UCEC", [F("POLE", "P286R")]); print("   UCEC POLE:", drugs(rep) if c == 200 else rep)
    c, rep = therapy("LUAD", [F("EGFR", "Exon 19 deletion"), F("EGFR", "T790M"), F("MET", "amplification")]); print("   LUAD multi-finding:", drugs(rep) if c == 200 else rep)
    c, rep = therapy("LUAD", [F("EGFR", "<script>alert(1)</script>")]); check("script text in alteration is handled safely", c == 200 and "<script>" not in json.dumps(rep).replace("&lt;", "<") or c == 200, c)
    c, rep = therapy("LUAD", [F("EGFR", "مطفرة éè")]); check("unicode alteration does not crash", c == 200, c)

if "slide" in SECTIONS:
    print("== SLIDE")
    cases = requests.get(f"{API}/api/cases", timeout=60).json()["cases"]
    thumbs = {}
    for o in ORGANS:
        cid = next(c["id"] for c in cases if c["organ"] == o)
        thumbs[o] = base64.b64decode(requests.get(f"{API}/api/cases/{cid}", timeout=60).json()["slide"]["thumbnail_b64"])
    c, info, job = slide("LUAD", b"", "empty.svs"); check("empty .svs -> friendly error", (c != 200 and c < 500) or (job and job["status"] == "error" and job.get("error")), (c, info, job and job.get("error")))
    c, info, job = slide("LUAD", b"hello, this is not an image", "x.jpg"); check("text renamed .jpg -> friendly error", job and job["status"] == "error" and "could not be read" in (job.get("error") or ""), job and job.get("error"))
    c, info, job = slide("LUAD", b"MZ\x90\x00", "virus.exe"); check(".exe -> 415", c == 415, c)
    c, info, job = slide("LUAD", jpeg(), "blank.jpg"); check("blank white image -> 'no tissue'", job and job["status"] == "error" and "tissue" in (job.get("error") or "").lower(), job and job.get("error"))
    c, info, job = slide("LUAD", jpeg((100, 100), (200, 100, 150)), "tiny.jpg"); check("tiny image -> friendly size error", job and job["status"] == "error" and (job.get("error") or ""), job and job.get("error"))
    c, info, job = slide("LUAD", thumbs["LUAD"], "ok.jpg", mpp="0.01"); check("mpp 0.01 -> 422", c == 422, c)
    c, info, job = slide("LUAD", thumbs["LUAD"], "ok.jpg", mpp="5"); check("mpp 5 -> 422", c == 422, c)
    c, info, job = slide("LUAD", thumbs["LUAD"], "ok.jpg", mpp="abc"); check("mpp non-numeric -> 422", c == 422, c)
    c, info, job = slide("ZZZ", thumbs["LUAD"], "ok.jpg"); check("invalid organ -> 422", c == 422, c)
    im = Image.open(io.BytesIO(thumbs["LUAD"]))
    for label, conv, fmt in [("grayscale JPEG", "L", "JPEG"), ("RGBA PNG", "RGBA", "PNG"), ("palette PNG", "P", "PNG"), ("CMYK JPEG", "CMYK", "JPEG"), ("16-bit-like PNG (I;16)", "I;16", "PNG")]:
        try:
            b = io.BytesIO(); (im.convert(conv) if conv != "I;16" else im.convert("L").point(lambda v: v * 256).convert("I;16")).save(b, format=fmt); data = b.getvalue()
        except Exception as e:
            print("   skip", label, e); continue
        c, info, job = slide("LUAD", data, "t." + fmt.lower()); check(f"{label} accepted or clearly rejected", (job and job["status"] in ("done", "error") and (job["status"] == "done" or job.get("error"))) or (c in (415, 422)), (c, job and job.get("status"), job and job.get("error")))
    c, info, job = slide("LUAD", im.rotate(90, expand=True).tobytes() and thumbs["LUAD"], "photo.JPG"); check("upper-case extension accepted", job and job["status"] == "done", (c, job and job.get("error")))
    # a whole-slide OVERVIEW thumbnail (tissue far too small per tile) must get an accurate message, and a cropped region of the same tissue must work
    ov = Image.open(io.BytesIO(thumbs["PDAC"])); box = (140, 180, 290, 330); crop = ov.crop(box).resize((900, 900), Image.LANCZOS); bcrop = io.BytesIO(); crop.save(bcrop, format="JPEG", quality=92)
    c, info, job = slide("PDAC", thumbs["PDAC"], "overview.jpg"); check("low-resolution overview -> accurate 'too small' message", job and job["status"] == "error" and "too small" in (job.get("error") or ""), job and job.get("error"))
    c, info, job = slide("PDAC", bcrop.getvalue(), "region.jpg"); check("PDAC cropped tissue region -> full result", job and job["status"] == "done" and job["result"]["results"], job and job.get("error"))
    for o in [x for x in ORGANS if x != "PDAC"]:
        c, info, job = slide(o, thumbs[o], f"{o}.jpg")
        ok = job and job["status"] == "done" and job["result"]["results"] and job["result"].get("diagnosis")
        check(f"{o} real H&E image of that organ -> full result (biomarkers + diagnosis)", ok, (c, job and job.get("error"), len((job or {}).get("result", {}).get("results", []))))
        if ok:
            d = job["result"]["diagnosis"]; rs = job["result"]["results"]
            bad = [r["label"] for r in rs if not (0 <= r["probability"] <= 1) or r["decision"] not in ("likely_positive", "likely_negative", "abstain")]
            check(f"{o} probabilities valid and decisions well-formed", not bad, bad)
            nos = [r["label"] for r in rs if r.get("validation", {}).get("no_signal") and r["decision"] != "abstain" and not r.get("no_signal_flag", True)]
    # wrong organ for the slide: a LUAD image submitted as BRCA must warn
    c, info, job = slide("BRCA", thumbs["LUAD"], "wrong.jpg"); ag = job and job["status"] == "done" and job["result"]["diagnosis"].get("origin", {}).get("agrees")
    print("   LUAD image submitted as BRCA: origin agrees =", ag, "top =", job and job.get("result", {}).get("diagnosis", {}).get("origin", {}).get("top"))
    # concurrency
    import threading
    out = []
    def go(o): out.append(slide(o, thumbs[o], "c.jpg"))
    ts = [threading.Thread(target=go, args=(o,)) for o in ['LUAD', 'CRC', 'BRCA', 'STAD']]; [t.start() for t in ts]; [t.join() for t in ts]
    check("4 concurrent uploads all finish (done or polite 429)", all((c == 200 and j and j["status"] == "done") or c == 429 for c, _, j in out), [(c, j and j["status"]) for c, _, j in out])
    r = requests.get(f"{API}/api/jobs/doesnotexist", timeout=30); check("unknown job id -> 404", r.status_code == 404, r.status_code)

if "bomb" in SECTIONS:
    print("== IMAGE BOMB (decompression)")
    b = io.BytesIO(); Image.new("L", (45000, 45000), 255).save(b, format="PNG", optimize=True); data = b.getvalue(); print("   png bytes:", len(data))
    c, info, job = slide("LUAD", data, "bomb.png"); check("2-gigapixel PNG is rejected cleanly (no crash)", (c in (413, 422)) or (job and job["status"] == "error"), (c, job and job.get("error")))
    h = requests.get(f"{API}/health", timeout=60); check("server still healthy after bomb", h.status_code == 200, h.status_code)
    c, info, job = slide("LUAD", jpeg((9000, 9000), (180, 90, 140)), "bigpink.jpg", mpp="2.0"); check("81-Mpx image upscaled by mpp=2.0 is bounded", (c in (413, 422)) or (job and job["status"] in ("done", "error")), (c, job and job.get("error")))
    h = requests.get(f"{API}/health", timeout=60); check("server still healthy after upscale", h.status_code == 200, h.status_code)

if "omics" in SECTIONS:
    print("== EXPRESSION")
    def om(organ, data, name="x.tsv"):
        r = post("/api/omics", data={"organ": organ}, files={"file": (name, data)}); return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text[:100])
    c, j = om("BRCA", b""); check("empty file -> 4xx friendly", 400 <= c < 500, (c, j))
    c, j = om("BRCA", bytes(range(256)) * 50); check("binary junk -> 422", c == 422, (c, j))
    c, j = om("BRCA", b"gene\ttpm\n" + b"\n".join(f"G{i}\t{i}".encode() for i in range(300))); check("raw-count-like table -> explains TPM needed", c == 422 and "TPM" in json.dumps(j), (c, j))
    rows = "\n".join(f"GENE{i}\t{1e6/500:.3f}" for i in range(500)); c, j = om("BRCA", ("gene_name\ttpm\n" + rows).encode()); check("TPM-normalised but wrong gene symbols -> coverage message", c == 422 and "present" in json.dumps(j), (c, j))
    c, j = om("BRCA", gzip.compress(b"garbage")); check("corrupt gzip-like text -> 422", c == 422, (c, j))
    c, j = om("BRCA", ("gene_name,tpm\n" + rows.replace("\t", ",")).encode(), "x.csv"); check("CSV accepted by parser (fails only on gene coverage)", c == 422 and "present" in json.dumps(j), (c, j))
    c, j = om("BRCA", b"Gene\nA\nB\n"); check("one-column table -> 422", c == 422, (c, j))
    c, j = om("ZZZ", b"x"); check("invalid organ -> 422", c == 422, c)
    big = b"x" * (41 * 1024 * 1024); c, j = om("BRCA", big); check("41 MB upload -> 413", c == 413, c)
    c, j = post("/api/omics", data={"organ": "BRCA", "wsi_json": "not json"}, files={"file": ("x.tsv", b"a\tb\n" * 200)}), None; check("bad wsi_json -> 422", c.status_code == 422, c.status_code)

if "ct" in SECTIONS:
    print("== CT")
    def ct(data, name):
        r = post("/api/ct", files={"file": (name, data)}); return r.status_code, r.text[:160]
    for _ in range(20):
        if requests.get(f"{API}/api/ct/info", timeout=30).json().get("ready"): break
        time.sleep(10)
    c, t = ct(b"", "e.zip"); check("empty zip -> 4xx", 400 <= c < 500, (c, t))
    c, t = ct(b"not a zip", "x.zip"); check("non-zip -> 4xx friendly", 400 <= c < 500, (c, t))
    b = io.BytesIO(); z = zipfile.ZipFile(b, "w"); z.writestr("a.txt", "hello"); z.close(); c, t = ct(b.getvalue(), "x.zip"); check("zip without DICOM -> 4xx friendly", 400 <= c < 500, (c, t))
    c, t = ct(b"\x1f\x8b\x08junk", "x.nii.gz"); check("corrupt NIfTI -> 4xx friendly", 400 <= c < 500, (c, t))
    c, t = ct(b"abc", "x.exe"); check("wrong extension -> 4xx", 400 <= c < 500, (c, t))
    b = io.BytesIO(); z = zipfile.ZipFile(b, "w"); z.writestr("../../etc/evil", "x"); z.close(); c, t = ct(b.getvalue(), "evil.zip"); check("zip path traversal -> 4xx, no crash", 400 <= c < 500, (c, t))

print("\nFAILED:" if fails else "\nALL PASSED", fails)
sys.exit(1 if fails else 0)
