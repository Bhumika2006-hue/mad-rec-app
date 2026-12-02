"""Generate a Kaggle kernel folder (script + metadata) for one account/shard.

Usage: python kaggle/make_kernels.py --user bittubhaimbbs --shard 0 --nshards 4 --run bench1 [--bench 20]
Then push with: KAGGLE_CONFIG_DIR=<account dir> kaggle kernels push -p kaggle/_gen/<user>-<run>
"""
import argparse, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=4)
ap.add_argument("--run", required=True)
ap.add_argument("--cohorts", nargs="+", default=["TCGA-LUAD", "TCGA-COAD", "TCGA-READ", "TCGA-PAAD"])
ap.add_argument("--bench", type=int, default=0)
ap.add_argument("--tile-cap", type=int, default=1500)
ap.add_argument("--max-hours", type=float, default=10.5)
ap.add_argument("--idc-manifest", default="", help="JSON list of {patient, series_uid, size_mb}: external IDC cohort")
ap.add_argument("--emb-dir", default="emb")
ap.add_argument("--caps", nargs="*", default=[], help="PROJECT=N subsample caps")
ap.add_argument("--reverse", action="store_true", help="cooperative worker: process the list from the far end")
a = ap.parse_args()

cfg = {"shard": a.shard, "nshards": a.nshards, "cohorts": a.cohorts, "tile_cap": a.tile_cap, "bench_n": a.bench,
       "hf_repo": "bhumika-tewari-282006/mad-rec-wsi-embeddings", "run_name": a.run, "max_hours": a.max_hours,
       "emb_dir": a.emb_dir, "reverse": a.reverse, "caps": {k: int(v) for k, v in (c.split("=") for c in a.caps)}, "idc_manifest": json.loads(Path(a.idc_manifest).read_text()) if a.idc_manifest else []}
src = (Path(__file__).parent / "embed_wsi.py").read_text()
src = re.sub(r"^CONFIG = \{.*?# CONFIG$", "CONFIG = " + repr(cfg) + "  # CONFIG", src, flags=re.S | re.M)
out = Path(__file__).parent / "_gen" / f"{a.user}-{a.run}"
out.mkdir(parents=True, exist_ok=True)
(out / "embed_wsi.py").write_text(src)
slug = f"madrec-embed-{a.run}".lower()
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{a.user}/{slug}", "title": slug, "code_file": "embed_wsi.py", "language": "python",
    "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
    "dataset_sources": [f"{a.user}/madrec-hf-cred"], "competition_sources": [], "kernel_sources": [],
    "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=2))
print(out)
