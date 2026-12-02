"""Bulk RNA-seq expression matrices from the open GDC STAR-Counts files (primary tumour, one file per patient).

Per cohort writes <out>/omics_<tag>.npz with
  patients  (n,)   submitter ids, genes (g,) HGNC symbols (protein-coding, duplicates collapsed by max TPM),
  X (n, g) float16  log2(TPM + 1)
No clinical or label information is stored here. Run in the Codespace; the matrices are uploaded to a private dataset.
Usage: python omics_fetch.py --project TCGA-BRCA --out data/omics [--site Pancreas]
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdac_subtype import G, _retry, rna_files  # noqa: E402


def fetch(file_id: str) -> dict[str, float]:
    import time
    for attempt in range(12):                 # GDC resets connections under parallel load: back off and retry the whole file
        try:
            txt = requests.get(f"{G}/data/{file_id}", timeout=240).text
            break
        except requests.RequestException:
            time.sleep(min(60, 3 * (attempt + 1)))
    else:
        raise RuntimeError(f"could not download {file_id}")
    rows = csv.reader(io.StringIO("\n".join(l for l in txt.splitlines() if not l.startswith("#"))), delimiter="\t")
    head = next(rows)
    gi, ti, bi = head.index("gene_name"), head.index("tpm_unstranded"), head.index("gene_type")
    out: dict[str, float] = {}
    for r in rows:
        if len(r) > ti and r[bi] == "protein_coding":
            out[r[gi]] = max(out.get(r[gi], 0.0), float(r[ti]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True); ap.add_argument("--out", required=True); ap.add_argument("--site", default=None)
    a = ap.parse_args()
    files = rna_files(a.project, a.site)
    items = sorted(files.items())
    print(f"{a.project}: {len(items)} patients", flush=True)
    with ThreadPoolExecutor(5) as ex:
        res = list(ex.map(lambda pf: fetch(pf[1]), items))
    genes = sorted(set.intersection(*[set(r) for r in res]))          # genes present in every file (stable across the annotation)
    X = np.array([[np.log2(r[g] + 1.0) for g in genes] for r in res], dtype=np.float16)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tag = a.project.lower().replace("-", "_")
    np.savez_compressed(Path(a.out) / f"omics_{tag}.npz", patients=np.array([p for p, _ in items]), genes=np.array(genes), X=X)
    print(f"wrote omics_{tag}.npz: {X.shape}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
