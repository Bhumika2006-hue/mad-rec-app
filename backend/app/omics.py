"""Expression (RNA-seq) analysis: a bulk-tumour expression table -> calibrated biomarker heads with conformal abstention, optionally
fused with the H&E result by the WSI + expression stacker. Pure numpy; models are trained offline (pipelines/train_omics.py,
pipelines/fusion_multi.py) and downloaded from the model repo. Nothing is stored; each request is processed in memory.

Accepted input: a delimited table (csv / tsv / txt, optionally .gz) with HGNC gene symbols and TPM values, e.g. the GDC STAR "gene counts"
file (columns gene_name, tpm_unstranded) or two columns `gene,tpm`. Values are TPM; log2(TPM + 1) is applied here.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import threading

import numpy as np

MODEL_REPO = os.environ.get("HEADS_REPO", "bhumika-tewari-282006/mad-rec-biomarker-heads")
MAX_BYTES = 40 * 1024 * 1024
MIN_COVERAGE = 0.95


class OmicsError(ValueError):
    """User-facing input error (rendered as HTTP 422)."""


def parse_table(raw: bytes) -> dict[str, float]:
    if raw[:2] == b"\x1f\x8b":
        try:
            raw = gzip.decompress(raw)
        except Exception as e:
            raise OmicsError("The file looks gzip-compressed but could not be decompressed.") from e
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise OmicsError("The file is not UTF-8 text.") from e
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    if len(lines) < 100:
        raise OmicsError("The table has too few rows to be a whole-transcriptome expression profile.")
    delim = "\t" if lines[0].count("\t") >= lines[0].count(",") and "\t" in lines[0] else ("," if "," in lines[0] else None)
    if delim is None:
        raise OmicsError("Could not detect the delimiter (use comma or tab separated values).")
    rows = list(csv.reader(lines, delimiter=delim))
    head = [h.strip().lower() for h in rows[0]]
    def num(x):
        try:
            return float(x)
        except ValueError:
            return None
    has_header = num(rows[0][-1]) is None
    body = rows[1:] if has_header else rows
    gi = next((i for i, h in enumerate(head) if h in ("gene_name", "gene", "symbol", "gene_symbol", "hgnc", "hgnc_symbol")), 0) if has_header else 0
    if has_header:
        vi = next((i for i, h in enumerate(head) if h in ("tpm_unstranded", "tpm", "value", "expression")), None)
        if vi is None:
            cand = [i for i in range(len(head)) if i != gi and all(num(r[i]) is not None for r in body[:50] if len(r) > i)]
            if not cand:
                raise OmicsError("No numeric expression column found. Provide a column named tpm (or tpm_unstranded).")
            vi = cand[-1] if len(cand) == 1 else None
            if vi is None:
                raise OmicsError("Several numeric columns found; name the TPM column 'tpm' (or tpm_unstranded) so the right one is used.")
    else:
        vi = 1
    out: dict[str, float] = {}
    for r in body:
        if len(r) <= max(gi, vi):
            continue
        v = num(r[vi])
        g = r[gi].strip().strip('"')
        if v is None or not g or v < 0:
            continue
        out[g] = max(out.get(g, 0.0), v)
    total = sum(out.values())
    if not (0.5e6 <= total <= 1.6e6):
        raise OmicsError(f"The values sum to {total:,.0f}; TPM values sum to about 1,000,000. Raw counts or FPKM are not accepted because the models were trained on TPM.")
    return out


class OmicsEngine:
    def __init__(self, key: str):
        self.key = key
        self.models: dict[str, dict] = {}
        self.metrics: dict[str, dict] = {}
        self.stackers: dict[str, dict] = {}
        self.origin: dict | None = None
        self.origin_metrics: dict = {}
        self.ready = False
        self._lock = threading.Lock()

    def load(self):
        from huggingface_hub import hf_hub_download, list_repo_files
        for f in list_repo_files(MODEL_REPO):
            parts = f.split("/")
            if len(parts) != 2:
                continue
            organ, name = parts
            if organ == "origin":
                try:
                    if name == "omics_origin_ensemble.npz":
                        z = np.load(hf_hub_download(MODEL_REPO, f), allow_pickle=False)
                        genes = [str(g) for g in z["genes"]]
                        self.origin = {"genes": genes, "classes": [str(c) for c in z["classes"]], "folds": [{k: z[f"f{i}_{k}"] for k in ("sel", "mu", "sd", "coef", "bias", "T", "q")} for i in range(5)]}
                    elif name == "metrics_omics_origin.json":
                        self.origin_metrics = json.load(open(hf_hub_download(MODEL_REPO, f)))
                except Exception:
                    self.origin = None          # the check is an extra safeguard; the biomarker models still serve
                continue
            if name == "omics_ensemble.npz":
                z = np.load(hf_hub_download(MODEL_REPO, f), allow_pickle=False)
                genes = [str(g) for g in z["genes"]]
                folds = [{k: z[f"f{i}_{k}"] for k in ("sel", "mu", "sd", "coef", "bias", "T", "q")} for i in range(5)]
                self.models[organ] = {"genes": genes, "index": {g: i for i, g in enumerate(genes)}, "labels": [str(l) for l in z["labels"]], "alpha": float(z["alpha"]), "folds": folds}
            elif name == "metrics_omics.json":
                self.metrics[organ] = json.load(open(hf_hub_download(MODEL_REPO, f)))
            elif name == f"fusion_stackers_{self.key}.json":
                self.stackers[organ] = json.load(open(hf_hub_download(MODEL_REPO, f)))
        self.ready = bool(self.models)

    def predict(self, organ: str, table: dict[str, float], wsi_probs: dict[str, float] | None = None) -> dict:
        if organ not in self.models:
            raise OmicsError(f"No expression model is available for {organ}.")
        m = self.models[organ]
        used = sorted({int(i) for f in m["folds"] for i in f["sel"]})
        table = {**{k.upper(): v for k, v in table.items()}, **table}          # gene symbols are matched case-insensitively
        gene = lambda i: m["genes"][i] if m["genes"][i] in table else m["genes"][i].upper()
        present = [i for i in used if gene(i) in table]
        coverage = len(present) / max(len(used), 1)
        if coverage < MIN_COVERAGE:
            missing = [m["genes"][i] for i in used if gene(i) not in table][:8]
            raise OmicsError(f"Only {coverage:.0%} of the {len(used)} genes the model uses are present (need {MIN_COVERAGE:.0%}); missing e.g. {', '.join(missing)}. "
                             "Use HGNC gene symbols from a whole-transcriptome profile.")
        x = np.full(len(m["genes"]), np.nan, np.float32)
        for i in present:
            x[i] = np.log2(table[gene(i)] + 1.0)
        labels = m["labels"]
        probs = np.zeros((5, len(labels)))
        for k, f in enumerate(m["folds"]):
            z = (x[f["sel"]] - f["mu"]) / f["sd"]
            z = np.where(np.isnan(z), 0.0, z)                           # genes absent from the file contribute the training mean (<= 5% of genes)
            probs[k] = 1 / (1 + np.exp(-((z @ f["coef"].T + f["bias"]) / f["T"])))
        p = probs.mean(0)
        q = np.median(np.stack([f["q"] for f in m["folds"]]), 0)
        met = self.metrics.get(organ, {}).get("labels", {})
        results = []
        for j, name in enumerate(labels):
            in1, in0 = (1 - p[j]) <= q[j], p[j] <= q[j]
            decision = "likely_positive" if in1 and not in0 else "likely_negative" if in0 and not in1 else "abstain"
            r = {"label": name, "probability": float(p[j]), "decision": decision, "conformal_q": float(q[j])}
            v = met.get(name, {}).get("omics")
            if v:
                r["validation"] = {"auroc": v["auroc"], "auroc_ci95": v["auroc_ci95"], "n": met[name]["n"], "positives": met[name]["positives"], "no_signal": v["auroc_ci95"][0] <= 0.5}
            if wsi_probs and name in wsi_probs and name in self.stackers.get(organ, {}).get("labels", {}):
                r["fused"] = self._fuse(self.stackers[organ]["labels"][name], wsi_probs[name], float(p[j]))
            results.append(r)
        return {"organ": organ, "results": results, "genes_used": len(used), "gene_coverage": coverage, "origin": self.origin_check(organ, table),
                "model": {"heads": MODEL_REPO, "ensemble": 5, "alpha": m["alpha"], "note": "Bulk-tumour expression (TPM). Frozen models trained on TCGA; see the Evidence page for the external cohort."}}

    def origin_check(self, organ: str, table: dict[str, float]) -> dict | None:
        """Does the expression profile look like the selected tumour type? Warns on a wrong tumour type or a wrong file."""
        o = self.origin
        if not o or organ not in o["classes"]:
            return None
        genes = o["genes"]
        present = [i for i, g in enumerate(genes) if g in table or g.upper() in table]
        if len(present) / max(len(genes), 1) < 0.9:
            return None
        x = np.full(len(genes), np.nan, np.float32)
        for i in present:
            x[i] = np.log2(float(table.get(genes[i], table.get(genes[i].upper(), 0.0))) + 1.0)
        ps = []
        for f in o["folds"]:
            z = (x[f["sel"]] - f["mu"]) / f["sd"]
            z = np.where(np.isnan(z), 0.0, z)
            lg = (z @ f["coef"].T + f["bias"]) / float(f["T"])
            e = np.exp(lg - lg.max()); ps.append(e / e.sum())
        p = np.mean(ps, 0)
        q = float(np.median([float(f["q"]) for f in o["folds"]]))
        cls = o["classes"]
        top = cls[int(np.argmax(p))]
        sset = [c for c, v in zip(cls, p) if v >= 1 - q]
        m = self.origin_metrics
        return {"classes": cls, "probs": [float(v) for v in p], "top": top, "set": sset, "selected_organ": organ, "agrees": top == organ or organ in sset,
                "validation": {k: m.get(k) for k in ("n", "accuracy", "accuracy_ci95", "macro_auroc")} | {"external": m.get("external")}}

    @staticmethod
    def _fuse(st: dict, p_wsi: float | None, p_omics: float) -> dict:
        lg = lambda p: float(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))))
        w_missing = p_wsi is None
        feats = [st["mu"]["wsi"][0] if w_missing else lg(p_wsi), lg(p_omics), float(w_missing), 0.0]
        x = (np.array(feats) - np.array(st["mean"])) / np.array(st["scale"])
        pf = float(1 / (1 + np.exp(-(x @ np.array(st["coef"]) + st["intercept"]))))
        q = float(st["q"])
        in1, in0 = (1 - pf) <= q, pf <= q
        decision = "likely_positive" if in1 and not in0 else "likely_negative" if in0 and not in1 else "abstain"
        return {"probability": pf, "decision": decision, "conformal_q": q, "uses_slide": not w_missing, "auroc_complete_case": st.get("auroc_complete_case")}


_engines: dict[str, OmicsEngine] = {}
_glock = threading.Lock()


def get_omics(key: str) -> OmicsEngine:
    with _glock:
        if key not in _engines:
            e = OmicsEngine(key)
            try:
                e.load()
            except Exception as ex:  # keep the API up
                print("omics engine load failed:", type(ex).__name__, str(ex)[:200], flush=True)
            _engines[key] = e
    return _engines[key]
