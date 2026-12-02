"""Extract nodule-centred CT crops with radiologist malignancy ratings from LIDC-IDRI (via IDC, no login).

Per patient: CT series + per-reader nodule SEG + per-reader SR. The SR gives the 1-5 malignancy rating and
references the SEG; the SEG gives the nodule mask (-> centroid in patient coordinates). Annotations of the same
nodule by different readers are clustered by centroid distance; the label is the MEDIAN rating over >=2 readers.
Label meaning: radiologist-rated suspicion of malignancy (1 highly unlikely ... 5 highly suspicious), NOT pathology.

Crops: 64x64x64 voxels at 1 mm isotropic, HU clipped to [-1000, 400], int16. Output npz per patient.
Usage: python extract_lidc.py --out DIR [--shard I --nshards N] [--limit K] [--hf-repo owner/name]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pydicom
from scipy.ndimage import map_coordinates

CROP, SPACING = 64, 1.0
HU_LO, HU_HI = -1000, 400


def load_ct(files: list[str]):
    ds = [pydicom.dcmread(f) for f in files]
    ds = [d for d in ds if hasattr(d, "ImagePositionPatient")]
    ds.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    zs = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0)) for d in ds])
    ps = [float(v) for v in ds[0].PixelSpacing]
    dz = float(np.median(np.diff(zs))) if len(zs) > 1 else 1.0
    origin = np.array([float(ds[0].ImagePositionPatient[0]), float(ds[0].ImagePositionPatient[1]), zs[0]])
    return vol, zs, np.array([ps[1], ps[0], dz]), origin  # spacing in (x, y, z) mm


def seg_centroid(path: str, zs: np.ndarray, spacing: np.ndarray, origin: np.ndarray):
    d = pydicom.dcmread(path)
    arr = d.pixel_array
    if arr.ndim == 2:
        arr = arr[None]
    pts, vox = [], 0
    for i in range(arr.shape[0]):
        m = arr[i] > 0
        if not m.any():
            continue
        z = float(d.PerFrameFunctionalGroupsSequence[i].PlanePositionSequence[0].ImagePositionPatient[2])
        yy, xx = np.nonzero(m)
        pts.append(np.stack([origin[0] + xx * spacing[0], origin[1] + yy * spacing[1], np.full(len(xx), z)], 1))
        vox += int(m.sum())
    if not pts:
        return None
    P = np.concatenate(pts)
    ext = P.max(0) - P.min(0)
    return {"center_mm": P.mean(0), "diameter_mm": float(max(ext[0], ext[1])), "sop": str(d.SOPInstanceUID)}


def sr_rating(path: str):
    d = pydicom.dcmread(path)
    out = {"malignancy": None, "ref_seg_sop": None}

    def walk(seq):
        for it in seq:
            cn = it.ConceptNameCodeSequence[0].CodeMeaning if "ConceptNameCodeSequence" in it else ""
            if it.ValueType == "CODE" and cn == "Malignancy":
                m = re.match(r"(\d)", it.ConceptCodeSequence[0].CodeMeaning)
                out["malignancy"] = int(m.group(1)) if m else None
            if it.ValueType == "IMAGE" and cn == "Referenced Segment" and "ReferencedSOPSequence" in it:
                out["ref_seg_sop"] = str(it.ReferencedSOPSequence[0].ReferencedSOPInstanceUID)
            if "ContentSequence" in it:
                walk(it.ContentSequence)
    walk(d.ContentSequence)
    return out


def crop(vol, spacing, origin, zs, center_mm):
    h = (CROP - 1) / 2.0 * SPACING
    g = np.arange(CROP) * SPACING - h
    gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")  # (x,y,z) offsets in mm
    X, Y, Z = center_mm[0] + gx, center_mm[1] + gy, center_mm[2] + gz
    ix = (X - origin[0]) / spacing[0]; iy = (Y - origin[1]) / spacing[1]
    iz = np.interp(Z, zs, np.arange(len(zs)))                      # handles non-uniform slice positions
    out = map_coordinates(vol, [iz, iy, ix], order=1, mode="constant", cval=HU_LO)
    return np.clip(out, HU_LO, HU_HI).astype(np.int16)             # axes (x,y,z) -> stored as (z,y,x)-like volume


def cluster(items: list[dict], radius_mm: float = 8.0):
    groups: list[list[dict]] = []
    for it in items:
        for g in groups:
            if min(np.linalg.norm(it["center_mm"] - o["center_mm"]) for o in g) < radius_mm:
                g.append(it); break
        else:
            groups.append([it])
    return groups


def process_patient(client, pid: str, ct_uid: str, seg_uids: list[str], sr_uids: list[str], work: Path):
    dl = work / pid
    dl.mkdir(parents=True, exist_ok=True)
    client.download_from_selection(seriesInstanceUID=[ct_uid] + seg_uids + sr_uids, downloadDir=str(dl), quiet=True, show_progress_bar=False)
    by_uid: dict[str, list[str]] = {}
    for f in glob.glob(str(dl / "**/*.dcm"), recursive=True):
        by_uid.setdefault(os.path.basename(os.path.dirname(f)).split("_")[-1], []).append(f)  # folder is <Modality>_<SeriesUID>
    ct_files = by_uid.get(ct_uid, [])
    if not ct_files:
        raise RuntimeError(f"CT series not found after download; got folders {list(by_uid)[:3]}")
    vol, zs, spacing, origin = load_ct(ct_files)
    segs = {}
    for u in seg_uids:
        for f in by_uid.get(u, []):
            c = seg_centroid(f, zs, spacing, origin)
            if c:
                segs[c["sop"]] = c
    items = []
    for u in sr_uids:
        for f in by_uid.get(u, []):
            r = sr_rating(f)
            if r["malignancy"] and r["ref_seg_sop"] in segs:
                items.append({**segs[r["ref_seg_sop"]], "malignancy": r["malignancy"]})
    print(f"   {pid}: ct_slices={len(ct_files)} seg_found={len(segs)} sr_rated={len(items)}", flush=True)
    crops, meta = [], []
    for g in cluster(items):
        if len(g) < 2:
            continue  # LIDC convention: nodules marked by >= 2 readers
        c = np.mean([x["center_mm"] for x in g], 0)
        ratings = [x["malignancy"] for x in g]
        crops.append(crop(vol, spacing, origin, zs, c))
        meta.append({"patient": pid, "n_readers": len(g), "median_malignancy": float(np.median(ratings)), "ratings": ratings,
                     "diameter_mm": float(np.mean([x["diameter_mm"] for x in g])), "center_mm": [float(v) for v in c],
                     "spacing_mm": [float(v) for v in spacing]})
    shutil.rmtree(dl, ignore_errors=True)
    return crops, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--max-hours", type=float, default=11.0)
    a = ap.parse_args()
    from idc_index import IDCClient
    client = IDCClient()
    q = client.sql_query("SELECT PatientID, Modality, SeriesInstanceUID, instanceCount FROM index WHERE collection_id='lidc_idri'")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    api = None
    done: set[str] = set()
    if a.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(a.hf_repo, repo_type="dataset", private=True, exist_ok=True)
        done = {Path(f).stem for f in api.list_repo_files(a.hf_repo, repo_type="dataset") if f.startswith("crops/")}
    patients = sorted(q.PatientID.unique())
    patients = [p for i, p in enumerate(patients) if i % a.nshards == a.shard]
    if a.limit:
        patients = patients[: a.limit]
    t0, n_ok, pending = time.time(), 0, 0
    work = Path(tempfile.mkdtemp(prefix="lidc_"))
    (out / "crops").mkdir(exist_ok=True)
    for pid in patients:
        if pid in done or time.time() - t0 > a.max_hours * 3600:
            continue
        sub = q[q.PatientID == pid]
        cts = sub[sub.Modality == "CT"].sort_values("instanceCount", ascending=False)
        if cts.empty:
            continue
        try:
            crops, meta = process_patient(client, pid, cts.SeriesInstanceUID.iloc[0], list(sub[sub.Modality == "SEG"].SeriesInstanceUID),
                                          list(sub[sub.Modality == "SR"].SeriesInstanceUID), work)
        except Exception as e:
            print("FAILED", pid, repr(e)[:160], flush=True); continue
        if crops:
            np.savez_compressed(out / "crops" / f"{pid}.npz", crops=np.stack(crops), meta=json.dumps(meta))
            n_ok += 1; pending += 1
        print(f"ok {pid} nodules={len(crops)} ({time.time()-t0:.0f}s)", flush=True)
        if api and pending >= 10:
            api.upload_folder(repo_id=a.hf_repo, repo_type="dataset", folder_path=str(out), commit_message="crops"); pending = 0
    if api and pending:
        api.upload_folder(repo_id=a.hf_repo, repo_type="dataset", folder_path=str(out), commit_message="crops")
    print(f"done patients_with_nodules={n_ok} total_s={time.time()-t0:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
