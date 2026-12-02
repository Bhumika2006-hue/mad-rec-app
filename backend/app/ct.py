"""CT volume handling and nodule scoring for the CPU serving path.

Flow: upload a DICOM series (.zip) or NIfTI (.nii/.nii.gz) -> volume kept in memory (TTL) -> the user scrolls to the
nodule and clicks -> a 64 mm cube is cropped around the click (1 mm isotropic, HU clipped to [-1000, 400]) and
scored by the trained 3D CNN ensemble with calibrated probability and conformal abstention.
Nothing is written to disk; archives are read in memory with strict size and member-count limits.
"""
from __future__ import annotations

import gzip
import io
import os
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass

import numpy as np
from PIL import Image

MAX_MEMBERS, MAX_UNCOMPRESSED = 1500, 1_800_000_000
CROP = 64
TTL = 1500.0
HU_LO, HU_HI = -1000.0, 400.0


class CtError(ValueError):
    pass


@dataclass
class Volume:
    vol: np.ndarray          # int16 [z, y, x]
    spacing: np.ndarray      # (x, y, z) mm
    zs: np.ndarray           # slice positions mm
    created: float
    modality_note: str = ""


_STORE: dict[str, Volume] = {}
_LOCK = threading.Lock()


def _gc():
    now = time.time()
    for k in [k for k, v in _STORE.items() if now - v.created > TTL]:
        _STORE.pop(k, None)


def _read_dicom_zip(data: bytes) -> Volume:
    import pydicom
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise CtError("This is not a valid zip archive.") from e
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > MAX_MEMBERS:
        raise CtError(f"Archive has too many files ({len(infos)}). Upload a single CT series.")
    if sum(i.file_size for i in infos) > MAX_UNCOMPRESSED:
        raise CtError("Archive is too large once extracted.")
    slices = []
    for i in infos:
        try:
            ds = pydicom.dcmread(io.BytesIO(zf.read(i)), force=True)
            if getattr(ds, "Modality", "") != "CT" or not hasattr(ds, "PixelData") or not hasattr(ds, "ImagePositionPatient"):
                continue
            slices.append(ds)
        except Exception:
            continue
    if len(slices) < 20:
        raise CtError("No CT series with at least 20 slices was found in the archive.")
    # keep the largest series (a study can contain scouts / multiple reconstructions)
    by = {}
    for s in slices:
        by.setdefault(str(getattr(s, "SeriesInstanceUID", "")), []).append(s)
    series = max(by.values(), key=len)
    series.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    zs = np.array([float(d.ImagePositionPatient[2]) for d in series])
    if len(zs) < 20 or np.ptp(zs) <= 0:
        raise CtError("Could not determine slice positions for this series.")
    dz = float(np.median(np.diff(zs)))
    if not (0.3 <= abs(dz) <= 8):
        raise CtError(f"Unsupported slice spacing ({dz:.1f} mm).")
    rows, cols = int(series[0].Rows), int(series[0].Columns)
    if max(rows, cols) > 1024:
        raise CtError("Slice dimensions are larger than supported.")
    vol = np.empty((len(series), rows, cols), dtype=np.int16)
    for k, d in enumerate(series):
        arr = d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0))
        vol[k] = np.clip(arr, -1024, 3071).astype(np.int16)
    ps = [float(v) for v in series[0].PixelSpacing]
    return Volume(vol, np.array([ps[1], ps[0], dz]), zs, time.time())


def _read_nifti(data: bytes, name: str) -> Volume:
    import nibabel as nib
    if name.endswith(".gz"):
        try:
            data = gzip.decompress(data)
        except OSError as e:
            raise CtError("Could not decompress this NIfTI file.") from e
    try:
        img = nib.Nifti1Image.from_bytes(data)
    except Exception as e:
        raise CtError("Could not read this NIfTI file.") from e
    img = nib.as_closest_canonical(img)                     # RAS+: axes (x, y, z)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 20:
        raise CtError("Expected a 3D CT volume with at least 20 slices.")
    sp = np.array(img.header.get_zooms()[:3], dtype=float)
    vol = np.transpose(arr, (2, 1, 0))[:, ::-1, ::-1]       # -> [z, y, x] in DICOM/radiological display order (anterior up)
    vol = np.clip(vol, -1024, 3071).astype(np.int16)
    return Volume(vol, sp, np.arange(vol.shape[0]) * sp[2], time.time())


def load_upload(data: bytes, filename: str) -> tuple[str, dict]:
    _gc()
    low = filename.lower()
    if low.endswith(".zip"):
        v = _read_dicom_zip(data)
    elif low.endswith(".nii") or low.endswith(".nii.gz"):
        v = _read_nifti(data, low)
    else:
        raise CtError("Upload a DICOM series as .zip, or a NIfTI file (.nii / .nii.gz).")
    if float(v.vol.mean()) > 300 or float(v.vol.min()) > -300:
        raise CtError("This does not look like a chest CT in Hounsfield units.")
    cid = uuid.uuid4().hex
    with _LOCK:
        if len(_STORE) >= 3:                                # bound memory on the free Space
            oldest = min(_STORE, key=lambda k: _STORE[k].created)
            _STORE.pop(oldest, None)
        _STORE[cid] = v
    z, y, x = v.vol.shape
    return cid, {"slices": z, "height": y, "width": x, "spacing_mm": [round(float(s), 3) for s in v.spacing]}


def get_volume(cid: str) -> Volume:
    v = _STORE.get(cid)
    if not v:
        raise CtError("This CT session has expired. Please upload the scan again.")
    return v


def slice_png(cid: str, k: int, level: float = -600, width: float = 1500) -> bytes:
    v = get_volume(cid)
    if not 0 <= k < v.vol.shape[0]:
        raise CtError("Slice index out of range.")
    lo, hi = level - width / 2, level + width / 2
    img = np.clip((v.vol[k].astype(np.float32) - lo) / (hi - lo), 0, 1)
    b = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(b, format="PNG", compress_level=3)
    return b.getvalue()


def crop_at(cid: str, x: int, y: int, z: int) -> np.ndarray:
    """64^3 crop at 1 mm isotropic around voxel (x, y, z), HU clipped to [-1000, 400]."""
    from scipy.ndimage import map_coordinates
    v = get_volume(cid)
    nz, ny, nx = v.vol.shape
    if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
        raise CtError("The selected point is outside the volume.")
    h = (CROP - 1) / 2.0
    g = np.arange(CROP) - h
    gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
    ix = x + gx / v.spacing[0]
    iy = y + gy / v.spacing[1]
    iz = z + gz / abs(v.spacing[2])
    out = map_coordinates(v.vol.astype(np.float32), [iz, iy, ix], order=1, mode="constant", cval=HU_LO)
    return np.clip(out, HU_LO, HU_HI).astype(np.int16)


def crop_preview(c: np.ndarray) -> list[str]:
    """Axial, coronal and sagittal mid-planes of the crop (axes are x, y, z) as base64 PNGs for the UI."""
    import base64
    m = CROP // 2
    outs = []
    for plane in (c[:, :, m].T, c[:, m, :].T, c[m].T):
        img = np.clip((plane.astype(np.float32) - HU_LO) / (HU_HI - HU_LO), 0, 1)
        b = io.BytesIO()
        Image.fromarray((img * 255).astype(np.uint8)).resize((192, 192), Image.BILINEAR).save(b, format="PNG")
        outs.append(base64.b64encode(b.getvalue()).decode())
    return outs


def region_note(mean_hu: float) -> str | None:
    """Warn when the selected crop does not look like lung parenchyma (which averages roughly -850 to -300 HU)."""
    if mean_hu > -150 or mean_hu < -950:
        return ("The selected region does not look like lung tissue (soft tissue, bone, or air outside the body). "
                "Click on a nodule inside the lung parenchyma.")
    return None
