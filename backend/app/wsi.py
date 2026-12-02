"""Whole-slide / image-region handling for the CPU serving path.

Mirrors the training-time tiling (0.5 um/px, 224 px tiles, Otsu tissue mask on saturation) but with a small tile
budget so analysis finishes in minutes on a free CPU Space. Pure numpy/Pillow for masking (no scikit-image).
"""
from __future__ import annotations

import hashlib
import io
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
MAX_IMAGE_PX = 120_000_000  # plain PNG/JPEG regions only; whole-slide formats are read tile by tile
TILE, TARGET_MPP = 224, 0.5
SLIDE_EXT = {".svs", ".tif", ".tiff", ".ndpi", ".scn", ".mrxs", ".bif", ".vms", ".vmu", ".dcm"}
IMAGE_EXT = {".png", ".jpg", ".jpeg"}


class SlideError(ValueError):
    pass


def otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values.ravel(), bins=256, range=(0, 255))
    w0 = np.cumsum(hist).astype(float)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * (edges[:-1] + 0.5))
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (m[-1] * w0 - m * w0[-1] / 1.0) ** 2 / (w0 * w1)
    var = np.nan_to_num(var)
    return float(edges[int(np.argmax(var)) + 1])  # upper edge of the best split bin: pixels <= it are background


def tissue_mask(thumb: Image.Image) -> np.ndarray:
    sat = np.asarray(thumb.convert("HSV"))[..., 1]
    return sat > max(otsu(sat), 20)


@dataclass
class TileSet:
    thumb: Image.Image                 # RGB overview for the UI
    coords_l0: list[tuple[int, int]]   # tile origins in level-0 pixels
    tile_l0: float                     # tile edge in level-0 pixels
    dims: tuple[int, int]
    n_tissue: int
    mpp0: float
    read: object                       # callable(xy) -> uint8 [224,224,3]
    close: object


def _select(coords: list, budget: int, seed: str) -> list:
    if len(coords) <= budget:
        return coords
    rng = random.Random(int(hashlib.md5(seed.encode()).hexdigest()[:8], 16))
    return sorted(rng.sample(coords, budget))


def open_slide(path: Path | str, budget: int, mpp_override: float | None = None) -> TileSet:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in SLIDE_EXT:
        try:
            import openslide
        except Exception as e:  # pragma: no cover
            raise SlideError("Whole-slide reading is not available on this server.") from e
        try:
            slide = openslide.OpenSlide(str(path))
        except Exception as e:
            raise SlideError("This file could not be read as a whole-slide image.") from e
        mpp0 = mpp_override or float(slide.properties.get("openslide.mpp-x") or 0)
        if not mpp0:
            mpp0 = 0.25 if slide.properties.get("openslide.objective-power") == "40" else 0.5
        lvl = slide.get_best_level_for_downsample(max(1.0, TARGET_MPP / mpp0))
        ds = slide.level_downsamples[lvl]
        read_px = int(round(TILE * TARGET_MPP / (mpp0 * ds)))
        thumb = slide.get_thumbnail((1400, 1400)).convert("RGB")
        dims = slide.dimensions
        step0 = read_px * ds
        mask = tissue_mask(thumb)
        sx, sy = dims[0] / thumb.size[0], dims[1] / thumb.size[1]
        coords = []
        for y0 in range(0, dims[1] - int(step0), int(step0)):
            for x0 in range(0, dims[0] - int(step0), int(step0)):
                tx0, ty0 = int(x0 / sx), int(y0 / sy)
                tx1, ty1 = max(tx0 + 1, int((x0 + step0) / sx)), max(ty0 + 1, int((y0 + step0) / sy))
                if mask[ty0:ty1, tx0:tx1].mean() >= 0.6:
                    coords.append((x0, y0))
        if not coords:
            slide.close()
            raise SlideError("No tissue was detected in this slide.")
        sel = _select(coords, budget, path.name)

        def read(xy):
            im = slide.read_region(xy, lvl, (read_px, read_px)).convert("RGB")
            return np.asarray(im.resize((TILE, TILE), Image.BILINEAR) if read_px != TILE else im)

        return TileSet(thumb, sel, float(step0), dims, len(coords), mpp0, read, slide.close)

    if ext in IMAGE_EXT:
        mpp0 = mpp_override or 0.5  # unknown for plain images: user-supplied value, default 0.5 um/px
        scale = mpp0 / TARGET_MPP
        try:
            probe = Image.open(path); w0, h0 = probe.size; probe.close()
        except Exception as e:
            raise SlideError("This file could not be read as an image.") from e
        if w0 * h0 > MAX_IMAGE_PX or w0 * h0 * scale * scale > MAX_IMAGE_PX:
            raise SlideError(f"This image is too large to analyse as a plain image ({w0:,} x {h0:,} pixels). Crop a region of interest, or upload the whole-slide file instead.")
        try:
            im = Image.open(path).convert("RGB")
        except Exception as e:
            raise SlideError("This file could not be read as an image.") from e
        if abs(scale - 1) > 1e-3:
            im = im.resize((max(TILE, int(im.width * scale)), max(TILE, int(im.height * scale))), Image.BILINEAR)
        if min(im.size) < TILE:
            raise SlideError("Image is smaller than one 224 px tile at the stated resolution.")
        thumb = im.copy(); thumb.thumbnail((1400, 1400))
        mask = tissue_mask(thumb)
        sx, sy = im.width / thumb.width, im.height / thumb.height
        coords = []
        for y0 in range(0, im.height - TILE + 1, TILE):
            for x0 in range(0, im.width - TILE + 1, TILE):
                tx0, ty0 = int(x0 / sx), int(y0 / sy)
                if mask[ty0:max(ty0 + 1, int((y0 + TILE) / sy)), tx0:max(tx0 + 1, int((x0 + TILE) / sx))].mean() >= 0.6:
                    coords.append((x0, y0))
        if not coords:
            if mask.mean() >= 0.005:
                raise SlideError("Tissue is visible, but it is too small in this image to analyse at the stated pixel size. This looks like a low-resolution overview: "
                                 "upload the whole-slide file, or a higher-magnification region (about 0.5 micrometres per pixel) that is mostly tissue.")
            raise SlideError("No tissue was detected in this image.")
        sel = _select(coords, budget, path.name)
        arr = np.asarray(im)
        return TileSet(thumb, sel, float(TILE), (im.width, im.height), len(coords), mpp0,
                       lambda xy: arr[xy[1]:xy[1] + TILE, xy[0]:xy[0] + TILE], lambda: None)

    raise SlideError("Unsupported file type. Use a whole-slide file (.svs, .tif/.tiff, .ndpi, .scn, .mrxs, DICOM .dcm) or a PNG/JPEG region.")


def jpeg_b64(im: Image.Image, quality: int = 80) -> str:
    import base64
    b = io.BytesIO()
    im.convert("RGB").save(b, format="JPEG", quality=quality)
    return base64.b64encode(b.getvalue()).decode()
