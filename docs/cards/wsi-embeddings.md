---
license: other
license_name: tcga-open-access
pretty_name: MAD-REC Whole-Slide Tile Embeddings
tags:
- computational-pathology
- embeddings
- tcga
- oncology
size_categories:
- 1B<n<10B
---

# MAD-REC Whole-Slide Tile Embeddings

Frozen-encoder tile embeddings and slide thumbnails for open-access TCGA diagnostic (FFPE) whole-slide images of lung
adenocarcinoma (TCGA-LUAD), colorectal adenocarcinoma (TCGA-COAD, TCGA-READ) and pancreatic ductal adenocarcinoma
(TCGA-PAAD). Used to train and evaluate the MAD-REC biomarker heads (research use only).

## Contents
`emb/<patient>__<gdc_file_id>.npz`, one file per slide (one diagnostic slide per patient):

| Key | Shape / type | Description |
|---|---|---|
| `h0` | `[n, 1536]` float16 | H-optimus-0 CLS embeddings (Apache-2.0 encoder) |
| `hb` | `[n, 768]` float16 | Hibou-B pooled embeddings (Apache-2.0 encoder) |
| `xy` | `[n, 2]` int32 | Tile origin in level-0 pixels |
| `thumb` | uint8 JPEG bytes | Slide overview (about 1400 px) used for overlays |
| `meta` | JSON string | scanner mpp, level, tile edge, slide dimensions, tissue-tile count, tiles kept, GDC file id |

`logs/` contains per-run processing logs.

## Processing
* Source slides: NCI Genomic Data Commons open-access SVS files; one diagnostic slide per patient (first by file name).
* Tissue mask: Otsu threshold on the HSV saturation channel of a 1500 px thumbnail; tiles kept when at least 60% tissue.
* Tiles: 224 x 224 px at 0.5 micrometres per pixel (20x); at most 1000-1500 tiles per slide, sampled uniformly at random
  with a seed derived from the file id.
* Encoders run in fp16 autocast; no stain normalisation or augmentation.
* Raw slides are streamed and deleted after embedding; they are not redistributed.

## Intended use and limitations
Research use only. Embeddings inherit the biases of the encoders and of TCGA (surgical resections, mostly US and
European patients, multiple scanning sites). Slides with very few tissue tiles are retained here and filtered during
training (minimum 100 tiles).

## Sources and terms
TCGA data are provided under the NIH/NCI GDC data-access terms for open-access data. Encoders: Hibou-B (histai/hibou-b)
and H-optimus-0 (bioptimus/H-optimus-0), both Apache-2.0.
