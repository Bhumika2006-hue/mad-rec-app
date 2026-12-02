---
license: cc-by-3.0
pretty_name: MAD-REC LIDC-IDRI Nodule Crops
tags:
- medical-imaging
- ct
- lung-nodules
- lidc-idri
size_categories:
- 1K<n<10K
---

# MAD-REC LIDC-IDRI Nodule Crops

Nodule-centred CT crops with radiologist malignancy ratings, derived from the LIDC-IDRI collection (via the NCI Imaging
Data Commons) for training a lung-nodule suspicion model (research use only).

## Contents
`crops/<patient>.npz` with `crops` (`[n, 64, 64, 64]` int16, Hounsfield units clipped to [-1000, 400], 1 mm isotropic,
axes x, y, z) and `meta` (JSON list, one entry per nodule): `patient`, `n_readers`, `median_malignancy`, `ratings`,
`diameter_mm`, `center_mm`, `spacing_mm`.

## Construction
* Per reader and nodule, the DICOM SR provides the 1-5 malignancy rating and references a DICOM SEG mask; the SEG centroid
  gives the nodule centre in patient coordinates.
* Annotations of the same nodule by different readers are merged by centroid distance (< 8 mm); nodules marked by fewer than
  two readers are dropped (LIDC convention). The label is the median rating.
* Crops are resampled with trilinear interpolation around the mean centroid.

## Important note on the label
The rating is a **radiologist's subjective suspicion of malignancy**, not a pathology result. Ratings correlate strongly with
nodule size. Models trained on these labels should be compared with a size-only baseline.

## Source and licence
LIDC-IDRI (The Cancer Imaging Archive, CC BY 3.0), accessed through the NCI Imaging Data Commons. Cite: Armato et al.,
Medical Physics 2011 (LIDC-IDRI). Contains no direct identifiers.
