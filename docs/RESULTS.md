# Measured results

Generated from the published model repository `bhumika-tewari-282006/mad-rec-biomarker-heads` (private). Every number is a logged run: 5-fold patient-level cross-validation with locked folds,
temperature scaling, split-conformal abstention, 95% stratified patient bootstrap intervals. A marker whose lower 95% bound is not above 0.5 is reported as
*no demonstrated signal* and the app offers no inferred finding for it.

## Lung adenocarcinoma (LUAD)

444 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| STK11_mut | 444 (61) | 0.69 [0.61-0.76] | 0.80 [0.74-0.86] | 0.91 [0.88-0.94] | 0.92 [0.87-0.96] (n=206) |
| ERBB2_mut | 444 (9) | 0.67 [0.43-0.84] *no signal* | 0.80 [0.63-0.94] | 0.56 [0.36-0.75] *no signal* | n/a |
| TP53_mut | 444 (220) | 0.70 [0.65-0.75] | 0.76 [0.72-0.81] | 0.85 [0.81-0.88] | 0.84 [0.78-0.89] (n=206) |
| KEAP1_mut | 444 (77) | 0.65 [0.59-0.72] | 0.76 [0.71-0.81] | 0.93 [0.90-0.95] | 0.75 [0.64-0.85] (n=206) |
| EGFR_activating | 444 (41) | 0.69 [0.60-0.77] | 0.74 [0.65-0.83] | 0.93 [0.90-0.96] | 0.80 [0.74-0.87] (n=206) |
| TMB_high | 440 (164) | 0.66 [0.60-0.71] | 0.71 [0.67-0.76] | 0.78 [0.74-0.83] | n/a |
| early_stage_I_II | 438 (351) | 0.60 [0.53-0.66] | 0.68 [0.62-0.74] | 0.56 [0.49-0.63] *no signal* | n/a |
| NF1_mut | 444 (48) | 0.54 [0.47-0.62] *no signal* | 0.67 [0.59-0.74] | 0.57 [0.49-0.65] *no signal* | n/a |
| KRAS_mut | 444 (122) | 0.58 [0.53-0.64] | 0.67 [0.61-0.72] | 0.84 [0.79-0.88] | 0.62 [0.54-0.70] (n=206) |
| SMARCA4_mut | 444 (33) | 0.60 [0.49-0.70] *no signal* | 0.67 [0.57-0.76] | 0.84 [0.75-0.92] | n/a |
| N_positive | 430 (139) | 0.64 [0.58-0.69] | 0.65 [0.60-0.71] | 0.58 [0.52-0.63] | n/a |
| KRAS_G12C | 444 (48) | 0.57 [0.49-0.65] *no signal* | 0.63 [0.54-0.72] | 0.73 [0.65-0.80] | 0.50 [0.40-0.60] (n=206) |
| MET_mut | 444 (14) | 0.61 [0.43-0.77] *no signal* | 0.55 [0.40-0.70] *no signal* | 0.69 [0.52-0.85] | n/a |
| RBM10_mut | 444 (32) | 0.53 [0.44-0.61] *no signal* | 0.53 [0.43-0.61] *no signal* | 0.61 [0.50-0.72] | n/a |
| BRAF_mut | 444 (37) | 0.44 [0.34-0.54] *no signal* | 0.51 [0.41-0.62] *no signal* | 0.61 [0.51-0.71] | n/a |
| PIK3CA_mut | 444 (22) | 0.50 [0.38-0.64] *no signal* | 0.45 [0.34-0.56] *no signal* | 0.65 [0.52-0.76] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| EGFR_activating | 0.73 | 0.93 | 0.91 |
| KRAS_mut | 0.66 | 0.83 | 0.83 |
| KRAS_G12C | 0.61 | 0.72 | 0.67 |
| STK11_mut | 0.79 | 0.92 | 0.90 |
| KEAP1_mut | 0.75 | 0.92 | 0.91 |
| TP53_mut | 0.75 | 0.85 | 0.85 |
| early_stage_I_II | 0.68 | 0.53 | 0.65 |
| BRAF_mut | 0.46 | 0.60 | 0.55 |

## Colorectal adenocarcinoma (CRC)

555 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| MSI_H | 523 (60) | 0.83 [0.77-0.88] | 0.94 [0.91-0.97] | 0.99 [0.98-1.00] | n/a |
| TMB_high | 499 (76) | 0.80 [0.74-0.86] | 0.90 [0.86-0.94] | 0.95 [0.91-0.98] | n/a |
| BRAF_V600E | 555 (47) | 0.74 [0.66-0.82] | 0.89 [0.85-0.93] | 0.98 [0.97-0.99] | n/a |
| RNF43_mut | 555 (61) | 0.76 [0.69-0.82] | 0.87 [0.82-0.92] | 0.92 [0.86-0.96] | n/a |
| mucinous_histology | 525 (54) | 0.72 [0.65-0.80] | 0.84 [0.78-0.89] | 0.86 [0.81-0.90] | n/a |
| TP53_mut | 555 (331) | 0.72 [0.68-0.76] | 0.78 [0.74-0.81] | 0.84 [0.81-0.88] | n/a |
| PTEN_mut | 555 (32) | 0.67 [0.55-0.78] | 0.67 [0.56-0.79] | 0.75 [0.64-0.85] | n/a |
| APC_mut | 555 (410) | 0.66 [0.60-0.71] | 0.67 [0.62-0.72] | 0.77 [0.73-0.82] | n/a |
| SMAD4_mut | 555 (68) | 0.61 [0.55-0.68] | 0.63 [0.57-0.70] | 0.72 [0.66-0.79] | n/a |
| KRAS_mut | 555 (204) | 0.55 [0.49-0.59] *no signal* | 0.62 [0.57-0.67] | 0.83 [0.79-0.86] | n/a |
| ARID1A_mut | 555 (64) | 0.52 [0.43-0.59] *no signal* | 0.62 [0.54-0.70] | 0.77 [0.70-0.82] | n/a |
| FBXW7_mut | 555 (93) | 0.57 [0.50-0.63] *no signal* | 0.61 [0.54-0.68] | 0.85 [0.80-0.89] | n/a |
| NRAS_mut | 555 (32) | 0.60 [0.51-0.69] | 0.61 [0.49-0.71] *no signal* | 0.72 [0.62-0.81] | n/a |
| PIK3CA_mut | 555 (138) | 0.57 [0.51-0.63] | 0.60 [0.54-0.65] | 0.77 [0.72-0.82] | n/a |
| early_stage_I_II | 513 (281) | 0.57 [0.52-0.62] | 0.57 [0.52-0.62] | 0.68 [0.63-0.73] | n/a |
| N_positive | 523 (225) | 0.56 [0.52-0.62] | 0.57 [0.52-0.62] | 0.67 [0.62-0.72] | n/a |
| ERBB2_mut | 555 (18) | 0.61 [0.46-0.76] *no signal* | 0.54 [0.39-0.69] *no signal* | 0.71 [0.57-0.84] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| MSI_H | 0.92 | 0.99 | 0.99 |
| KRAS_mut | 0.63 | 0.82 | 0.81 |
| BRAF_V600E | 0.84 | 0.98 | 0.98 |
| NRAS_mut | 0.61 | 0.70 | 0.69 |
| PIK3CA_mut | 0.56 | 0.76 | 0.74 |
| TP53_mut | 0.75 | 0.84 | 0.84 |
| early_stage_I_II | 0.59 | 0.67 | 0.68 |
| APC_mut | 0.63 | 0.77 | 0.75 |

## Pancreatic ductal adenocarcinoma (PDAC)

310 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| basal_like | 278 (121) | 0.69 [0.62-0.75] | 0.76 [0.69-0.81] | n/a | 0.78 [0.70-0.86] (n=133) |
| TP53_mut | 176 (96) | 0.60 [0.51-0.69] | 0.68 [0.60-0.76] | 0.79 [0.72-0.86] | 0.60 [0.50-0.70] (n=134) |
| KRAS_mut | 176 (103) | 0.56 [0.48-0.65] *no signal* | 0.62 [0.53-0.70] | 0.87 [0.81-0.92] | 0.57 [0.44-0.70] (n=134) |
| grade_G3_G4 | 172 (49) | 0.51 [0.42-0.61] *no signal* | 0.53 [0.43-0.63] *no signal* | 0.53 [0.44-0.62] *no signal* | n/a |
| CDKN2A_mut | 176 (30) | 0.54 [0.41-0.66] *no signal* | 0.48 [0.36-0.61] *no signal* | 0.69 [0.58-0.78] | n/a |
| N_positive | 170 (121) | 0.44 [0.34-0.54] *no signal* | 0.47 [0.38-0.57] *no signal* | 0.48 [0.37-0.58] *no signal* | n/a |
| SMAD4_mut | 176 (36) | 0.52 [0.41-0.62] *no signal* | 0.45 [0.36-0.56] *no signal* | 0.69 [0.59-0.78] | 0.64 [0.52-0.75] (n=134) |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| grade_G3_G4 | 0.58 | 0.49 | 0.57 |
| KRAS_mut | 0.62 | 0.87 | 0.88 |
| TP53_mut | 0.61 | 0.77 | 0.74 |
| SMAD4_mut | 0.34 | 0.66 | 0.60 |
| CDKN2A_mut | 0.38 | 0.63 | 0.61 |
| N_positive | 0.42 | 0.47 | 0.43 |

## Breast carcinoma (BRCA)

369 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| lobular_histology | 329 (50) | 0.89 [0.83-0.94] | 0.95 [0.90-0.98] | 0.92 [0.89-0.94] | n/a |
| CDH1_mut | 369 (47) | 0.85 [0.79-0.91] | 0.90 [0.84-0.95] | 0.88 [0.85-0.91] | n/a |
| PAM50_basal | 349 (60) | 0.86 [0.80-0.91] | 0.90 [0.84-0.95] | n/a | n/a |
| triple_negative | 318 (57) | 0.81 [0.75-0.87] | 0.88 [0.82-0.93] | 0.96 [0.95-0.98] | n/a |
| ER_positive | 352 (265) | 0.81 [0.75-0.87] | 0.87 [0.82-0.91] | 0.95 [0.93-0.97] | n/a |
| PAM50_luminal_A | 349 (177) | 0.80 [0.75-0.84] | 0.86 [0.82-0.89] | n/a | n/a |
| TP53_mut | 369 (125) | 0.80 [0.75-0.85] | 0.84 [0.79-0.88] | 0.93 [0.91-0.94] | n/a |
| PR_positive | 350 (239) | 0.79 [0.74-0.84] | 0.83 [0.79-0.88] | 0.92 [0.90-0.94] | n/a |
| PTEN_mut | 369 (17) | 0.60 [0.47-0.74] *no signal* | 0.66 [0.55-0.77] | 0.62 [0.54-0.70] | n/a |
| HER2_positive | 320 (64) | 0.61 [0.53-0.69] | 0.66 [0.58-0.73] | 0.83 [0.78-0.87] | n/a |
| GATA3_mut | 369 (51) | 0.61 [0.53-0.69] | 0.63 [0.54-0.72] | 0.93 [0.91-0.96] | n/a |
| PIK3CA_mut | 369 (125) | 0.61 [0.54-0.67] | 0.62 [0.57-0.68] | 0.80 [0.77-0.83] | n/a |
| early_stage_I_II | 361 (270) | 0.56 [0.49-0.63] *no signal* | 0.62 [0.55-0.68] | 0.65 [0.61-0.69] | n/a |
| MAP3K1_mut | 369 (35) | 0.60 [0.48-0.71] *no signal* | 0.58 [0.47-0.69] *no signal* | 0.74 [0.68-0.81] | n/a |
| N_positive | 355 (186) | 0.53 [0.46-0.59] *no signal* | 0.57 [0.51-0.63] | 0.60 [0.56-0.64] | n/a |
| KMT2C_mut | 369 (31) | 0.56 [0.46-0.66] *no signal* | 0.48 [0.37-0.58] *no signal* | 0.67 [0.60-0.73] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| ER_positive | 0.86 | 0.92 | 0.92 |
| PR_positive | 0.82 | 0.89 | 0.88 |
| HER2_positive | 0.64 | 0.83 | 0.84 |
| triple_negative | 0.87 | 0.96 | 0.95 |
| lobular_histology | 0.94 | 0.90 | 0.96 |
| PIK3CA_mut | 0.62 | 0.79 | 0.78 |
| TP53_mut | 0.83 | 0.93 | 0.92 |
| CDH1_mut | 0.90 | 0.88 | 0.93 |

## Prostate adenocarcinoma (PRAD)

401 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| gleason_8plus | 401 (151) | 0.86 [0.82-0.89] | 0.83 [0.79-0.88] | 0.84 [0.80-0.88] | n/a |
| extraprostatic_extension | 392 (237) | 0.75 [0.70-0.79] | 0.79 [0.74-0.83] | 0.73 [0.68-0.78] | n/a |
| TP53_mut | 401 (43) | 0.71 [0.63-0.78] | 0.72 [0.64-0.79] | 0.79 [0.73-0.86] | n/a |
| N_positive | 332 (56) | 0.61 [0.54-0.69] | 0.67 [0.59-0.75] | 0.72 [0.64-0.79] | n/a |
| SPOP_mut | 401 (39) | 0.54 [0.45-0.63] *no signal* | 0.64 [0.55-0.73] | 0.95 [0.90-0.99] | n/a |
| FOXA1_mut | 401 (25) | 0.68 [0.55-0.79] | 0.63 [0.52-0.74] | 0.89 [0.82-0.95] | n/a |
| ATM_mut | 401 (16) | 0.48 [0.33-0.65] *no signal* | 0.56 [0.40-0.72] *no signal* | 0.64 [0.46-0.79] *no signal* | n/a |
| PTEN_mut | 401 (13) | 0.55 [0.35-0.71] *no signal* | 0.51 [0.35-0.67] *no signal* | 0.63 [0.45-0.80] *no signal* | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| gleason_8plus | 0.82 | 0.84 | 0.86 |
| extraprostatic_extension | 0.78 | 0.72 | 0.80 |
| SPOP_mut | 0.60 | 0.94 | 0.94 |
| TP53_mut | 0.71 | 0.79 | 0.80 |
| FOXA1_mut | 0.60 | 0.88 | 0.88 |
| ATM_mut | 0.41 | 0.62 | 0.59 |
| N_positive | 0.65 | 0.71 | 0.73 |

## Stomach adenocarcinoma (STAD)

383 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| diffuse_histology | 239 (80) | 0.88 [0.83-0.93] | 0.90 [0.86-0.94] | 0.81 [0.75-0.87] | n/a |
| MSI_H | 379 (61) | 0.75 [0.68-0.82] | 0.90 [0.86-0.93] | 0.97 [0.95-0.99] | n/a |
| subtype_MSI | 332 (59) | 0.72 [0.65-0.79] | 0.88 [0.83-0.92] | n/a | n/a |
| TMB_high | 379 (82) | 0.72 [0.65-0.78] | 0.84 [0.79-0.89] | 0.93 [0.89-0.96] | n/a |
| subtype_CIN | 332 (195) | 0.75 [0.70-0.80] | 0.84 [0.79-0.88] | n/a | n/a |
| subtype_EBV | 332 (27) | 0.74 [0.65-0.83] | 0.83 [0.74-0.90] | n/a | n/a |
| grade_G3 | 374 (228) | 0.81 [0.77-0.85] | 0.82 [0.78-0.86] | 0.73 [0.68-0.78] | n/a |
| PIK3CA_mut | 383 (60) | 0.71 [0.63-0.78] | 0.81 [0.76-0.86] | 0.84 [0.77-0.89] | n/a |
| subtype_GS | 332 (45) | 0.80 [0.73-0.87] | 0.80 [0.71-0.88] | n/a | n/a |
| RNF43_mut | 383 (45) | 0.73 [0.64-0.81] | 0.79 [0.71-0.85] | 0.91 [0.86-0.96] | n/a |
| CDH1_mut | 383 (35) | 0.70 [0.61-0.79] | 0.77 [0.69-0.85] | 0.73 [0.66-0.81] | n/a |
| ARID1A_mut | 383 (99) | 0.62 [0.55-0.69] | 0.73 [0.66-0.79] | 0.85 [0.80-0.90] | n/a |
| KRAS_mut | 383 (29) | 0.58 [0.48-0.70] *no signal* | 0.67 [0.57-0.76] | 0.79 [0.68-0.88] | n/a |
| TP53_mut | 383 (169) | 0.62 [0.56-0.67] | 0.67 [0.61-0.72] | 0.75 [0.70-0.80] | n/a |
| N_positive | 376 (259) | 0.56 [0.50-0.63] *no signal* | 0.58 [0.51-0.64] | 0.62 [0.55-0.68] | n/a |
| early_stage_I_II | 377 (167) | 0.58 [0.53-0.65] | 0.55 [0.49-0.61] *no signal* | 0.59 [0.53-0.65] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| MSI_H | 0.89 | 0.98 | 0.98 |
| diffuse_histology | 0.88 | 0.80 | 0.88 |
| grade_G3 | 0.82 | 0.72 | 0.81 |
| TP53_mut | 0.65 | 0.74 | 0.73 |
| PIK3CA_mut | 0.81 | 0.83 | 0.84 |
| ARID1A_mut | 0.72 | 0.84 | 0.83 |
| KRAS_mut | 0.63 | 0.74 | 0.74 |
| CDH1_mut | 0.74 | 0.69 | 0.74 |

## Endometrial carcinoma (UCEC)

387 patients with an embedded diagnostic slide. Slide heads: gated-attention MIL or mean-pooled logistic regression, whichever has the higher mean cross-validated AUROC (rule fixed in advance).

| Marker | n (pos) | H&E, Hibou-B | H&E, H-optimus-0 | Expression (RNA-seq) | External H&E (frozen) |
|---|---|---|---|---|---|
| serous_histology | 364 (68) | 0.89 [0.84-0.93] | 0.93 [0.89-0.97] | 0.98 [0.96-0.99] | n/a |
| grade_G3 | 387 (212) | 0.89 [0.86-0.92] | 0.92 [0.90-0.95] | 0.91 [0.89-0.94] | n/a |
| subtype_CN_HIGH | 368 (108) | 0.83 [0.79-0.88] | 0.90 [0.87-0.94] | n/a | n/a |
| TP53_mut | 387 (132) | 0.83 [0.78-0.88] | 0.88 [0.84-0.91] | 0.93 [0.90-0.95] | n/a |
| subtype_CN_LOW | 368 (114) | 0.77 [0.71-0.82] | 0.83 [0.78-0.87] | n/a | n/a |
| PTEN_mut | 387 (260) | 0.75 [0.69-0.80] | 0.81 [0.76-0.86] | 0.93 [0.90-0.96] | n/a |
| TMB_high | 376 (137) | 0.68 [0.62-0.73] | 0.78 [0.72-0.83] | 0.94 [0.92-0.97] | n/a |
| CTNNB1_mut | 387 (99) | 0.66 [0.60-0.72] | 0.75 [0.69-0.80] | 0.92 [0.89-0.95] | n/a |
| subtype_MSI | 368 (109) | 0.60 [0.54-0.67] | 0.71 [0.66-0.77] | n/a | n/a |
| MSI_H | 379 (82) | 0.58 [0.50-0.64] | 0.70 [0.64-0.76] | 0.93 [0.90-0.95] | n/a |
| ARID1A_mut | 387 (184) | 0.70 [0.65-0.75] | 0.70 [0.65-0.75] | 0.90 [0.86-0.92] | n/a |
| FBXW7_mut | 387 (79) | 0.52 [0.45-0.60] *no signal* | 0.68 [0.61-0.74] | 0.69 [0.63-0.75] | n/a |
| POLE_mut | 387 (64) | 0.60 [0.52-0.68] | 0.68 [0.60-0.75] | 0.88 [0.84-0.92] | n/a |
| KRAS_mut | 387 (80) | 0.55 [0.48-0.62] *no signal* | 0.66 [0.58-0.72] | 0.83 [0.78-0.88] | n/a |
| PPP2R1A_mut | 387 (57) | 0.65 [0.57-0.73] | 0.63 [0.55-0.70] | 0.76 [0.69-0.81] | n/a |
| subtype_POLE | 368 (37) | 0.58 [0.48-0.67] *no signal* | 0.61 [0.51-0.71] | n/a | n/a |
| PIK3R1_mut | 387 (133) | 0.51 [0.45-0.57] *no signal* | 0.57 [0.52-0.63] | 0.60 [0.55-0.66] | n/a |
| PIK3CA_mut | 387 (190) | 0.51 [0.45-0.57] *no signal* | 0.49 [0.44-0.55] *no signal* | 0.62 [0.57-0.66] | n/a |

Three-modality fusion (complete-case AUROC, patients with slide and expression): 

| Marker | Slide only | Expression only | Fused (dropout-trained) |
|---|---|---|---|
| MSI_H | 0.68 | 0.91 | 0.90 |
| serous_histology | 0.93 | 0.98 | 0.98 |
| grade_G3 | 0.92 | 0.90 | 0.93 |
| TP53_mut | 0.87 | 0.92 | 0.92 |
| PTEN_mut | 0.80 | 0.92 | 0.91 |
| PIK3CA_mut | 0.47 | 0.61 | 0.63 |
| ARID1A_mut | 0.68 | 0.90 | 0.89 |
| CTNNB1_mut | 0.72 | 0.92 | 0.89 |

## Diagnosis checks

| Task | Encoder | n | Accuracy [95% CI] | Macro AUROC | Tissue-source-site baseline (accuracy) | External / held-out collection |
|---|---|---|---|---|---|---|
| origin | hb | 2981 | 0.916 [0.905-0.926] | 0.992 | 0.977 |  |
| origin | h0 | 2981 | 0.942 [0.933-0.950] | 0.996 | 0.977 |  |
| lung | hb | 710 | 0.883 [0.859-0.907] | 0.948 | 0.989 | CPTAC frozen: acc 0.785, AUROC 0.939 (n=335) |
| lung | h0 | 710 | 0.910 [0.889-0.931] | 0.965 | 0.989 | CPTAC frozen: acc 0.824, AUROC 0.978 (n=335) |
| normal | hb | 930 | 0.969 [0.956-0.980] | 0.995 | 0.613 | LSCC 0.99; LUAD 1.00; PDA 0.53; UCEC 0.99 (AUROC, leave-one-collection-out) |
| normal | h0 | 930 | 0.974 [0.962-0.984] | 0.997 | 0.613 | LSCC 1.00; LUAD 1.00; PDA 0.85; UCEC 0.98 (AUROC, leave-one-collection-out) |

Where the tissue-source-site baseline is at least as accurate as the model (tissue of origin and lung adenocarcinoma versus squamous within TCGA), the cross-validated figure
cannot separate morphology from a collection artefact because contributing TCGA sites are largely tumour-type specific; only the external CPTAC figures are claimed as validation.

## Multiple testing

164 of 184 organ x modality x marker tests keep AUROC > 0.5 after Benjamini-Hochberg correction at 5% (one-sided stratified patient-level bootstrap (B=2000) for AUROC > 0.5; Benjamini-Hochberg across all 184 tests).

## Leakage audit

```
{
 "n_patients": 4030,
 "organs": {
  "LUAD": 467,
  "CRC": 568,
  "PDAC": 312,
  "BRCA": 939,
  "PRAD": 401,
  "STAD": 407,
  "UCEC": 471,
  "LUSC": 465
 },
 "violations": [],
 "passed": true
}
```

Generated 2026-11-18 from the model repository.
