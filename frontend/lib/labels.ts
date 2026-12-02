/** Display names for every biomarker / phenotype label the models report (single source of truth for all pages). */
export const LABEL_NAMES: Record<string, string> = {
  // genes (any pathogenic-impact somatic mutation unless stated)
  EGFR_activating: "EGFR activating mutation", KRAS_mut: "KRAS hotspot mutation", KRAS_G12C: "KRAS G12C", NRAS_mut: "NRAS hotspot mutation",
  BRAF_V600E: "BRAF V600E", BRAF_mut: "BRAF mutation", STK11_mut: "STK11 mutation", KEAP1_mut: "KEAP1 mutation", TP53_mut: "TP53 mutation",
  PIK3CA_mut: "PIK3CA mutation", PIK3R1_mut: "PIK3R1 mutation", SMAD4_mut: "SMAD4 mutation", ERBB2_mut: "ERBB2 (HER2) mutation", MET_mut: "MET mutation",
  RBM10_mut: "RBM10 mutation", SMARCA4_mut: "SMARCA4 mutation", NF1_mut: "NF1 mutation", ARID1A_mut: "ARID1A mutation", PTEN_mut: "PTEN mutation",
  APC_mut: "APC mutation", RNF43_mut: "RNF43 mutation", FBXW7_mut: "FBXW7 mutation", TGFBR2_mut: "TGFBR2 mutation", CDKN2A_mut: "CDKN2A mutation",
  BRCA2_mut: "BRCA2 mutation", CDH1_mut: "CDH1 mutation", GATA3_mut: "GATA3 mutation", MAP3K1_mut: "MAP3K1 mutation", KMT2C_mut: "KMT2C mutation",
  ESR1_mut: "ESR1 mutation", SPOP_mut: "SPOP mutation", FOXA1_mut: "FOXA1 mutation", ATM_mut: "ATM mutation", CTNNB1_mut: "CTNNB1 mutation",
  PPP2R1A_mut: "PPP2R1A mutation", POLE_mut: "POLE mutation",
  // genomic phenotypes
  MSI_H: "MSI-high", TMB_high: "Tumour mutational burden ≥ 10 mut/Mb",
  // receptors and subtypes
  ER_positive: "Oestrogen receptor positive", PR_positive: "Progesterone receptor positive", HER2_positive: "HER2 positive", triple_negative: "Triple-negative",
  PAM50_basal: "Basal-like (PAM50)", PAM50_luminal_A: "Luminal A (PAM50)", basal_like: "Basal-like subtype (RNA-defined)",
  subtype_CIN: "Chromosomally unstable subtype", subtype_MSI: "Microsatellite-unstable subtype", subtype_GS: "Genomically stable subtype", subtype_EBV: "EBV-positive subtype",
  subtype_CN_HIGH: "Copy-number-high (serous-like) subtype", subtype_CN_LOW: "Copy-number-low subtype", subtype_POLE: "POLE-ultramutated subtype",
  // morphology and stage
  grade_G3_G4: "High histologic grade (G3–G4)", grade_G3: "High histologic grade (G3)", gleason_8plus: "High-grade (Gleason ≥ 8)", extraprostatic_extension: "Extraprostatic extension (pT3+)",
  lobular_histology: "Lobular histology", mucinous_histology: "Mucinous histology", diffuse_histology: "Diffuse / signet-ring histology", serous_histology: "Serous histology",
  early_stage_I_II: "Early stage (I–II)", N_positive: "Lymph-node involvement (N+)",
};
export const labelName = (k: string) => LABEL_NAMES[k] ?? k.replace(/_/g, " ");
