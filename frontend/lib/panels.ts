import type { Assay, Organ } from "./types";

export const ORGANS: { id: Organ; name: string; short: string }[] = [
  { id: "LUAD", name: "Lung adenocarcinoma", short: "Lung" },
  { id: "CRC", name: "Colorectal adenocarcinoma", short: "Colorectal" },
  { id: "PDAC", name: "Pancreatic ductal adenocarcinoma", short: "Pancreatic" },
  { id: "BRCA", name: "Breast carcinoma (invasive, adenocarcinoma NST)", short: "Breast" },
  { id: "PRAD", name: "Prostate adenocarcinoma", short: "Prostate" },
  { id: "STAD", name: "Gastric / GEJ adenocarcinoma", short: "Gastric" },
  { id: "UCEC", name: "Endometrial carcinoma", short: "Endometrial" },
];

// Mirrors therapy/engine.py PANEL: the minimum biomarker panel considered per organ.
export const PANEL: Record<Organ, string[]> = {
  LUAD: ["EGFR", "ALK", "ROS1", "BRAF", "MET", "RET", "KRAS", "ERBB2", "NTRK1", "NRG1"],
  CRC: ["KRAS", "NRAS", "BRAF", "MSI", "ERBB2", "NTRK1"],
  PDAC: ["BRCA1", "BRCA2", "KRAS", "NRG1", "NTRK1", "MSI", "BRAF"],
  BRCA: ["ER", "PR", "HER2", "PIK3CA", "ESR1", "BRCA1", "BRCA2", "AKT1", "PTEN", "MSI", "NTRK1"],
  PRAD: ["BRCA1", "BRCA2", "ATM", "PALB2", "CDK12", "PSMA", "MSI", "TMB"],
  STAD: ["HER2", "CLDN18", "MSI", "TMB", "NTRK1"],
  UCEC: ["MSI", "MMR", "HER2", "TMB", "NTRK1"],
};

export const ALTERATION_HINTS: Record<string, string[]> = {
  EGFR: ["L858R", "Exon 19 deletion", "T790M", "Exon 20 insertion", "C797S"],
  KRAS: ["G12C", "G12D", "G12V", "G13D", "Q61H"],
  NRAS: ["Q61K", "Q61R", "G12D"],
  BRAF: ["V600E"],
  ALK: ["fusion"], ROS1: ["fusion"], RET: ["fusion"], NRG1: ["fusion"], NTRK1: ["fusion"], NTRK2: ["fusion"], NTRK3: ["fusion"],
  MET: ["Exon 14 skipping", "overexpression"],
  ERBB2: ["amplification", "IHC 3+", "mutation"],
  MSI: ["MSI-H"], MMR: ["dMMR"],
  BRCA1: ["pathogenic variant"], BRCA2: ["pathogenic variant"],
  HER2: ["IHC 3+", "IHC 0", "IHC 1+", "IHC 2+, ISH negative", "amplification", "negative"],
  ER: ["positive", "negative"], PR: ["positive", "negative"],
  PIK3CA: ["H1047R", "E545K", "E542K"], ESR1: ["Y537S", "D538G"], AKT1: ["E17K"], PTEN: ["loss"],
  ATM: ["pathogenic variant"], PALB2: ["pathogenic variant"], CDK12: ["pathogenic variant"],
  PSMA: ["PSMA-positive (PET)"], CLDN18: ["positive (IHC)"], TMB: ["14 mut/Mb", "high"],
};

export const ASSAYS: { id: Assay; label: string }[] = [
  { id: "NGS_DNA", label: "DNA sequencing (NGS)" },
  { id: "NGS_RNA", label: "RNA sequencing (NGS)" },
  { id: "PCR", label: "PCR (targeted test)" },
  { id: "FISH", label: "FISH" },
  { id: "IHC", label: "Immunohistochemistry" },
  { id: "MSI_PCR", label: "MSI PCR panel" },
  { id: "GERMLINE", label: "Germline test" },
  { id: "PSMA_PET", label: "PSMA PET imaging" },
];

export const GENE_RE = /^[A-Za-z0-9-]{1,12}$/;

export const ORGAN_NAME: Record<string, string> = {
  LUAD: "Lung adenocarcinoma", CRC: "Colorectal adenocarcinoma", PDAC: "Pancreatic ductal adenocarcinoma", BRCA: "Breast carcinoma",
  PRAD: "Prostate adenocarcinoma", STAD: "Gastric / GEJ adenocarcinoma", UCEC: "Endometrial carcinoma", LUSC: "Lung squamous cell carcinoma",
};
