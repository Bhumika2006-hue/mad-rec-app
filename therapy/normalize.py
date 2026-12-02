"""Map free-form molecular findings onto the canonical alteration classes used by the therapy KG.

The mapping is deliberately conservative: anything that cannot be mapped with confidence yields no
class, so it can never trigger a drug match. Unmapped findings are reported back to the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CONFIRMING_ASSAYS = {"NGS_DNA", "NGS_RNA", "PCR", "FISH", "IHC", "MSI_PCR", "GERMLINE", "PSMA_PET"}
# Codons whose substitutions define "RAS mutant" for anti-EGFR antibody exclusion in CRC.
RAS_CODONS = {"KRAS": {12, 13, 59, 61, 117, 146}, "NRAS": {12, 13, 59, 61, 117, 146}}

_EX19 = re.compile(r"(exon\s*19\s*del|ex19del|del\s*19|e746_a750del|l747_\w*del|e746_\w*del|l747_p753del|746_750del)", re.I)
_AA = re.compile(r"^(?:p\.)?([A-Z])(\d+)([A-Z*]|fs|del|ins)?", re.I)


@dataclass(frozen=True)
class Finding:
    gene: str                      # HGNC symbol, upper case
    alteration: str                # free text: "L858R", "fusion", "amplification", "MSI-H", "exon 14 skipping"
    assay: str = "UNKNOWN"         # NGS_DNA | NGS_RNA | PCR | FISH | IHC | MSI_PCR | GERMLINE | MODEL
    source: str = "reported"       # "reported" (wet-lab) or "model" (MAD-REC inference)

    @property
    def confirmed(self) -> bool:
        return self.source == "reported" and self.assay in CONFIRMING_ASSAYS


def classes_for(f: Finding) -> set[str]:
    g, a = f.gene.upper().strip(), f.alteration.strip()
    a = re.sub(rf"^{re.escape(g)}[\s:_/]+(?=\S)", "", a, flags=re.I).strip() or f.alteration.strip()   # "EGFR L858R" -> "L858R"
    al = a.lower()
    out: set[str] = set()
    if g == "EGFR":
        if _EX19.search(a):
            out.add("EGFR_ex19del")
        if re.fullmatch(r"(p\.)?l858r", al):
            out.add("EGFR_L858R")
        if re.fullmatch(r"(p\.)?t790m", al):
            out.add("EGFR_T790M")
        if re.search(r"ex(on)?\s*20\s*ins|ex20ins|(a767|s768|d770|n771|h773|v769)\w*ins|insertion.*exon\s*20", al):
            out.add("EGFR_ex20ins")
        if re.fullmatch(r"(p\.)?c797s", al):
            out.add("EGFR_C797S_resistance")
    elif g == "KRAS":
        if re.fullmatch(r"(p\.)?g12c", al):
            out.add("KRAS_G12C")
        m = _AA.match(a)
        if m and int(m.group(2)) in RAS_CODONS["KRAS"] and m.group(3):
            out.add("KRAS_mutant_codon")
    elif g == "NRAS":
        m = _AA.match(a)
        if m and int(m.group(2)) in RAS_CODONS["NRAS"] and m.group(3):
            out.add("NRAS_mutant_codon")
    elif g == "BRAF":
        if re.fullmatch(r"(p\.)?v600e", al):
            out.add("BRAF_V600E")
    elif g == "MET":
        if re.search(r"exon\s*14|ex14|met\s*ex14|splice", al):
            out.add("MET_ex14skip")
        if re.search(r"overexpress|ihc", al):
            out.add("MET_overexpression")
    elif g in {"ALK", "ROS1", "RET", "NRG1"}:
        if re.search(r"fusion|rearrang|translocation|-", al):
            out.add(f"{g}_fusion")
    elif g in {"NTRK1", "NTRK2", "NTRK3"}:
        if re.search(r"fusion|rearrang|translocation|-", al):
            out.add("NTRK_fusion")
    elif g in {"ERBB2", "HER2"}:
        low = re.search(r"her2[- ]?low|ihc\s*(1\+|2\+)|\b(1|2)\+", al)
        neg = re.search(r"negative|non-?amplified|ihc\s*0|\b0\b", al) and not re.search(r"positive", al)
        if re.search(r"amplif|ish[- ]?pos|fish[- ]?pos|positive", al) and not neg and not low:
            out.add("ERBB2_amplification")
        if re.search(r"ihc\s*3\+?|\b3\+", al):
            out.add("HER2_IHC3plus")
        if low and not re.search(r"ish[- ]?pos|amplified", al):
            out.add("HER2_low")
        if neg or (low and not re.search(r"ish[- ]?pos|amplified", al)):
            out.add("HER2_negative")
        if re.search(r"exon\s*20|ins|mutation|^p\.|^[a-z]\d+[a-z]", al) and not re.search(r"amplif|ihc|positive|negative", al):
            out.add("ERBB2_mutation")
    elif g in {"ER", "ESR1", "PR", "PGR", "HR"}:
        if g in {"ESR1"} and re.fullmatch(r"(p\.)?(y537[nsc]|d538g|e380q|l536[hqpr]|s463p)", al):
            out.add("ESR1_mutation")
        elif re.search(r"positive|\+|expressed|>=?\s*1\s*%", al) and not re.search(r"negative|\bneg\b", al):
            out.add("HR_positive")
    elif g == "PIK3CA":
        if re.fullmatch(r"(p\.)?(e542k|e545[kadg]|q546[kre]|h1047[rly]|c420r|n345k|g1049[rs]|m1043[iv])", al):
            out.add("PIK3CA_mutation")
    elif g == "AKT1":
        if re.fullmatch(r"(p\.)?e17k", al):
            out.add("AKT1_E17K")
    elif g == "PTEN":
        if re.search(r"loss|deletion|truncat|frameshift|nonsense|deleterious|pathogenic|inactivat", al):
            out.add("PTEN_alteration")
    elif g in {"BRCA1", "BRCA2"}:
        path = re.search(r"pathogenic|deleterious|mutation|variant|germline|loss|frameshift|nonsense|truncat|splice|deletion|inactivat|biallelic|lof", al)
        if f.assay == "GERMLINE" and path:
            out.add("BRCA_germline")
        if path and f.assay in {"GERMLINE", "NGS_DNA"}:
            out.add("BRCA_alteration"); out.add("HRR_alteration")
    elif g in {"ATM", "PALB2", "CDK12", "CHEK2", "FANCA", "RAD51B", "RAD51C", "RAD51D", "RAD54L", "BARD1", "BRIP1", "CHEK1", "FANCL", "PPP2R2A"}:
        if re.search(r"pathogenic|likely pathogenic|deleterious|mutation|variant|loss", al) and f.assay in {"GERMLINE", "NGS_DNA"}:
            out.add("HRR_alteration")
    elif g in {"PSMA", "FOLH1"}:
        if re.search(r"positive|avid|uptake", al) and not re.search(r"negative", al):
            out.add("PSMA_positive")
    elif g in {"CLDN18", "CLDN18.2"}:
        if re.search(r"positive|>=?\s*75|expressed|2\+|3\+", al) and not re.search(r"negative", al):
            out.add("CLDN18_2_positive")
    elif g == "TMB":
        m = re.search(r"(\d+(?:\.\d+)?)", al)
        if re.search(r"high|tmb-h", al) or (m and float(m.group(1)) >= 10.0):
            out.add("TMB_high")
    elif g in {"MSI", "MMR", "MLH1", "MSH2", "MSH6", "PMS2"}:
        if re.search(r"msi-?h|microsatellite instab|high", al) and "stable" not in al:
            out.add("MSI_H")
        if re.search(r"dmmr|deficient|loss", al):
            out.add("dMMR")
    return out


def derive_triple_negative(findings: list[Finding], organ: str) -> set[str]:
    """TNBC is asserted only when ER, PR and HER2 were each reported negative by a confirming assay (never from missing data)."""
    if organ != "BRCA":
        return set()
    neg = {"ER": False, "PR": False, "HER2": False}
    for f in findings:
        if not f.confirmed:
            continue
        g, al = f.gene.upper(), f.alteration.lower()
        if g in {"ER", "ESR1"} and re.search(r"negative|\bneg\b|^-$", al) and not re.search(r"positive", al):
            neg["ER"] = True
        if g in {"PR", "PGR"} and re.search(r"negative|\bneg\b|^-$", al) and not re.search(r"positive", al):
            neg["PR"] = True
        if g in {"ERBB2", "HER2"} and "HER2_negative" in classes_for(f):
            neg["HER2"] = True
    return {"TNBC"} if all(neg.values()) else set()


def derive_wildtype(findings: list[Finding], organ: str, tested_genes: set[str]) -> set[str]:
    """RAS_WT may only be asserted when KRAS and NRAS were both reported as tested with a confirming assay
    and no RAS-mutant finding exists. Never inferred from absence of data."""
    if organ != "CRC":
        return set()
    if {"KRAS", "NRAS"} <= tested_genes:
        mutant = any({"KRAS_mutant_codon", "NRAS_mutant_codon"} & classes_for(f) for f in findings if f.confirmed)
        if not mutant:
            return {"RAS_WT"}
    return set()
