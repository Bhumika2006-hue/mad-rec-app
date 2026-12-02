"""Safety tests for the deterministic therapy engine. Require therapy/snapshots/kg.sqlite (built by build_kg.py)."""
import sqlite3
from pathlib import Path

import pytest

from therapy.engine import DEFAULT_DB, TherapyEngine
from therapy.normalize import Finding, classes_for

pytestmark = pytest.mark.skipif(not Path(DEFAULT_DB).exists(), reason="KG snapshot not built")


@pytest.fixture(scope="module")
def eng():
    return TherapyEngine()


def drugs(rep):
    return {o.drug for o in rep.options}


def test_confirmed_egfr_l858r_gets_osimertinib_with_label_citation(eng):
    rep = eng.recommend("LUAD", [Finding("EGFR", "L858R", "NGS_DNA")])
    assert any("osimertinib" in d for d in drugs(rep))
    o = next(o for o in rep.options if o.approval_id == "osimertinib_egfr_common")
    assert o.label_url.startswith("https://dailymed") and "egfr" in o.indication_excerpt.lower()


def test_model_inferred_finding_never_yields_a_drug(eng):
    rep = eng.recommend("LUAD", [Finding("EGFR", "L858R", "MODEL", source="model")])
    assert rep.options == []
    assert any(r["gene"] == "EGFR" for r in rep.reflex_plan)
    assert rep.tier_b_findings and rep.tier_b_findings[0]["status"] == "inferred_requires_confirmation"


def test_no_findings_gives_no_drugs_and_full_reflex_panel(eng):
    rep = eng.recommend("LUAD", [])
    assert rep.options == [] and len(rep.reflex_plan) >= 8


def test_crc_ras_mutant_excludes_anti_egfr_antibodies(eng):
    rep = eng.recommend("CRC", [Finding("KRAS", "G12D", "NGS_DNA"), Finding("NRAS", "Q61K", "NGS_DNA")][:1]
                        , tested_genes={"KRAS", "NRAS"})
    assert not {"cetuximab", "panitumumab"} & drugs(rep)


def test_crc_ras_wt_requires_both_genes_tested(eng):
    only_kras = eng.recommend("CRC", [Finding("BRAF", "V600E", "NGS_DNA")], tested_genes={"KRAS"})
    assert not {"cetuximab", "panitumumab"} & drugs(only_kras)
    both = eng.recommend("CRC", [Finding("BRAF", "V600E", "NGS_DNA")], tested_genes={"KRAS", "NRAS"})
    assert {"cetuximab", "panitumumab"} & drugs(both)


def test_kras_g12c_nsclc_and_not_pdac_has_no_invented_option(eng):
    assert any("sotorasib" in d or "adagrasib" in d for d in drugs(eng.recommend("LUAD", [Finding("KRAS", "G12C", "NGS_DNA")])))
    pdac = eng.recommend("PDAC", [Finding("KRAS", "G12C", "NGS_DNA")])
    assert not any("sotorasib" in d or "adagrasib" in d for d in drugs(pdac)), "no approved KRAS G12C option for PDAC"


def test_unmapped_variant_is_reported_not_guessed(eng):
    rep = eng.recommend("LUAD", [Finding("EGFR", "Q787Q", "NGS_DNA")])
    assert rep.options == [] and rep.unmapped_findings == ["EGFR Q787Q"]


def test_pdac_nrg1_fusion_requires_rna_assay(eng):
    assert not eng.recommend("PDAC", [Finding("NRG1", "fusion", "NGS_DNA")]).options
    assert any("zenocutuzumab" in d for d in drugs(eng.recommend("PDAC", [Finding("NRG1", "fusion", "NGS_RNA")])))


def test_every_option_has_provenance_and_disclaimer(eng):
    rep = eng.recommend("LUAD", [Finding("ALK", "EML4-ALK fusion", "FISH"), Finding("EGFR", "T790M", "PCR")])
    assert rep.options and "Research use only" in rep.disclaimer
    for o in rep.options:
        assert o.label_url and o.label_date and o.indication_excerpt and o.approval_type in ("regular", "accelerated", "see_label")


def test_every_kg_approval_is_label_verified():
    db = sqlite3.connect(DEFAULT_DB)
    n_bad = db.execute("SELECT count(*) FROM approval WHERE indication_excerpt IS NULL OR set_id IS NULL").fetchone()[0]
    assert n_bad == 0


def test_normaliser_basics():
    assert classes_for(Finding("EGFR", "p.E746_A750del")) == {"EGFR_ex19del"}
    assert classes_for(Finding("BRAF", "V600K")) == set()
    assert "KRAS_G12C" in classes_for(Finding("KRAS", "p.G12C"))


def test_withdrawn_adagrasib_cetuximab_crc(eng):
    """FDA withdrew this CRC indication in Sep 2026; the engine must not recommend it."""
    rep = eng.recommend("CRC", [Finding("KRAS", "G12C", "NGS_DNA")], tested_genes={"KRAS", "NRAS"})
    assert not any("adagrasib" in d for d in drugs(rep))
    assert any("sotorasib" in d for d in drugs(rep)), "sotorasib + panitumumab (Jan 2025) remains approved for CRC"


def test_approval_type_is_attributed_per_indication_not_per_label(eng):
    """Regression: the CRC sotorasib+panitumumab indication (regular, Jan 2025) must not inherit the NSCLC
    indication's accelerated-approval sentence from the same label."""
    t = {r["id"]: r["approval_type"] for r in eng.db.execute("SELECT id, approval_type FROM approval")}
    assert t["sotorasib_kras_nsclc"] == "accelerated"
    assert t["sotorasib_panitumumab_crc"] == "regular"
    assert t["encorafenib_cetuximab_crc"] == "regular"


# ---------------------------------------------------------------- v3: breast, prostate, gastric, endometrial
def test_her2_positive_breast_gets_anti_her2_only_when_confirmed(eng):
    rep = eng.recommend("BRCA", [Finding("ERBB2", "IHC 3+", "IHC")])
    assert any("trastuzumab" in d for d in drugs(rep))
    rep_m = eng.recommend("BRCA", [Finding("ERBB2", "amplification", "MODEL", source="model")])
    assert rep_m.options == [] and any(r["gene"] in ("HER2", "ERBB2") for r in rep_m.reflex_plan)


def test_hormone_receptor_drugs_need_her2_negative_status(eng):
    only_er = eng.recommend("BRCA", [Finding("ER", "positive", "IHC")])
    assert not any("palbociclib" in d for d in drugs(only_er))               # HER2 status not established
    both = eng.recommend("BRCA", [Finding("ER", "positive", "IHC"), Finding("ERBB2", "IHC 0", "IHC")])
    assert any("palbociclib" in d for d in drugs(both))


def test_pik3ca_and_esr1_agents_require_receptor_context(eng):
    rep = eng.recommend("BRCA", [Finding("ER", "positive", "IHC"), Finding("ERBB2", "negative", "IHC"), Finding("PIK3CA", "H1047R", "NGS_DNA")])
    assert any("alpelisib" in d for d in drugs(rep))
    rep2 = eng.recommend("BRCA", [Finding("PIK3CA", "H1047R", "NGS_DNA")])
    assert not any("alpelisib" in d for d in drugs(rep2))
    rep3 = eng.recommend("BRCA", [Finding("ER", "positive", "IHC"), Finding("ERBB2", "negative", "IHC"), Finding("ESR1", "Y537S", "NGS_DNA")])
    assert any("elacestrant" in d for d in drugs(rep3))


def test_triple_negative_derived_only_from_three_confirmed_negatives(eng):
    three = [Finding("ER", "negative", "IHC"), Finding("PR", "negative", "IHC"), Finding("ERBB2", "IHC 0", "IHC")]
    assert any("sacituzumab" in d for d in drugs(eng.recommend("BRCA", three)))
    assert not any("sacituzumab" in d for d in drugs(eng.recommend("BRCA", three[:2])))                    # HER2 not reported: no TNBC
    assert not any("sacituzumab" in d for d in drugs(eng.recommend("BRCA", [Finding(f.gene, f.alteration, "MODEL", source="model") for f in three])))


def test_prostate_parp_needs_a_confirmed_brca_or_hrr_alteration(eng):
    assert any("olaparib" in d for d in drugs(eng.recommend("PRAD", [Finding("BRCA2", "pathogenic variant", "NGS_DNA")])))
    assert not any("olaparib" in d for d in drugs(eng.recommend("PRAD", [Finding("BRCA2", "pathogenic variant", "MODEL", source="model")])))
    assert not any("olaparib" in d for d in drugs(eng.recommend("PRAD", [Finding("KRAS", "G12D", "NGS_DNA")])))


def test_gastric_her2_and_msi_and_cross_organ_isolation(eng):
    assert any("trastuzumab" in d for d in drugs(eng.recommend("STAD", [Finding("ERBB2", "IHC 3+", "IHC")])))
    assert any("pembrolizumab" in d for d in drugs(eng.recommend("STAD", [Finding("MSI", "MSI-H", "MSI_PCR")])))
    # breast-only agents must never appear for another tumour
    assert not any(d in drugs(eng.recommend("STAD", [Finding("ERBB2", "IHC 3+", "IHC")])) for d in ("palbociclib", "neratinib"))


def test_endometrial_dmmr_and_tmb_agnostic(eng):
    assert any("dostarlimab" in d for d in drugs(eng.recommend("UCEC", [Finding("MMR", "dMMR", "IHC")])))
    assert any("pembrolizumab" in d for d in drugs(eng.recommend("UCEC", [Finding("TMB", "14 mut/Mb", "NGS_DNA")])))
    assert not any("pembrolizumab" in d for d in drugs(eng.recommend("UCEC", [Finding("TMB", "4 mut/Mb", "NGS_DNA")])))


def test_every_new_approval_is_label_verified(eng):
    rows = eng.db.execute("SELECT id, label_url, indication_excerpt FROM approval WHERE organ IN ('BRCA','PRAD','STAD','UCEC')").fetchall()
    assert len(rows) >= 25
    assert all(r["label_url"].startswith("https://dailymed") and len(r["indication_excerpt"]) > 40 for r in rows)
