"""Real-world input variations: how clinicians actually type findings, and oversized images."""
from pathlib import Path

import pytest

from therapy.engine import DEFAULT_DB, TherapyEngine
from therapy.normalize import Finding, classes_for

needs_kg = pytest.mark.skipif(not Path(DEFAULT_DB).exists(), reason="KG snapshot not built")


@pytest.mark.parametrize("gene,alt,expect", [
    ("EGFR", "EGFR L858R", "EGFR_L858R"), ("EGFR", "EGFR p.L858R", "EGFR_L858R"), ("EGFR", "L858R", "EGFR_L858R"),
    ("KRAS", "KRAS G12C", "KRAS_G12C"), ("BRAF", "BRAF:V600E", "BRAF_V600E"), ("MSI", "MSI-H", "MSI_H"),
    ("BRCA2", "germline", "BRCA_germline"), ("BRCA2", "frameshift", "BRCA_alteration"),
])
def test_alteration_typed_the_way_people_write_it(gene, alt, expect):
    assay = "GERMLINE" if alt == "germline" else "NGS_DNA"
    assert expect in classes_for(Finding(gene, alt, assay))


@needs_kg
def test_prostate_germline_brca2_matches_parp_inhibitor():
    rep = TherapyEngine().recommend("PRAD", [Finding("BRCA2", "germline", "GERMLINE")])
    assert any("olaparib" in o.drug for o in rep.options)


def test_oversized_plain_image_is_rejected_before_it_is_decoded(tmp_path):
    from PIL import Image
    from backend.app import wsi
    p = tmp_path / "huge.png"
    Image.new("L", (12000, 12000), 255).save(p)            # 144 Mpx > limit, tiny file
    with pytest.raises(wsi.SlideError, match="too large"):
        wsi.open_slide(p, 192, None) if wsi.open_slide.__code__.co_argcount >= 3 else wsi.open_slide(p)
