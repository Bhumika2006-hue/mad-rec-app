"""Expression analysis: table parsing, validation and scoring with a synthetic ensemble (no network)."""
import gzip

import numpy as np
import pytest

from backend.app import omics as om


def _table(n=600, scale=1.0, header="gene_name\ttpm_unstranded"):
    rng = np.random.default_rng(0)
    v = rng.exponential(1.0, n); v = v / v.sum() * 1e6 * scale
    return ("\n".join([header] + [f"G{i}\t{x:.4f}" for i, x in enumerate(v)])).encode()


def test_parse_gdc_style_table_and_gzip():
    t = om.parse_table(_table())
    assert len(t) == 600 and abs(sum(t.values()) - 1e6) < 1e4
    assert len(om.parse_table(gzip.compress(_table()))) == 600


def test_parse_two_column_csv_without_header_and_rejects_counts():
    rng = np.random.default_rng(1)
    v = rng.exponential(1.0, 300); v = v / v.sum() * 1e6
    raw = "\n".join(f"G{i},{x:.3f}" for i, x in enumerate(v)).encode()
    assert len(om.parse_table(raw)) == 300
    with pytest.raises(om.OmicsError, match="TPM"):
        om.parse_table(_table(scale=40.0))                    # looks like raw counts
    with pytest.raises(om.OmicsError):
        om.parse_table(b"a,b\n1,2\n")                         # far too short


def _engine():
    genes = [f"G{i}" for i in range(600)]
    rng = np.random.default_rng(2)
    folds = []
    for _ in range(5):
        sel = np.arange(50)
        folds.append({"sel": sel, "mu": np.ones(50), "sd": np.ones(50), "coef": rng.normal(size=(2, 50)) * 0.05, "bias": np.zeros(2), "T": np.ones(2), "q": np.array([0.3, 0.3])})
    e = om.OmicsEngine("h0")
    e.models["LUAD"] = {"genes": genes, "index": {g: i for i, g in enumerate(genes)}, "labels": ["EGFR_activating", "TP53_mut"], "alpha": 0.1, "folds": folds}
    e.metrics["LUAD"] = {"labels": {"EGFR_activating": {"n": 400, "positives": 40, "omics": {"auroc": 0.9, "auroc_ci95": [0.85, 0.95]}},
                                    "TP53_mut": {"n": 400, "positives": 200, "omics": {"auroc": 0.52, "auroc_ci95": [0.45, 0.6]}}}}
    mu = {"wsi": [0.0], "omics": [0.0]}
    e.stackers["LUAD"] = {"labels": {"EGFR_activating": {"groups": ["wsi", "omics"], "mu": mu, "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1], "coef": [0.5, 1.5, 0.0, 0.0],
                                                         "intercept": 0.0, "q": 0.3, "auroc_complete_case": 0.93}}}
    e.ready = True
    return e


def test_prediction_flags_no_signal_and_fuses_only_with_slide_probabilities():
    e = _engine(); table = om.parse_table(_table())
    r = e.predict("LUAD", table)
    assert {x["label"] for x in r["results"]} == {"EGFR_activating", "TP53_mut"}
    tp53 = next(x for x in r["results"] if x["label"] == "TP53_mut")
    assert tp53["validation"]["no_signal"] is True and "fused" not in tp53
    egfr = next(x for x in r["results"] if x["label"] == "EGFR_activating")
    assert "fused" not in egfr                                  # no slide result supplied
    r2 = e.predict("LUAD", table, {"EGFR_activating": 0.9})
    f = next(x for x in r2["results"] if x["label"] == "EGFR_activating")["fused"]
    assert f["uses_slide"] and 0.0 <= f["probability"] <= 1.0


def test_incomplete_gene_coverage_is_rejected_not_guessed():
    e = _engine()
    partial = {f"G{i}": 10.0 for i in range(25)}                # half of the model's genes missing
    partial.update({f"X{i}": 1.0 for i in range(100)})
    with pytest.raises(om.OmicsError, match="genes"):
        e.predict("LUAD", partial)
    with pytest.raises(om.OmicsError):
        e.predict("BRCA", {})                                    # organ without a model
