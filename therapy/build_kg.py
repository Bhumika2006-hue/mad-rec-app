"""Build the versioned therapy knowledge-graph snapshot (SQLite).

Sources (all redistributable):  CIViC nightly TSV (CC0), openFDA drug labels (CC0).
Every curated approval is verified against the live label text; failures are excluded and reported.
Never ingests OncoKB / COSMIC / ClinPGx / DGIdb-derived rows.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).parent
OUT = HERE / "snapshots" / "kg.sqlite"
CIVIC_BASE = "https://civicdb.org/downloads/nightly/nightly-"
OPENFDA = "https://api.fda.gov/drug/label.json"

# CIViC disease names that map to MAD-REC organs. Anything else is dropped at ingestion.
CIVIC_ORGAN = {
    "lung non-small cell carcinoma": "LUAD", "lung adenocarcinoma": "LUAD", "non-small cell lung carcinoma": "LUAD",
    "lung cancer": "LUAD", "lung carcinoma": "LUAD",
    "colorectal cancer": "CRC", "colorectal adenocarcinoma": "CRC", "colon adenocarcinoma": "CRC",
    "rectal adenocarcinoma": "CRC", "colon cancer": "CRC", "rectal cancer": "CRC",
    "pancreatic cancer": "PDAC", "pancreatic ductal adenocarcinoma": "PDAC", "pancreatic adenocarcinoma": "PDAC",
    "breast cancer": "BRCA", "breast carcinoma": "BRCA", "her2 positive breast cancer": "BRCA", "her2 negative breast cancer": "BRCA",
    "estrogen receptor-positive breast cancer": "BRCA", "triple-negative breast cancer": "BRCA", "inflammatory breast carcinoma": "BRCA",
    "prostate cancer": "PRAD", "prostate adenocarcinoma": "PRAD", "prostate carcinoma": "PRAD", "castration-resistant prostate carcinoma": "PRAD",
    "stomach cancer": "STAD", "stomach carcinoma": "STAD", "gastric adenocarcinoma": "STAD",
    "endometrial cancer": "UCEC", "endometrial carcinoma": "UCEC", "uterine corpus endometrial carcinoma": "UCEC", "endometrial serous adenocarcinoma": "UCEC",
    "cancer": "ANY", "solid tumor": "ANY", "advanced solid tumor": "ANY",
}
WINDOW_BEFORE, WINDOW_AFTER = 150, 1100


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def fetch_labels(brand: str, session: requests.Session, generic: str | None = None) -> list[dict]:
    queries = [f'openfda.brand_name:"{brand}"']
    if generic:
        queries.append(f'openfda.generic_name:"{generic}"')
    found: list[dict] = []
    for q in queries:
        for attempt in range(4):
            r = session.get(OPENFDA, params={"search": q, "limit": 10}, timeout=60)
            if r.status_code == 200:
                found += r.json().get("results", [])
                break
            if r.status_code == 404:
                break
            time.sleep(2 ** attempt)
        if found:
            break
    return found


_HEAD = re.compile(r"\b1\.\d{1,2} (?=[A-Z])")


def indication_blocks(text: str) -> list[str]:
    """Split the label's Indications section into its numbered sub-sections (1.1, 1.2, ...)."""
    heads = [m.start() for m in _HEAD.finditer(text)]
    return [text[h:n] for h, n in zip(heads, heads[1:] + [len(text)])]


def approval_type(block: str, kws: list[str]) -> str:
    """'accelerated' only when the accelerated-approval sentence follows a sentence naming the biomarker
    inside this indication block; 'regular' when the block never mentions it; 'see_label' when ambiguous."""
    low = block.lower()
    if "accelerated approval" not in low:
        return "regular"
    sents = re.split(r"(?<=[.!?])\s+", block)
    for i, st in enumerate(sents):
        if any(k in st.lower() for k in kws):
            if any("accelerated approval" in x.lower() for x in sents[i + 1: i + 3]):
                return "accelerated"
    return "see_label"


def find_window(text: str, kws: list[str]) -> tuple[str, str] | None:
    """Return (excerpt, approval_type) from the first indication block (or, for unnumbered labels, the first
    window) in which ALL keywords co-occur."""
    for blk in indication_blocks(text):
        if all(k in blk.lower() for k in kws):
            return blk[:2000], approval_type(blk, kws)
    low = text.lower()
    for anchor in sorted(kws, key=len, reverse=True):
        for m in re.finditer(re.escape(anchor), low):
            lo, hi = max(0, m.start() - 450), m.start() + 750
            if all(k in low[lo:hi] for k in kws):
                win = text[lo:hi]
                return win, "see_label" if "accelerated approval" in win.lower() else "regular"
    return None


def verify(entry: dict, labels: list[dict]) -> dict | None:
    kws = [k.lower() for k in entry["label_keywords"]]
    for lab in labels:
        text = norm(" ".join(lab.get("indications_and_usage", [])))
        hit = find_window(text, kws)
        if hit:
            win, atype = hit
            return {
                "set_id": lab.get("set_id"),
                "effective_time": lab.get("effective_time"),
                "excerpt": win,
                "approval_type": atype,
                "boxed_warning": norm(" ".join(lab.get("boxed_warning", [])))[:900] or None,
                "contraindications": norm(" ".join(lab.get("contraindications", [])))[:600] or None,
                "label_url": f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={lab.get('set_id')}",
            }
    return None


def load_civic(session: requests.Session) -> tuple[list[dict], dict]:
    rows, meta = [], {}
    r = session.get(CIVIC_BASE + "ClinicalEvidenceSummaries.tsv", timeout=180)
    r.raise_for_status()
    meta["civic_evidence_sha256"] = hashlib.sha256(r.content).hexdigest()
    for row in csv.DictReader(io.StringIO(r.text), delimiter="\t"):
        if row["evidence_type"] != "Predictive" or row["evidence_status"] != "accepted":
            continue
        organ = CIVIC_ORGAN.get(norm(row["disease"]).lower())
        if not organ:
            continue
        rows.append({
            "evidence_id": row["evidence_id"], "organ": organ, "disease": row["disease"],
            "profile": row["molecular_profile"], "gene": row["molecular_profile"].split()[0].upper(),
            "therapies": row["therapies"], "interaction": row["therapy_interaction_type"],
            "direction": row["evidence_direction"], "level": row["evidence_level"],
            "significance": row["significance"], "statement": norm(row["evidence_statement"]),
            "citation": row["citation"], "source_type": row["source_type"], "citation_id": row["citation_id"],
            "nct_ids": row["nct_ids"], "rating": row["rating"], "variant_origin": row["variant_origin"],
            "url": row["evidence_civic_url"],
        })
    meta["civic_rows_kept"] = len(rows)
    return rows, meta


def main() -> int:
    s = requests.Session()
    s.headers["User-Agent"] = "mad-rec-kg-builder"
    entries = yaml.safe_load((HERE / "approvals.yaml").read_text())
    generic = {}
    for e in entries:
        generic.setdefault(e["brand"], e["drug"].split(" + ")[0].split()[0].split("-")[0].lower())
    labels = {}
    for b in sorted(generic):
        labels[b] = fetch_labels(b, s, generic[b])
        time.sleep(0.3)
    approved, report = [], []
    for e in entries:
        v = verify(e, labels[e["brand"]])
        if v:
            approved.append((e, v))
            report.append({"id": e["id"], "status": "verified", "approval_type": v["approval_type"],
                           "label_date": v["effective_time"]})
        elif e.get("fda_url"):
            report.append({"id": e["id"], "status": "UNVERIFIED_label_text_missing_fda_url_curated",
                           "note": "excluded from engine until the label text verifies"})
        else:
            report.append({"id": e["id"], "status": "UNVERIFIED_excluded", "labels_found": len(labels[e["brand"]])})
    civic, meta = load_civic(s)

    OUT.parent.mkdir(exist_ok=True)
    OUT.unlink(missing_ok=True)
    db = sqlite3.connect(OUT)
    db.executescript("""
    CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);
    CREATE TABLE approval(id TEXT PRIMARY KEY, brand TEXT, drug TEXT, organ TEXT, alterations TEXT,
        requires TEXT, excludes TEXT, assay TEXT, approval_type TEXT, indication_excerpt TEXT, set_id TEXT,
        label_date TEXT, label_url TEXT, boxed_warning TEXT, contraindications TEXT, fda_url TEXT);
    CREATE TABLE civic(evidence_id TEXT PRIMARY KEY, organ TEXT, disease TEXT, profile TEXT, gene TEXT,
        therapies TEXT, interaction TEXT, direction TEXT, level TEXT, significance TEXT, statement TEXT,
        citation TEXT, source_type TEXT, citation_id TEXT, nct_ids TEXT, rating TEXT, variant_origin TEXT, url TEXT);
    CREATE INDEX civic_gene ON civic(gene, organ);
    CREATE TABLE build_report(id TEXT, status TEXT, detail TEXT);
    """)
    for e, v in approved:
        db.execute("INSERT INTO approval VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            e["id"], e["brand"], e["drug"], e["organ"], json.dumps(e["alterations"]),
            json.dumps(e.get("requires", [])), json.dumps(e.get("excludes", [])), json.dumps(e["assay"]),
            v["approval_type"], v["excerpt"], v["set_id"], v["effective_time"],
            v["label_url"], v["boxed_warning"], v["contraindications"], e.get("fda_url")))
    for c in civic:
        db.execute("INSERT OR REPLACE INTO civic VALUES (:evidence_id,:organ,:disease,:profile,:gene,:therapies,"
                   ":interaction,:direction,:level,:significance,:statement,:citation,:source_type,:citation_id,"
                   ":nct_ids,:rating,:variant_origin,:url)", c)
    for r in report:
        db.execute("INSERT INTO build_report VALUES (?,?,?)", (r["id"], r["status"], json.dumps(r)))
    meta.update({
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approvals_curated": str(len(entries)), "approvals_verified": str(len(approved)),
        "sources": "CIViC nightly (CC0 1.0); openFDA drug label (CC0); no OncoKB/COSMIC/ClinPGx/DGIdb",
    })
    db.executemany("INSERT INTO meta VALUES (?,?)", meta.items())
    db.commit()
    db.close()
    bad = [r for r in report if r["status"] != "verified"]
    print(f"verified {len(approved)}/{len(entries)} approvals; civic rows {meta['civic_rows_kept']}")
    for r in bad:
        print("  NOT VERIFIED:", r["id"], r["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
