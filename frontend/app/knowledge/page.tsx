import type { Metadata } from "next";
import { API } from "@/lib/api";
import type { KbInfo } from "@/lib/types";
import { ORGANS } from "@/lib/panels";

export const metadata: Metadata = { title: "Evidence base" };
export const revalidate = 3600;

async function load(): Promise<KbInfo | null> {
  try { const r = await fetch(`${API}/api/kb`, { next: { revalidate: 3600 } }); return r.ok ? await r.json() : null; } catch { return null; }
}
const SPECIAL: Record<string, string> = {
  EGFR_ex19del: "EGFR exon 19 deletion", EGFR_ex20ins: "EGFR exon 20 insertion", MET_ex14skip: "MET exon 14 skipping", HER2_IHC3plus: "HER2 3+ by IHC", HER2_low: "HER2-low", HER2_negative: "HER2-negative",
  HR_positive: "hormone-receptor positive", TNBC: "triple-negative", BRCA_germline: "germline BRCA", BRCA_alteration: "BRCA alteration", HRR_alteration: "HRR gene alteration", RAS_WT: "RAS wild-type",
  PSMA_positive: "PSMA positive", CLDN18_2_positive: "claudin 18.2 positive", MSI_H: "MSI-high", TMB_high: "TMB-high", dMMR: "mismatch-repair deficient", NTRK_fusion: "NTRK fusion", ERBB2_amplification: "HER2 amplification",
};
const pretty = (c: string) => SPECIAL[c] ?? c.replace(/_/g, " ");
const target = (a: { alterations?: string[]; requires?: string[] }) => {
  const main = (a.alterations ?? []).map(pretty).join(" or ");
  const req = (a.requires ?? []).map(pretty).join(", ");
  return main ? (req ? `${main} (with ${req})` : main) : "see label";
};
const PATH: Record<string, string> = { regular: "Standard", accelerated: "Accelerated", see_label: "See label" };

export default async function Knowledge() {
  const kb = await load();
  return (
    <div className="mx-auto max-w-[1200px] px-4 py-12 sm:px-6 sm:py-16">
      <p className="eyebrow">Evidence base</p>
      <h1 className="display mt-3 max-w-3xl text-4xl sm:text-5xl">Every indication, checked against its label.</h1>
      <p className="mt-4 max-w-2xl text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
        Candidate indications are verified automatically: all biomarker and tumour-type terms must appear together in the same indication section of the current FDA label.
        The approval type (standard or accelerated) is read from the label text. Entries that fail are excluded. One indication withdrawn by the FDA in September 2026 is intentionally absent.
      </p>
      {!kb ? (
        <p className="card mt-10 p-6 text-sm">The knowledge service is waking up. Reload in a few seconds.</p>
      ) : (
        <>
          <dl className="mt-8 flex flex-wrap gap-x-10 gap-y-4 text-sm">
            <div><dt className="eyebrow">Verified indications</dt><dd className="display text-3xl">{kb.meta.approvals_verified}</dd></div>
            <div><dt className="eyebrow">CIViC evidence items</dt><dd className="display text-3xl">{kb.meta.civic_rows_kept}</dd></div>
            <div><dt className="eyebrow">Snapshot built</dt><dd className="mono mt-2 text-sm">{kb.meta.built_at?.slice(0, 10)}</dd></div>
          </dl>
          {ORGANS.map((o) => ({ ...o })).concat([{ id: "ANY" as never, name: "Tumour-agnostic", short: "Any" }]).map((o) => {
            const rows = kb.approvals.filter((a) => a.organ === o.id);
            if (!rows.length) return null;
            return (
              <section key={o.id} className="mt-12">
                <h2 className="display text-3xl">{o.name}</h2>
                <div className="card mt-4 overflow-x-auto">
                  <table className="w-full min-w-[640px] text-left text-sm">
                    <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>
                      <th className="p-3 font-medium">Drug</th><th className="p-3 font-medium">Brand</th><th className="p-3 font-medium">Matched finding</th><th className="p-3 font-medium">Approval type</th><th className="p-3 font-medium">Label date</th></tr></thead>
                    <tbody>{rows.map((a) => (
                      <tr key={a.id} className="border-b hair last:border-0">
                        <td className="p-3 font-medium">{a.drug}</td><td className="mono p-3 text-xs">{a.brand}</td><td className="p-3 text-xs">{target(a)}</td>
                        <td className="p-3"><span className={`chip ${a.approval_type === "regular" ? "ok" : "warn"}`}>{PATH[a.approval_type] ?? a.approval_type}</span></td>
                        <td className="mono p-3 text-xs">{a.label_date ? `${a.label_date.slice(0, 4)}-${a.label_date.slice(4, 6)}-${a.label_date.slice(6, 8)}` : "n/a"}</td></tr>))}</tbody>
                  </table>
                </div>
              </section>);
          })}
          <p className="mt-10 max-w-3xl text-xs leading-relaxed" style={{ color: "var(--muted)" }}>{kb.disclaimer} Sources: openFDA drug labels (CC0) and CIViC (CC0). OncoKB, COSMIC and ClinPGx are not used.</p>
        </>
      )}
    </div>
  );
}
