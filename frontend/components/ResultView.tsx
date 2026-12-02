"use client";
import { useState } from "react";
import { AlertTriangle, BadgeCheck, Ban, ChevronDown, ExternalLink, FlaskConical, Printer, Download, Fingerprint } from "lucide-react";
import type { TherapyReport, TherapyOption } from "@/lib/types";

const PATHWAY: Record<string, { label: string; cls: string }> = {
  regular: { label: "Standard approval (per label text)", cls: "ok" },
  accelerated: { label: "Accelerated approval", cls: "warn" },
  see_label: { label: "Pathway varies, see label", cls: "warn" },
};

function Option({ o }: { o: TherapyOption }) {
  const [open, setOpen] = useState(false);
  const p = PATHWAY[o.approval_type] ?? PATHWAY.see_label;
  const d = o.label_date ? `${o.label_date.slice(0, 4)}-${o.label_date.slice(4, 6)}-${o.label_date.slice(6, 8)}` : "n/a";
  return (
    <article className="card p-5 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="display text-[1.7rem] leading-tight">{o.drug}</h3>
          <p className="mono mt-1 text-xs" style={{ color: "var(--muted)" }}>{o.brand}{o.organ_scope === "ANY" ? " · tumour-agnostic indication" : ""}</p>
        </div>
        <span className={`chip ${p.cls}`}><BadgeCheck size={13} />{p.label}</span>
      </div>
      <div className="mt-4 flex flex-wrap gap-2">
        {o.matched_on.map((m) => (<span key={m} className="chip heme mono">{m.replaceAll("_", " ")}</span>))}
        <span className="chip mono">label {d}</span>
      </div>
      {o.caveats.map((c) => (
        <p key={c} className="mt-3 flex gap-2 text-[13px] leading-snug" style={{ color: "var(--warn)" }}><AlertTriangle size={15} className="mt-[1px] shrink-0" />{c}</p>
      ))}
      <button className="mt-4 flex w-full items-center justify-between rounded-lg border hair px-3.5 py-2.5 text-left text-sm font-medium hover:bg-[var(--bg-2)]" aria-expanded={open} onClick={() => setOpen(!open)}>
        Verbatim FDA indication <ChevronDown size={16} style={{ transform: open ? "rotate(180deg)" : "none", transition: "transform .2s" }} />
      </button>
      {open && (
        <div className="mt-3 space-y-3">
          <p className="excerpt">{o.indication_excerpt}</p>
          {o.boxed_warning && <p className="rounded-lg p-3 text-[13px] leading-relaxed" style={{ background: "var(--bad-soft)", color: "var(--bad)" }}><strong>Boxed warning (excerpt):</strong> {o.boxed_warning}</p>}
          <a href={o.label_url} target="_blank" rel="noreferrer noopener" className="inline-flex min-h-[44px] items-center gap-1.5 text-sm font-medium underline-offset-4 hover:underline" style={{ color: "var(--heme)" }}>
            Open label on DailyMed <ExternalLink size={14} />
          </a>
        </div>
      )}
    </article>
  );
}

export function ResultView({ r }: { r: TherapyReport }) {
  const download = () => {
    const blob = new Blob([JSON.stringify(r, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = `mad-rec-plan-${r.audit.input_sha256.slice(0, 8)}.json`; a.click();
    URL.revokeObjectURL(a.href);
  };
  const evidenceByLevel = r.supporting_evidence.reduce<Record<string, typeof r.supporting_evidence>>((acc, e) => { (acc[e.level] ??= []).push(e); return acc; }, {});
  return (
    <div className="space-y-8">
      <div className="no-print flex flex-wrap items-center justify-between gap-3">
        <p className="eyebrow">Therapy plan · {r.options.length} labelled option{r.options.length === 1 ? "" : "s"}</p>
        <div className="flex gap-2">
          <button className="btn ghost !py-2 text-sm" onClick={download}><Download size={15} />JSON</button>
          <button className="btn ghost !py-2 text-sm" onClick={() => window.print()}><Printer size={15} />Print</button>
        </div>
      </div>

      {r.options.length === 0 ? (
        <div className="card p-6">
          <FlaskConical style={{ color: "var(--heme)" }} />
          <h3 className="display mt-3 text-2xl">No labelled option for the confirmed findings.</h3>
          <p className="mt-2 text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
            This is not a statement that no treatment exists. It means none of the confirmed biomarkers match an FDA-labelled biomarker-directed indication for this tumour type in the current knowledge base.
            Complete the follow-up tests below and review the supporting evidence.
          </p>
        </div>
      ) : (<div className="space-y-4">{r.options.map((o) => <Option key={o.approval_id} o={o} />)}</div>)}

      {r.not_indicated.length > 0 && (
        <section>
          <h3 className="eyebrow mb-3">Not indicated</h3>
          <ul className="space-y-2.5">
            {r.not_indicated.map((n) => (
              <li key={n.approval_id} className="card flex gap-3 p-4 text-sm"><Ban size={18} className="mt-0.5 shrink-0" style={{ color: "var(--bad)" }} />
                <div><strong>{n.drug}</strong><span style={{ color: "var(--ink-2)" }}> · {n.reason}</span>
                  {n.label_url && <a className="ml-2 inline-block py-2 text-xs underline" href={n.label_url} target="_blank" rel="noreferrer noopener">label</a>}</div></li>
            ))}
          </ul>
        </section>
      )}

      {r.tier_b_findings.length > 0 && (
        <section>
          <h3 className="eyebrow mb-3">Inferred, awaiting confirmation</h3>
          <ul className="space-y-2.5">
            {r.tier_b_findings.map((t, i) => (
              <li key={i} className="card p-4 text-sm"><span className="chip eosin mono mr-2">{t.gene}</span>{t.alteration}
                <span className="ml-2" style={{ color: "var(--muted)" }}>Model-inferred findings never produce a drug. Confirm with the assay below.</span></li>
            ))}
          </ul>
        </section>
      )}

      {r.unmapped_findings.length > 0 && (
        <p className="card p-4 text-sm" style={{ color: "var(--warn)" }}><strong>Not recognised, so not matched:</strong> {r.unmapped_findings.join(", ")}. Check spelling or use the suggested alteration names.</p>
      )}

      <section>
        <h3 className="eyebrow mb-3">Follow-up tests still needed</h3>
        <div className="card overflow-x-auto">
          <table className="w-full min-w-[480px] text-left text-sm">
            <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}><th className="p-3 font-medium">Gene</th><th className="p-3 font-medium">Recommended assay</th><th className="p-3 font-medium">Why</th></tr></thead>
            <tbody>
              {r.reflex_plan.length === 0 && <tr><td className="p-4" colSpan={3} style={{ color: "var(--muted)" }}>All panel genes are reported as tested.</td></tr>}
              {r.reflex_plan.map((p) => (
                <tr key={p.gene} className="border-b hair last:border-0">
                  <td className="mono p-3 font-semibold">{p.gene}</td>
                  <td className="p-3">{p.recommended_assay.replace("_", " ")}{p.note && <span className="block text-xs" style={{ color: "var(--muted)" }}>{p.note}</span>}</td>
                  <td className="p-3" style={{ color: "var(--ink-2)" }}>{p.reason}</td>
                </tr>))}
            </tbody>
          </table>
        </div>
      </section>

      {r.supporting_evidence.length > 0 && (
        <section>
          <h3 className="eyebrow mb-1">Supporting research evidence (CIViC database)</h3>
          <p className="mb-3 text-xs" style={{ color: "var(--muted)" }}>Context for the clinician. These are curated research records, not approvals.</p>
          <div className="space-y-5">
            {Object.keys(evidenceByLevel).sort().map((lvl) => (
              <div key={lvl}>
                <p className="mono mb-2 text-xs" style={{ color: "var(--heme)" }}>Evidence level {lvl}</p>
                <ul className="space-y-2">
                  {evidenceByLevel[lvl].map((e) => (
                    <li key={e.evidence_id} className="card p-4 text-sm">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="chip heme mono">{e.profile}</span>
                        <span className={`chip ${/resist/i.test(e.significance) ? "bad" : "ok"}`}>{e.significance}</span>
                        <span className="chip">{e.direction}</span>
                      </div>
                      <p className="mt-2" style={{ color: "var(--ink-2)" }}>{e.therapies || "n/a"} · <span style={{ color: "var(--muted)" }}>{e.disease}</span></p>
                      <p className="mt-1 flex flex-wrap items-center gap-x-3 text-xs" style={{ color: "var(--muted)" }}>
                        <span>{e.citation}</span>
                        {e.source_type === "PubMed" && <a className="inline-block py-2.5 underline" href={`https://pubmed.ncbi.nlm.nih.gov/${e.citation_id}`} target="_blank" rel="noreferrer noopener">PMID {e.citation_id}</a>}
                        <a className="inline-block py-2.5 underline" href={e.url} target="_blank" rel="noreferrer noopener">CIViC EID {e.evidence_id}</a>
                      </p>
                    </li>))}
                </ul>
              </div>))}
          </div>
        </section>
      )}

      <section className="card p-5 text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
        <p className="flex items-center gap-2 font-semibold" style={{ color: "var(--ink-2)" }}><Fingerprint size={15} />About this plan</p>
        <p className="mt-2">Based on the FDA label information stored on {r.audit.kb_built_at ? new Date(r.audit.kb_built_at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }) : "an earlier date"} ({r.kb_version.approvals_verified} checked indications). Medicines are added or withdrawn over time, so always check the current prescribing information. The downloaded file also records exactly what was entered, so the plan can be reproduced.</p>
        <p className="mt-3">{r.disclaimer}</p>
      </section>
    </div>
  );
}
