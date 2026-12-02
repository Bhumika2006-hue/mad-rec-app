"use client";
import { useEffect, useState } from "react";
import { API } from "@/lib/api";

type CI = [number, number];
type M = { auroc: number; auroc_ci95: CI; auprc: number; ece: number };
type Info = { ready: boolean; metrics?: { n_nodules: number; n_patients: number; positives: number; label: string; cnn?: M; diameter_only_baseline?: M;
  conformal?: { coverage: number; abstain_rate: number; accuracy_nonabstained: number };
  by_diameter?: Record<string, { n: number; positives: number; cnn_auroc: number; diameter_auroc: number }> } };

export function CtSection() {
  const [info, setInfo] = useState<Info | null>(null);
  useEffect(() => {
    let live = true;
    const load = (n: number) => fetch(`${API}/api/ct/info`).then((r) => r.json()).then((j: Info) => { if (!live) return; if (j.metrics) setInfo(j); else if (n < 6) setTimeout(() => load(n + 1), 5000); }).catch(() => {});
    load(0);
    return () => { live = false; };
  }, []);
  const m = info?.metrics;
  if (!m?.cnn) return null;
  const ci = (x: M) => `${x.auroc.toFixed(3)} [${x.auroc_ci95[0].toFixed(2)}–${x.auroc_ci95[1].toFixed(2)}]`;
  return (
    <section className="mt-16" id="ct">
      <h2 className="display text-3xl">Lung nodule CT check</h2>
      <p className="mt-2 max-w-2xl text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>
        How well a small 3D model scores the suspicion of a lung nodule on a chest CT, compared with simply using the nodule size. {m.n_nodules} nodules from {m.n_patients} patients (public LIDC-IDRI collection); the target is the radiologists&rsquo; consensus rating (suspicious = median 4 or 5 out of 5, benign = median 1 or 2), not a pathology result.
      </p>
      <div className="card mt-5 overflow-x-auto">
        <table className="w-full min-w-[520px] text-left text-sm">
          <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Model", "AUROC [95% CI]", "AUPRC"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
          <tbody>
            <tr className="border-b hair"><td className="p-3">3D CT model</td><td className="mono p-3 text-xs">{ci(m.cnn)}</td><td className="mono p-3 text-xs">{m.cnn.auprc.toFixed(3)}</td></tr>
            {m.diameter_only_baseline && <tr><td className="p-3">Nodule diameter alone</td><td className="mono p-3 text-xs">{ci(m.diameter_only_baseline)}</td><td className="mono p-3 text-xs">{m.diameter_only_baseline.auprc.toFixed(3)}</td></tr>}
          </tbody>
        </table>
      </div>
      {m.by_diameter && (
        <div className="card mt-4 overflow-x-auto">
          <p className="p-3 text-sm" style={{ color: "var(--ink-2)" }}>By nodule size (AUROC)</p>
          <table className="w-full min-w-[520px] text-left text-sm">
            <thead><tr className="border-b hair text-xs" style={{ color: "var(--muted)" }}>{["Size", "Nodules (suspicious)", "3D CT model", "Diameter alone"].map((h) => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead>
            <tbody>{Object.entries(m.by_diameter).map(([k, v]) => (
              <tr key={k} className="border-b hair last:border-0"><td className="p-3 font-medium">{k}</td><td className="mono p-3 text-xs">{v.n} ({v.positives})</td><td className="mono p-3 text-xs">{v.cnn_auroc.toFixed(3)}</td><td className="mono p-3 text-xs">{v.diameter_auroc.toFixed(3)}</td></tr>))}</tbody>
          </table>
        </div>)}
      <p className="mt-4 max-w-2xl text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
        Read this honestly: across all nodules, size alone separates suspicious from benign nodules at least as well as the model does, because large nodules are usually the suspicious ones. The model adds most within the mid-sized and large nodules, where its score is higher than size alone, and it is weaker than size alone for the smallest nodules. It has not been tested on an independent CT cohort, and it is a research score, not a diagnosis.
      </p>
    </section>
  );
}
