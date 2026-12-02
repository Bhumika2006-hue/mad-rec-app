// Plain-language wording for results. The statistics themselves live on the Performance page and in the project report.
export function reliability(auroc?: number | null): { label: string; cls: "ok" | "warn" | "" } {
  if (auroc == null) return { label: "not measured", cls: "" };
  if (auroc >= 0.85) return { label: "High", cls: "ok" };
  if (auroc >= 0.75) return { label: "Good", cls: "ok" };
  if (auroc >= 0.65) return { label: "Moderate", cls: "warn" };
  return { label: "Low", cls: "warn" };
}
export const pct = (p: number) => `${Math.round(p * 100)}%`;
export function agreement(spread: number): string {
  return spread < 0.05 ? "The five internal checks agree closely." : spread < 0.12 ? "The five internal checks mostly agree." : "The five internal checks disagree somewhat, so treat this with extra caution.";
}
