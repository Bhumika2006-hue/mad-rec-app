import Link from "next/link";

export function Footer() {
  return (
    <footer className="no-print mt-24 border-t hair">
      <div className="mx-auto grid max-w-[1200px] gap-10 px-4 py-12 sm:px-6 md:grid-cols-[1.3fr_1fr_1fr]">
        <div>
          <p className="display text-2xl">MAD-REC</p>
          <p className="mt-3 max-w-sm text-sm leading-relaxed" style={{ color: "var(--muted)" }}>
            A multimodal framework for adenocarcinoma biomarker analysis and evidence-grounded targeted-therapy matching.
            Built to state what it knows, what it does not, and which test would settle it.
          </p>
        </div>
        <div>
          <p className="eyebrow">Explore</p>
          <ul className="mt-2 space-y-0.5 text-sm">
            <li><Link href="/workspace" className="inline-block py-1.5 hover:underline">Case workspace</Link></li>
            <li><Link href="/knowledge" className="inline-block py-1.5 hover:underline">Evidence base</Link></li>
            <li><Link href="/cases" className="inline-block py-1.5 hover:underline">Reference cases</Link></li>
            <li><Link href="/evidence" className="inline-block py-1.5 hover:underline">Measured performance</Link></li>
            <li><Link href="/about" className="inline-block py-1.5 hover:underline">Method &amp; limitations</Link></li>
          </ul>
        </div>
        <div>
          <p className="eyebrow">Sources</p>
          <ul className="mt-3 space-y-2 text-sm" style={{ color: "var(--ink-2)" }}>
            <li>FDA drug labels (openFDA, CC0)</li>
            <li>CIViC evidence (CC0)</li>
            <li>TCGA, CPTAC, LIDC-IDRI (public cohorts)</li>
          </ul>
        </div>
      </div>
      <div className="border-t hair">
        <p className="mx-auto max-w-[1200px] px-4 py-5 text-xs leading-relaxed sm:px-6" style={{ color: "var(--muted)" }}>
          Research use only. MAD-REC is not a medical device, has not been clinically validated, and must not be used to diagnose or treat patients.
          Treatment decisions belong to qualified clinicians working from current prescribing information.
        </p>
      </div>
    </footer>
  );
}
