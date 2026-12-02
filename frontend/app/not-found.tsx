import Link from "next/link";

export default function NotFound() {
  return (
    <div className="mx-auto max-w-[720px] px-4 py-24 text-center sm:px-6">
      <p className="eyebrow">404</p>
      <h1 className="display mt-3 text-5xl">This page does not exist.</h1>
      <p className="mx-auto mt-4 max-w-md text-sm leading-relaxed" style={{ color: "var(--ink-2)" }}>The address may be mistyped or the page may have moved.</p>
      <div className="mt-8 flex justify-center gap-3"><Link href="/" className="btn">Go home</Link><Link href="/workspace" className="btn ghost">Open workspace</Link></div>
    </div>
  );
}
