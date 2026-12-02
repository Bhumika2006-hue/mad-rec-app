"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { Menu, X } from "lucide-react";

const LINKS = [
  { href: "/workspace", label: "Workspace" },
  { href: "/knowledge", label: "Evidence base" },
  { href: "/cases", label: "Reference cases" },
  { href: "/evidence", label: "Performance" },
  { href: "/about", label: "Method & limits" },
];

export function Nav() {
  const path = usePathname();
  const [open, setOpen] = useState(false);
  return (
    <header className="no-print sticky top-0 z-40 border-b hair backdrop-blur" style={{ background: "color-mix(in srgb, var(--bg) 88%, transparent)" }}>
      <div className="mx-auto flex max-w-[1200px] items-center justify-between px-4 py-1.5 sm:px-6">
        <Link href="/" className="flex min-h-[44px] items-center gap-2.5" aria-label="MAD-REC home" onClick={() => setOpen(false)}>
          <Logo />
          <span className="display text-[1.35rem]">MAD<span style={{ color: "var(--eosin)" }}>-</span>REC</span>
        </Link>
        <nav className="hidden items-center gap-1 lg:flex" aria-label="Primary">
          {LINKS.map((l) => (
            <Link key={l.href} href={l.href} className="rounded-lg px-3.5 py-2 text-sm font-medium transition-colors hover:bg-[var(--bg-2)]"
              style={{ color: path.startsWith(l.href) ? "var(--heme)" : "var(--ink-2)" }} aria-current={path.startsWith(l.href) ? "page" : undefined}>{l.label}</Link>
          ))}
          <Link href="/workspace" className="btn ml-2 !py-2 text-sm">Open workspace</Link>
        </nav>
        <button className="grid h-11 w-11 place-items-center rounded-lg lg:hidden" aria-label={open ? "Close menu" : "Open menu"} aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? <X size={22} /> : <Menu size={22} />}
        </button>
      </div>
      {open && (
        <nav className="border-t hair px-4 pb-4 lg:hidden" aria-label="Mobile">
          {LINKS.map((l) => (
            <Link key={l.href} href={l.href} onClick={() => setOpen(false)} className="block border-b hair py-3.5 text-base font-medium">{l.label}</Link>
          ))}
        </nav>
      )}
    </header>
  );
}

export function Logo({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="16" cy="16" r="15" fill="var(--eosin-soft)" stroke="var(--eosin)" strokeWidth="1.2" />
      <circle cx="11" cy="13" r="4.6" fill="var(--heme)" />
      <circle cx="20.5" cy="11" r="3.2" fill="var(--heme)" opacity=".8" />
      <circle cx="19" cy="20" r="4" fill="var(--heme)" opacity=".92" />
      <circle cx="9.5" cy="21.5" r="2.2" fill="var(--heme)" opacity=".6" />
    </svg>
  );
}
