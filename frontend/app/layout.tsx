import type { Metadata, Viewport } from "next";
import { Hanken_Grotesk, JetBrains_Mono, Newsreader } from "next/font/google";
import "./globals.css";
import { Nav } from "@/components/Nav";
import { Footer } from "@/components/Footer";

const display = Newsreader({ subsets: ["latin"], variable: "--font-newsreader", style: ["normal", "italic"], display: "swap" });
const sans = Hanken_Grotesk({ subsets: ["latin"], variable: "--font-hanken", display: "swap" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jbmono", display: "swap" });

export const metadata: Metadata = {
  title: { default: "MAD-REC | Evidence-grounded adenocarcinoma decision support", template: "%s | MAD-REC" },
  description: "Research-use-only multimodal framework for adenocarcinoma biomarker analysis and evidence-grounded targeted-therapy matching, with calibrated uncertainty and full provenance.",
  robots: { index: true, follow: true },
  metadataBase: new URL("https://mad-rec.vercel.app"),
  openGraph: { title: "MAD-REC", description: "Research-use-only, evidence-grounded adenocarcinoma biomarker analysis and targeted-therapy matching.", type: "website", siteName: "MAD-REC" },
  twitter: { card: "summary", title: "MAD-REC", description: "Research-use-only, evidence-grounded adenocarcinoma decision support." },
};
export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#f5f2ea" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${sans.variable} ${mono.variable}`}>
      <body>
        <div className="no-print border-b hair" style={{ background: "var(--heme)", color: "#fff" }}>
          <p className="mx-auto max-w-[1200px] px-4 py-2 text-[11.5px] leading-snug sm:px-6 sm:text-xs">
            <strong className="mono tracking-wider">RESEARCH USE ONLY</strong>
            <span className="opacity-80"> &nbsp;·&nbsp; Not a medical device. Not for clinical decision-making. Upload de-identified data only.</span>
          </p>
        </div>
        <noscript><p className="p-4 text-center text-sm">MAD-REC needs JavaScript to analyse cases.</p></noscript>
        <Nav />
        <main id="main">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
