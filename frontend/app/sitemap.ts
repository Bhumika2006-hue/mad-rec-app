import type { MetadataRoute } from "next";

const BASE = "https://mad-rec.vercel.app";
export default function sitemap(): MetadataRoute.Sitemap {
  return ["", "/workspace", "/knowledge", "/cases", "/evidence", "/about"].map((p) => ({ url: BASE + p, changeFrequency: "weekly", priority: p === "" ? 1 : 0.7 }));
}
