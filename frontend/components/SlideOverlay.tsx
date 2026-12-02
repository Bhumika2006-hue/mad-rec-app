"use client";
import { useEffect, useRef, useState } from "react";
import type { SlideResult } from "@/lib/types";

export function Overlay({ r, opacity }: { r: SlideResult; opacity: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  useEffect(() => { const i = new Image(); i.onload = () => setImg(i); i.src = `data:image/jpeg;base64,${r.slide.thumbnail_b64}`; }, [r]);
  useEffect(() => {
    const c = ref.current; if (!c || !img) return;
    c.width = img.width; c.height = img.height;
    const g = c.getContext("2d")!; g.drawImage(img, 0, 0);
    g.globalAlpha = opacity;
    for (const h of r.slide.heat) {
      const s = Math.max(h.size * c.width, 4); const cx = h.x * c.width, cy = h.y * c.height;
      g.fillStyle = `rgba(${Math.round(255 * h.w)}, ${Math.round(60 + 40 * (1 - h.w))}, ${Math.round(110 * (1 - h.w))}, ${0.15 + 0.7 * h.w})`;
      g.fillRect(cx - s / 2, cy - s / 2, s, s);
    }
  }, [img, r, opacity]);
  return <canvas ref={ref} className="h-auto w-full rounded-lg border hair" role="img" aria-label="Slide overview with attention overlay" />;
}
