// Decorative, deterministic "H&E-like" tissue field. Purely illustrative; carries no data.
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}

export function TissueArt({ className = "" }: { className?: string }) {
  const r = rng(20261116);
  const W = 900, H = 640;
  const glands = Array.from({ length: 9 }, () => ({ x: 80 + r() * 740, y: 70 + r() * 500, rx: 46 + r() * 64, ry: 34 + r() * 48, rot: r() * 180 }));
  const nuclei: { x: number; y: number; rx: number; ry: number; rot: number; o: number }[] = [];
  glands.forEach((g) => {
    const n = 16 + Math.floor(r() * 12);
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2 + r() * 0.2;
      const rad = 1 + r() * 0.12;
      const px = g.rx * rad * Math.cos(a), py = g.ry * rad * Math.sin(a);
      const c = Math.cos((g.rot * Math.PI) / 180), s = Math.sin((g.rot * Math.PI) / 180);
      nuclei.push({ x: g.x + px * c - py * s, y: g.y + px * s + py * c, rx: 5 + r() * 3.2, ry: 3.6 + r() * 2.6, rot: r() * 180, o: 0.55 + r() * 0.45 });
    }
  });
  for (let i = 0; i < 150; i++) nuclei.push({ x: r() * W, y: r() * H, rx: 3 + r() * 2.8, ry: 2.4 + r() * 2.2, rot: r() * 180, o: 0.22 + r() * 0.35 });
  const fibres = Array.from({ length: 26 }, () => ({ x: r() * W, y: r() * H, len: 60 + r() * 140, rot: r() * 180 }));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className={className} role="img" aria-label="Illustration of stained glandular tissue" preserveAspectRatio="xMidYMid slice">
      <defs>
        <radialGradient id="ground" cx="40%" cy="35%" r="85%">
          <stop offset="0" stopColor="#f3c9d8" /><stop offset=".6" stopColor="#e9a9c0" /><stop offset="1" stopColor="#d98aa9" />
        </radialGradient>
        <radialGradient id="lumen" cx="50%" cy="50%" r="50%"><stop offset="0" stopColor="#fbe9f0" /><stop offset="1" stopColor="#f0bdd1" /></radialGradient>
        <filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" seed="4" /><feColorMatrix values="0 0 0 0 .35  0 0 0 0 .1  0 0 0 0 .25  0 0 0 .22 0" /><feComposite in2="SourceGraphic" operator="in" /></filter>
      </defs>
      <rect width={W} height={H} fill="url(#ground)" />
      {fibres.map((f, i) => (<rect key={i} x={f.x} y={f.y} width={f.len} height="2.2" rx="1.1" fill="#c9708f" opacity=".28" transform={`rotate(${f.rot} ${f.x} ${f.y})`} />))}
      {glands.map((g, i) => (<ellipse key={i} cx={g.x} cy={g.y} rx={g.rx * 0.82} ry={g.ry * 0.82} fill="url(#lumen)" transform={`rotate(${g.rot} ${g.x} ${g.y})`} />))}
      <g className="tissue-nuclei">
        {nuclei.map((n, i) => (<ellipse key={i} cx={n.x} cy={n.y} rx={n.rx} ry={n.ry} fill="#3a3f93" opacity={n.o} transform={`rotate(${n.rot} ${n.x} ${n.y})`} />))}
      </g>
      <rect width={W} height={H} fill="#fff" filter="url(#grain)" opacity=".5" />
    </svg>
  );
}
