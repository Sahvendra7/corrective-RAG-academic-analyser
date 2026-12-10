// A band is a short solid gold cylinder: outer and inner walls of CSS-3D facets, a top face with
// grooves and ticks, a bottom face and (from 40 px) a glow. Geometry follows the spec's ring table.
import { type CSSProperties, memo } from "react";

const SHEEN = "linear-gradient(#6b3f0c 0%, #b9791d 22%, #ffe9a6 52%, #e5a63c 72%, #7a4a10 100%)";
const INNER = "linear-gradient(#3a2206, #8a5512 50%, #3a2206)";
const NOTCH = "linear-gradient(90deg, transparent 38%, rgba(58,30,4,.7) 50%, transparent 62%), ";

type Facet = { wall: "outer" | "inner"; style: CSSProperties };
type Face = { z: number; cls: string; html: string };
export type BandParts = { facets: Facet[]; faces: Face[] };

const cache = new Map<number, BandParts>();

export function bandParts(size: number): BandParts {
  const hit = cache.get(size);
  if (hit) return hit;
  const R = size / 2,
    r = R * 0.8,
    H = Math.max(2.5, size * 0.17);
  const N = Math.round(Math.min(40, Math.max(12, size / 3.2)));
  const facets: Facet[] = [];
  const wall = (rad: number, bg: string, inward: boolean) => {
    const w = +(2 * rad * Math.tan(Math.PI / N) * 1.04).toFixed(3); // rounded: server and browser trig differ in the last digit
    for (let i = 0; i < N; i++) {
      const a = (i * 360) / N;
      const shade = (0.45 * (1 - (0.5 + 0.5 * Math.cos(((a - 210) * Math.PI) / 180)))).toFixed(2); // key light, upper left
      facets.push({
        wall: inward ? "inner" : "outer",
        style: {
          width: w,
          height: H,
          left: R - w / 2,
          top: R - H / 2,
          background: `linear-gradient(rgba(20,10,0,${shade}),rgba(20,10,0,${shade})),${i % 5 === 0 && !inward ? NOTCH : ""}${bg}`,
          transform: `rotateZ(${a}deg) translateY(${-rad}px) rotateX(${inward ? -90 : 90}deg)`,
        },
      });
    }
  };
  wall(R, SHEEN, false);
  wall(r, INNER, true);
  const ticks = Array.from({ length: 10 }, (_, i) => {
    const a = (i * Math.PI) / 5;
    const n = (v: number) => v.toFixed(2); // server and browser trig can differ in the last digit
    return `<line x1="${n(41.5 * Math.cos(a))}" y1="${n(41.5 * Math.sin(a))}" x2="${n(48.5 * Math.cos(a))}" y2="${n(48.5 * Math.sin(a))}"/>`;
  }).join("");
  const faces: Face[] = [];
  if (size >= 40) faces.push({ z: 0, cls: "glow", html: `<circle r="45" fill="none" stroke="#ffb938" stroke-width="14"/>` });
  faces.push({ z: -H / 2, cls: "", html: `<circle r="45" fill="none" stroke-width="10" stroke="#5c370b"/>` });
  faces.push({
    z: H / 2,
    cls: "top",
    html:
      `<circle r="45" fill="none" stroke-width="10" stroke="url(#gold)"/>` +
      (size >= 24
        ? `<g fill="none" stroke="#6b3f0c" stroke-width=".7" opacity=".7"><circle r="42.6"/><circle r="47.4"/></g>` +
          `<g stroke="#5a3306" stroke-width="1.2" opacity=".55">${ticks}</g>`
        : ""),
  });
  // the browser serialises innerHTML with explicit close tags; match it or hydration warns
  for (const f of faces) f.html = f.html.replace(/<(\w+)([^>]*?)\s*\/>/g, "<$1$2></$1>");
  const parts = { facets, faces };
  cache.set(size, parts);
  return parts;
}

export type Spin = "idle" | "fast" | "coin" | "none";

export const Band = memo(function Band({
  size,
  tilt = 0,
  spin = "none",
  duration,
  style,
}: {
  size: number;
  tilt?: number;
  spin?: Spin;
  duration?: number;
  style?: CSSProperties;
}) {
  const { facets, faces } = bandParts(size);
  return (
    <div
      className={`band ${spin === "none" ? "" : spin}`}
      style={{ "--s": `${size}px`, ...(duration ? { "--d": `${duration}s` } : {}), transform: `rotateX(${tilt}deg)`, ...style } as CSSProperties}
    >
      <div className="spin">
        {facets.map((f, i) => (
          <i key={i} className="f" data-wall={f.wall} style={f.style} />
        ))}
        {faces.map((f, i) => (
          <svg key={`s${i}`} viewBox="-50 -50 100 100" className={f.cls || undefined} style={{ transform: `translateZ(${f.z}px)` }} dangerouslySetInnerHTML={{ __html: f.html }} />
        ))}
      </div>
    </div>
  );
});

/** The same band as a detached DOM node, for the flyers in the FX layer. */
export function buildBand(size: number, { tilt = 0, spin = "none" as Spin } = {}): HTMLDivElement {
  const el = document.createElement("div");
  el.className = `band ${spin === "none" ? "" : spin}`;
  el.style.setProperty("--s", `${size}px`);
  el.style.transform = `rotateX(${tilt}deg)`;
  const spinEl = document.createElement("div");
  spinEl.className = "spin";
  const { facets, faces } = bandParts(size);
  for (const f of facets) {
    const i = document.createElement("i");
    i.className = "f";
    const s = f.style;
    i.style.cssText = `width:${s.width}px;height:${s.height}px;left:${s.left}px;top:${s.top}px;background:${s.background};transform:${s.transform}`;
    spinEl.append(i);
  }
  for (const f of faces) {
    const sv = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    sv.setAttribute("viewBox", "-50 -50 100 100");
    if (f.cls) sv.classList.add(f.cls);
    sv.style.transform = `translateZ(${f.z}px)`;
    sv.innerHTML = f.html;
    spinEl.append(sv);
  }
  el.append(spinEl);
  return el;
}
