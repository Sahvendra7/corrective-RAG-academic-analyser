// The ring flights, ported from the reference's functions of the same names. Timings are the spec's ring table.
import { buildBand, type Spin } from "./Band";
import { BIG, GAP } from "./HeroStack";
import { E, cancelTweens, currentGeneration, lerp, tween, wait } from "./tween";

type Pt = { x: number; y: number };
type Flyer = HTMLDivElement & { trail?: (p: Pt, scale: number) => void; drop: () => void };

const NS = "http://www.w3.org/2000/svg";
const fx = () => document.getElementById("fx");
const trails = () => document.getElementById("trails");
const center = (el: Element): Pt => {
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
};

/** Stops every flight in progress and clears the overlay (a new question was sent). */
export function cancelFlights(): void {
  cancelTweens();
  fx()?.querySelectorAll(":scope > :not(#trails)").forEach((n) => n.remove());
  const t = trails();
  if (t) t.innerHTML = "";
}

/** Parked off-screen until its first pose, so it never flashes at the corner; leaves a streak of its last 7 positions. */
function flyer(id: string, spin: Spin = "fast", trail = true): Flyer {
  const b = buildBand(BIG, { spin }) as Flyer;
  b.id = id;
  b.style.transform = "translate3d(-9999px,0,0)";
  fx()?.append(b);
  b.drop = () => b.remove();
  if (trail) {
    const pl = document.createElementNS(NS, "polyline");
    trails()?.append(pl);
    const pts: Pt[] = [];
    b.trail = (p, scale) => {
      pts.push(p);
      if (pts.length > 7) pts.shift();
      pl.setAttribute("points", pts.map((q) => `${q.x.toFixed(1)},${q.y.toFixed(1)}`).join(" "));
      pl.style.strokeWidth = String(Math.max(1.5, BIG * scale * 0.16));
    };
    b.drop = () => {
      pl.remove();
      b.remove();
    };
  }
  return b;
}

function pose(b: Flyer, p: Pt, { scale = 1, rotZ = 0, rotY = 0, rotX = 0 } = {}) {
  b.trail?.(p, scale);
  b.style.transform = `translate3d(${p.x - BIG / 2}px,${p.y - BIG / 2}px,0) rotateZ(${rotZ}deg) rotateY(${rotY}deg) rotateX(${rotX}deg) scale(${scale})`;
}

function tether(from: Pt) {
  const l = document.createElementNS(NS, "line");
  trails()?.append(l);
  const set = (to: Pt) => {
    l.setAttribute("x1", String(from.x));
    l.setAttribute("y1", String(from.y));
    l.setAttribute("x2", String(to.x));
    l.setAttribute("y2", String(to.y));
  };
  set(from);
  return { set, fade: (ms: number) => tween(ms, (e) => (l.style.opacity = String(1 - e)), { ease: E.linear }).then(() => l.remove()) };
}

let seed = 7;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

function burst(at: Pt, { n = 16, reach = 46, dur = 800 } = {}) {
  const sparks = Array.from({ length: n }, (_, i) => {
    const s = document.createElement("span");
    s.className = "spark";
    s.style.width = `${reach * (0.5 + rnd() * 0.6)}px`;
    fx()?.append(s);
    return { s, a: (i * 360) / n + rnd() * 14 };
  });
  const flash = flyer("flash", "fast", false);
  return tween(
    dur,
    (e) => {
      for (const { s, a } of sparks) {
        s.style.transform = `translate(${at.x}px,${at.y}px) rotate(${a}deg) translateX(${6 + reach * 0.9 * e}px) scaleX(${1 - e * 0.7})`;
        s.style.opacity = String(1 - e);
      }
      pose(flash, at, { scale: lerp(0.12, 0.5, e) });
      flash.style.opacity = String(1 - e);
    },
    { ease: E.out3 },
  ).then(() => {
    sparks.forEach(({ s }) => s.remove());
    flash.drop();
  });
}

async function giant(at: Pt) {
  const g = flyer("giant", "fast", false);
  await tween(200, (e) => pose(g, at, { scale: lerp(0.1, 0.95, e) }), { ease: E.out3 });
  await tween(150, (e) => pose(g, at, { scale: 0.95, rotX: 78 * e }), { ease: E.out3 });
  await tween(
    400,
    (e) => {
      pose(g, at, { scale: 0.95 + 0.1 * e, rotX: 78 });
      g.style.opacity = String(1 - e);
    },
    { ease: E.linear },
  );
  g.drop();
}

/** A ring leaves the recalled note and lands in the chip's slot, with a small burst. */
export async function memoryFlight(fromNote: Element, toSlot: Element): Promise<void> {
  const S = center(fromNote),
    T = center(toSlot);
  const r = flyer("ring-mem"),
    line = tether(S),
    ang = (Math.atan2(T.y - S.y, T.x - S.x) * 180) / Math.PI;
  await tween(
    300,
    (e) => {
      const p = { x: lerp(S.x, T.x, e), y: lerp(S.y, T.y, e) };
      pose(r, p, { scale: 22 / BIG, rotZ: ang, rotY: 55 * (1 - e) });
      line.set(p);
    },
    { ease: E.expoOut },
  );
  r.drop();
  void line.fade(500);
  void burst(T, { n: 8, reach: 18, dur: 500 });
}

/**
 * Charge, chain launch, hold and settle: five rings leave `source` (the hero stack, or the dock for a
 * follow-up) and settle one by one into `targets` (the four stage slots and the note slot).
 * `onLanded(k)` fires as ring k reaches its slot.
 */
export async function launch(source: HTMLElement, bands: HTMLElement[], targets: Element[], onLanded: (k: number) => void): Promise<void> {
  const gen = currentGeneration();
  if (bands.length) {
    // charge: the stack tightens to 60 % spacing, levels out and brightens
    const top0 = bands.map((b) => parseFloat(b.style.top) || 0);
    await tween(
      200,
      (e) => {
        bands.forEach((b, i) => {
          b.style.top = `${lerp(top0[i], 2 * GAP + (i - 2) * GAP * 0.6, e)}px`;
          if (e > 0.5) b.style.transform = `rotateX(74deg) rotateZ(${i * 37}deg)`;
        });
        source.style.filter = `brightness(${1 + 0.5 * e})`;
      },
      { ease: E.in3 },
    );
    await wait(30);
  }
  if (gen !== currentGeneration()) return;
  // chain launch along a straight line toward the first stage: 140 ms each, 33 ms apart, expo out
  const S = center(source),
    T0 = center(targets[0]);
  const dx = T0.x - S.x,
    dy = T0.y - S.y,
    dist = Math.hypot(dx, dy) || 1,
    u = { x: dx / dist, y: dy / dist };
  const ang = (Math.atan2(dy, dx) * 180) / Math.PI,
    c = 0.42,
    sp = 1.4 * BIG * c;
  const L = Math.min(dist * 0.8, 4 * sp + 40);
  const rings = targets.map((_, k) => flyer(`ring-${k}`));
  const D = rings.map((_, k) => L - k * sp);
  const line = tether(S);
  const posOf = (k: number, e: number) => ({ x: S.x + u.x * D[k] * e, y: S.y + u.y * D[k] * e });
  rings.forEach((r) => (r.style.opacity = "0"));
  await Promise.all(
    rings.map((r, k) =>
      tween(
        140,
        (e, t) => {
          if (t > 0) {
            if (bands[k]) bands[k].style.opacity = "0";
            r.style.opacity = "1";
          }
          const p = posOf(k, e);
          pose(r, p, { scale: lerp(1, c, e), rotZ: ang, rotX: 74 * (1 - e), rotY: 55 * e });
          if (k === 0) line.set(p);
        },
        { delay: k * 33, ease: E.expoOut },
      ),
    ),
  );
  source.style.filter = "";
  // hold with a 6 px drift
  await tween(
    230,
    (e) =>
      rings.forEach((r, k) => {
        const p = posOf(k, 1);
        p.x += u.x * 6 * e;
        p.y += u.y * 6 * e;
        pose(r, p, { scale: c, rotZ: ang, rotY: 55 });
        if (k === 0) line.set(p);
      }),
    { ease: E.linear },
  );
  void line.fade(300);
  if (gen !== currentGeneration()) return;
  // settle: each ring curves into its slot, 600 ms each, 100 ms apart, its plane following the path
  await Promise.all(
    rings.map((r, k) => {
      const A = posOf(k, 1);
      A.x += u.x * 6;
      A.y += u.y * 6;
      const B = center(targets[k]);
      const C = { x: (A.x + B.x) / 2 - u.y * 60, y: (A.y + B.y) / 2 + u.x * 60 };
      return tween(
        600,
        (e) => {
          const v = 1 - e;
          const p = { x: v * v * A.x + 2 * v * e * C.x + e * e * B.x, y: v * v * A.y + 2 * v * e * C.y + e * e * B.y };
          const tx = 2 * v * (C.x - A.x) + 2 * e * (B.x - C.x),
            ty = 2 * v * (C.y - A.y) + 2 * e * (B.y - C.y);
          pose(r, p, { scale: lerp(c, 22 / BIG, e), rotZ: (Math.atan2(ty, tx) * 180) / Math.PI, rotY: 55 * v });
        },
        { delay: k * 100, ease: E.inOut },
      ).then(() => {
        r.drop();
        if (gen === currentGeneration()) onLanded(k);
      });
    }),
  );
}

/** Fold home: the stage rings bunch to 11 px spacing and fly into the dock as one 870 ms move. */
export async function goHome(slots: Element[], dock: Element): Promise<void> {
  const P = slots.map(center);
  const u0 = { x: P[3].x - P[0].x, y: P[3].y - P[0].y };
  const n0 = Math.hypot(u0.x, u0.y) || 1,
    u = { x: u0.x / n0, y: u0.y / n0 };
  const rings = slots.map((_, k) => {
    const r = flyer(`home-${k}`);
    pose(r, P[k], { scale: 22 / BIG });
    return r;
  });
  const Dk = center(dock);
  const off = (k: number) => ({ x: u.x * (k - 3) * 11, y: u.y * (k - 3) * 11 });
  await tween(
    870,
    (_, t) => {
      const c = E.inOut(Math.min(1, t / 0.425)),
        s = E.in3(t);
      const base = { x: lerp(P[3].x, Dk.x, s), y: lerp(P[3].y, Dk.y, s) };
      rings.forEach((r, k) => {
        const o = off(k),
          spread = { x: lerp(P[k].x - P[3].x, o.x, c), y: lerp(P[k].y - P[3].y, o.y, c) };
        pose(
          r,
          { x: base.x + spread.x * (1 - s * 0.7), y: base.y + spread.y * (1 - s * 0.7) + (k - 1.5) * 4 * s },
          { scale: lerp(22, 20, s) / BIG, rotY: 50 * c * (1 - s), rotX: 74 * s },
        );
      });
    },
    { ease: E.linear },
  );
  rings.forEach((r) => r.drop());
}

/** A tethered flight from the note slot to the new card, then a spark burst and the giant ring. */
export async function noteFlight(fromSlot: Element, card: Element): Promise<void> {
  const S = center(fromSlot),
    T = center(card);
  const r = flyer("ring-note"),
    line = tether(S),
    ang = (Math.atan2(T.y - S.y, T.x - S.x) * 180) / Math.PI;
  await tween(
    300,
    (e) => {
      const p = { x: lerp(S.x, T.x, e), y: lerp(S.y, T.y, e) };
      pose(r, p, { scale: lerp(22, 30, e) / BIG, rotZ: ang, rotY: 55 });
      line.set(p);
    },
    { ease: E.expoOut },
  );
  r.drop();
  card.classList.remove("note-landed");
  void (card as HTMLElement).offsetWidth;
  card.classList.add("note-landed");
  const effects = [burst(T), giant(T)];
  void line.fade(800);
  await Promise.all(effects);
}

/** Resolves with the element once it is in the DOM (or null after `ms`). */
export function whenPresent(selector: string, ms = 2000): Promise<Element | null> {
  return new Promise((resolve) => {
    const start = performance.now();
    const look = () => {
      const el = document.querySelector(selector);
      if (el || performance.now() - start > ms) return resolve(el);
      requestAnimationFrame(look);
    };
    look();
  });
}
