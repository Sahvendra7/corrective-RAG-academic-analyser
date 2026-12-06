// Port of the reference's tween helper (docs/superpowers/specs/2026-12-06-ring-motion-reference.html).

export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export const E = {
  expoOut: (t: number) => (t === 1 ? 1 : 1 - Math.pow(2, -10 * t)),
  inOut: (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
  in3: (t: number) => t * t * t,
  out3: (t: number) => 1 - Math.pow(1 - t, 3),
  linear: (t: number) => t,
};

export function prefersReducedMotion(): boolean {
  return typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** Bumped to cancel every tween in flight: they resolve at once without further updates. */
let generation = 0;
export const cancelTweens = () => ++generation;
export const currentGeneration = () => generation;

export function wait(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, prefersReducedMotion() ? 0 : ms));
}

/** rAF tween: update(eased, t) each frame; jumps to the end under reduced motion. */
export function tween(
  ms: number,
  update: (e: number, t: number) => void,
  { delay = 0, ease = E.inOut }: { delay?: number; ease?: (t: number) => number } = {},
): Promise<void> {
  return new Promise((resolve) => {
    if (prefersReducedMotion()) {
      update(1, 1);
      return resolve();
    }
    const gen = generation;
    let start: number | null = null;
    const step = (now: number) => {
      if (gen !== generation) return resolve();
      if (start === null) start = now + delay;
      if (now >= start) {
        const t = Math.min(1, (now - start) / ms);
        update(ease(t), t);
        if (t >= 1) return resolve();
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}
