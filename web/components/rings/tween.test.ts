import { afterEach, describe, expect, it, vi } from "vitest";
import { E, tween } from "./tween";

afterEach(() => vi.unstubAllGlobals());

describe("tween", () => {
  it("resolves immediately with update(1, 1) under reduced motion", async () => {
    vi.stubGlobal("matchMedia", () => ({ matches: true }));
    const raf = vi.fn();
    vi.stubGlobal("requestAnimationFrame", raf);
    const update = vi.fn();
    await tween(600, update, { delay: 100 });
    expect(update).toHaveBeenCalledExactlyOnceWith(1, 1);
    expect(raf).not.toHaveBeenCalled();
  });

  it("runs frames until t reaches 1", async () => {
    vi.stubGlobal("matchMedia", () => ({ matches: false }));
    let now = 0;
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => setTimeout(() => cb((now += 50)), 0));
    const seen: number[] = [];
    await tween(200, (_, t) => seen.push(t), { ease: E.linear });
    expect(seen.at(-1)).toBe(1);
    expect(seen.length).toBeGreaterThanOrEqual(4);
  });
});

it("expoOut covers at least 70% of the distance at t = 1/3", () => {
  expect(E.expoOut(1 / 3)).toBeGreaterThanOrEqual(0.7);
  expect(E.expoOut(1)).toBe(1);
  expect(E.inOut(0.5)).toBeCloseTo(0.5);
});
