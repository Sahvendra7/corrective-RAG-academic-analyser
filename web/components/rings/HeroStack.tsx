"use client";

import { useEffect, useImperativeHandle, useRef } from "react";
import { Band } from "./Band";
import { prefersReducedMotion } from "./tween";

export const BIG = 130;
export const GAP = 30;

export type HeroStackHandle = { el: () => HTMLDivElement | null; bands: () => HTMLElement[]; stopWave: () => void };

/** Five tilted bands spinning at their own speeds, with a slow wave running up the stack. */
export function HeroStack({ ref }: { ref?: React.Ref<HeroStackHandle> }) {
  const el = useRef<HTMLDivElement>(null);
  const waving = useRef(true);

  useImperativeHandle(ref, () => ({
    el: () => el.current,
    bands: () => [...(el.current?.children ?? [])] as HTMLElement[],
    stopWave: () => {
      waving.current = false;
    },
  }));

  useEffect(() => {
    if (prefersReducedMotion()) return;
    waving.current = true;
    let raf = 0;
    const loop = (now: number) => {
      if (!waving.current || !el.current) return;
      [...el.current.children].forEach((child, i) => {
        const b = child as HTMLElement;
        const ph = (now / 1000) * 1.7 - (4 - i) * 0.75;
        b.style.top = `${i * GAP + Math.sin(ph) * 3.5}px`;
        b.style.transform = `rotateX(${74 + Math.sin(ph + 1.3) * 4}deg) rotateY(${Math.cos(ph) * 5}deg) rotateZ(${i * 37}deg)`;
      });
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <div ref={el} data-hero-stack aria-hidden className="hero-stack breathe">
      {[0, 1, 2, 3, 4].map((i) => (
        <Band key={i} size={BIG} spin="idle" duration={5 + i * 1.3} style={{ top: i * GAP, transform: `rotateX(74deg) rotateZ(${i * 37}deg)` }} />
      ))}
    </div>
  );
}
