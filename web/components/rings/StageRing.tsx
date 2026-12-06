import { Band } from "./Band";

export type RingState = "empty" | "waiting" | "running" | "done" | "ghost";

/** A 22 px slot: dashed when empty, slowly spinning while waiting, coin-spinning while running, still and glowing when done. */
export function StageRing({ state, ...rest }: { state: RingState } & React.HTMLAttributes<HTMLSpanElement>) {
  return (
    <span aria-hidden data-ring-slot data-ring={state} className="ring-slot" {...rest}>
      {state !== "empty" && <Band size={22} spin={state === "running" ? "coin" : state === "waiting" ? "idle" : "none"} />}
    </span>
  );
}

/** A small static ring used as an icon (New chat, Notebook, note cards). */
export function RingIcon({ tilt = 62 }: { tilt?: number }) {
  return (
    <span aria-hidden className="ring-icon">
      <Band size={18} tilt={tilt} />
    </span>
  );
}
