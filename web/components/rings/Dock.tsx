import { Band } from "./Band";

/** The composer's dock: the stage rings come home here after an answer. `flash` replays the flash. */
export function Dock({ count, flash }: { count: number; flash: number }) {
  return (
    <span key={flash} data-dock aria-hidden className={`ring-dock ${flash ? "flash" : ""}`}>
      {Array.from({ length: count }, (_, i) => (
        <Band key={i} size={20} tilt={74} style={{ top: 2 + i * 4 }} />
      ))}
    </span>
  );
}
