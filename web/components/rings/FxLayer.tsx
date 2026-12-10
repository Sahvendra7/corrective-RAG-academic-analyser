/** The fixed overlay the flights draw into, plus the gold gradient every band's top face uses. */
export function FxLayer() {
  return (
    <>
      <svg width="0" height="0" style={{ position: "absolute" }} aria-hidden>
        <defs>
          <linearGradient id="gold" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#8a5a12" />
            <stop offset=".35" stopColor="#f2b631" />
            <stop offset=".5" stopColor="#fff0b8" />
            <stop offset=".65" stopColor="#f2b631" />
            <stop offset="1" stopColor="#7a4a10" />
          </linearGradient>
        </defs>
      </svg>
      <div id="fx" aria-hidden>
        <svg className="trails" id="trails" />
      </div>
    </>
  );
}
