"use client";

import { Fragment, useState } from "react";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import type { Draft, Evidence, Result } from "@/lib/types";

const CITE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

function place(e: Evidence): string {
  return [e.section, e.pages].filter(Boolean).join(", ");
}

function Chip({ n, e }: { n: number; e: Evidence }) {
  const [open, setOpen] = useState(false);
  return (
    // the preview card opens on hover only; focus opens it too, for keyboard users
    <HoverCard open={open} onOpenChange={setOpen}>
      <HoverCardTrigger
        delay={150}
        closeDelay={100}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        render={
          <button
            type="button"
            aria-label={`Source ${n}`}
            className="mx-0.5 rounded-[4px] bg-gold px-[5px] py-px align-[2px] font-sans text-xs font-medium text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gold"
          />
        }
      >
        {n}
      </HoverCardTrigger>
      <HoverCardContent className="w-80 border border-line bg-panel text-paper">
        <p className="text-xs font-semibold">{e.title || e.arxiv_id || e.url}</p>
        {place(e) && <p className="text-xs text-muted">{place(e)}</p>}
        <p className="mt-2 font-serif text-sm leading-relaxed">{e.text}</p>
      </HoverCardContent>
    </HoverCard>
  );
}

/** Answer text with [n] markers turned into chips; a number with no passage stays plain text. */
function withCitations(text: string, evidence: Evidence[]) {
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(CITE)) {
    const nums = m[1].split(",").map((x) => Number(x.trim()));
    if (!nums.every((n) => evidence[n - 1])) continue;
    parts.push(text.slice(last, m.index));
    parts.push(
      <Fragment key={m.index}>
        {nums.map((n) => (
          <Chip key={n} n={n} e={evidence[n - 1]} />
        ))}
      </Fragment>,
    );
    last = m.index + m[0].length;
  }
  parts.push(text.slice(last));
  return parts;
}

/** What the claim check found wrong; nothing when it passed or has not run yet. */
function CheckNote({ grounding }: { grounding: Result["grounding"] }) {
  const { verifier_failed, hallucination, reasoning, unsupported_claims: claims = [], unsupported_numbers: numbers = [] } = grounding;
  const unexplained = hallucination && !verifier_failed && !claims.length; // flagged without naming a claim
  if (!verifier_failed && !unexplained && !claims.length && !numbers.length) return null;
  return (
    <div role="note" aria-label="Claim check" className="mt-3 max-w-[64ch] rounded-md border border-line bg-panel px-3.5 py-2.5 text-sm">
      {verifier_failed && <p>The claim check could not run, so this answer is unchecked.</p>}
      {unexplained && <p>The sources may not support this answer. {reasoning}</p>}
      {claims.length > 0 && (
        <>
          <p>The sources may not support these statements:</p>
          <ul className="mt-1 list-disc pl-5 text-muted">
            {claims.map((c, i) => (
              <li key={i}>{c}</li>
            ))}
          </ul>
        </>
      )}
      {numbers.length > 0 && <p>Numbers not found in any source: {numbers.join(", ")}</p>}
    </div>
  );
}

export function AnswerBlock({ result }: { result: Draft & Partial<Pick<Result, "grounding">> }) {
  const text = result.answer_text || result.answer;
  const cited = result.evidence.filter((e) => e.cited);
  return (
    <div>
      <div data-testid="answer" className="max-w-[64ch] font-serif text-lg leading-relaxed whitespace-pre-wrap">
        {withCitations(text, result.evidence)}
      </div>
      {cited.length > 0 && (
        <ol className="mt-2.5 text-[13px] text-muted">
          {cited.map((e) => (
            <li key={e.n}>
              {e.n}. {e.title || e.url}
              {e.arxiv_id && ` (${e.arxiv_id})`}
              {place(e) && `, ${place(e)}`}
            </li>
          ))}
        </ol>
      )}
      {result.grounding && <CheckNote grounding={result.grounding} />}
    </div>
  );
}
