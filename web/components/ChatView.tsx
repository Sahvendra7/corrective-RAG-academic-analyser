"use client";

import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import { AnswerBlock } from "@/components/AnswerBlock";
import { Composer } from "@/components/Composer";
import { NoteStatus } from "@/components/NoteStatus";
import { cancelFlights, goHome, launch, memoryFlight, noteFlight, whenPresent } from "@/components/rings/flights";
import { HeroStack, type HeroStackHandle } from "@/components/rings/HeroStack";
import { type RingState, StageRing } from "@/components/rings/StageRing";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { STAGES } from "@/lib/stages";
import type { Message } from "@/lib/types";
import { type ChatStreamState, type StageState, useChatStream } from "@/lib/useChatStream";

const HERO_TEXT = "Ask about any of the 480 indexed papers. Notes from your earlier chats are used to understand follow-ups.";

function UserTurn({ text, rewritten }: { text: string; rewritten?: string | null }) {
  return (
    <>
      <div className="mb-1.5 ml-auto w-fit max-w-[60ch] rounded-[14px_14px_4px_14px] bg-[#22304c] px-3.5 py-2.5">{text}</div>
      {rewritten && rewritten !== text && (
        <p className="mb-3 text-right text-[13px] text-muted">
          Searched for “<span className="text-paper">{rewritten}</span>”
        </p>
      )}
    </>
  );
}

const RING_OF: Record<StageState, RingState> = { idle: "waiting", running: "running", done: "done" };

function Stages({ stages, landed, home }: { stages: StageState[]; landed: number; home: boolean }) {
  return (
    <ol data-testid="stages" aria-label="Progress" className="mb-3.5 flex flex-wrap gap-[18px] text-[13px] text-muted">
      {STAGES.map((label, i) => (
        <li key={label} data-stage data-state={stages[i]} className="flex items-center gap-2 data-[state=done]:text-paper">
          <StageRing state={landed <= i ? "empty" : home ? "ghost" : RING_OF[stages[i]]} />
          {label}
        </li>
      ))}
    </ol>
  );
}

type Rings = { landed: number; home: boolean; recalled: boolean };

function LiveTurn({
  s,
  rings,
  onOpenNote,
  onRetry,
  onSaved,
}: {
  s: ChatStreamState;
  rings: Rings;
  onOpenNote: (id: string) => void;
  onRetry: () => void;
  onSaved: (noteId: string) => void;
}) {
  return (
    <div className="mb-8" data-live-turn>
      <UserTurn text={s.question} rewritten={s.rewritten} />
      {s.memory.length > 0 && (
        <div className="mb-4 flex flex-wrap items-center justify-end gap-2 text-[13px] text-muted">
          <StageRing state={rings.recalled ? "done" : "empty"} data-recall-slot="" />
          {s.memory.map((n) => (
            <button key={n.id} type="button" onClick={() => onOpenNote(n.id)} className="rounded-sm hover:text-paper">
              Used your note “<b className="font-medium text-gold-hi">{n.title}</b>”
            </button>
          ))}
        </div>
      )}
      <Stages stages={s.stages} landed={rings.landed} home={rings.home} />
      {s.draft && !s.result && (
        <p className="mb-2 text-sm text-muted">
          {s.streaming ? "Checking claims. This answer may change." : "The claim check did not finish, so this answer is unchecked."}
        </p>
      )}
      {(s.result ?? s.draft) && <AnswerBlock result={(s.result ?? s.draft)!} />}
      {s.error && (
        <div role="alert" className="flex flex-wrap items-center gap-3 rounded-md border border-line bg-panel px-3.5 py-2.5 text-sm">
          <span>{s.error.message}</span>
          <Button size="sm" variant="outline" onClick={onRetry} disabled={s.streaming}>
            Try again
          </Button>
        </div>
      )}
      {!s.error && (
        <NoteStatus
          messageId={s.streaming ? undefined : s.result?.message_id}
          ringLanded={rings.landed >= 5}
          onOpenNote={onOpenNote}
          onSaved={onSaved}
        />
      )}
    </div>
  );
}

function PastTurns({ messages, onOpenNote }: { messages: Message[]; onOpenNote: (id: string) => void }) {
  return messages.map((m) =>
    m.role === "user" ? (
      <UserTurn key={m.id} text={m.content} rewritten={m.standalone_query} />
    ) : (
      <div key={m.id} className="mb-8">
        {m.result ? <AnswerBlock result={m.result} /> : <p className="font-serif text-lg">{m.content}</p>}
        <NoteStatus messageId={m.id} onOpenNote={onOpenNote} />
      </div>
    ),
  );
}

/** Drives the ring flights for the live turn; flights are queued so each starts where the last ended. */
function useRingFlights(live: ChatStreamState | null, hero: React.RefObject<HeroStackHandle | null>) {
  const [rings, setRings] = useState<Rings>({ landed: 0, home: false, recalled: false });
  const [dock, setDock] = useState({ count: 0, flash: 0 });
  const run = useRef({ turn: -1, queue: Promise.resolve(), launched: false, homed: false, flown: new Set<string>() });
  const enqueue = useCallback((f: () => Promise<void>) => {
    run.current.queue = run.current.queue.then(f).catch(() => undefined);
  }, []);

  const turn = live?.turn;
  const started = !!live?.started || !!live?.stages.some((st) => st === "done");
  const answered = !!live?.result;
  const memoryId = live?.memory[0]?.id;

  // a new question cancels the flights of the last one
  useEffect(() => {
    if (turn === undefined || run.current.turn === turn) return;
    cancelFlights();
    run.current = { turn, queue: Promise.resolve(), launched: false, homed: false, flown: new Set() };
    setRings({ landed: 0, home: false, recalled: false });
  }, [turn, hero]);

  useEffect(() => {
    if (turn === undefined || !started || run.current.launched) return;
    run.current.launched = true;
    if (memoryId)
      enqueue(async () => {
        const [from, to] = [document.querySelector(`[data-note-card="${memoryId}"]`), await whenPresent("[data-recall-slot]")];
        if (from && to) await memoryFlight(from, to);
        setRings((r) => ({ ...r, recalled: true }));
      });
    enqueue(async () => {
      const stack = hero.current;
      const source = stack?.el() ?? document.querySelector<HTMLElement>("[data-dock]");
      const targets = [...document.querySelectorAll("[data-live-turn] [data-ring-slot]:not([data-recall-slot])")];
      if (stack) stack.stopWave();
      if (source && targets.length === 5) await launch(source, stack ? stack.bands() : [], targets, (k) => setRings((r) => ({ ...r, landed: Math.max(r.landed, k + 1) })));
      setRings((r) => ({ ...r, landed: 5 }));
    });
  }, [turn, started, memoryId, enqueue, hero]);

  useEffect(() => {
    if (turn === undefined || !answered || run.current.homed) return;
    run.current.homed = true;
    enqueue(async () => {
      const slots = [...document.querySelectorAll("[data-live-turn] [data-stage] [data-ring-slot]")];
      const dockEl = document.querySelector("[data-dock]");
      setRings((r) => ({ ...r, home: true }));
      if (slots.length === 4 && dockEl) await goHome(slots, dockEl);
      setDock((d) => ({ count: 4, flash: d.flash + 1 }));
    });
  }, [turn, answered, enqueue]);

  const onSaved = useCallback(
    (noteId: string) => {
      if (run.current.flown.has(noteId)) return;
      run.current.flown.add(noteId);
      enqueue(async () => {
        const from = document.querySelector("[data-live-turn] [data-note-slot]");
        const card = await whenPresent(`[data-note-card="${noteId}"]`);
        if (from && card) await noteFlight(from, card);
      });
    },
    [enqueue],
  );

  useEffect(() => () => cancelFlights(), []);
  return { rings, dock, onSaved };
}

export function ChatView({
  chatId,
  onSession,
  onOpenNote,
}: {
  chatId: string | null;
  onSession: (id: string) => void;
  onOpenNote: (id: string) => void;
}) {
  const session = useQuery({ queryKey: ["session", chatId], queryFn: () => api.session(chatId!), enabled: !!chatId });
  const { send, state } = useChatStream(chatId, { onSession });
  const hero = useRef<HeroStackHandle>(null);

  let messages = (chatId && session.data?.messages) || [];
  const live = state && (state.sessionId === chatId || state.sessionId === null) ? state : null;
  if (live) {
    // the live turn stays on screen until the next question; hide its saved copy
    messages = messages.filter((m) => m.id !== live.result?.message_id);
    const last = messages.at(-1);
    if (last?.role === "user" && last.content === live.question) messages = messages.slice(0, -1);
  }
  const { rings, dock, onSaved } = useRingFlights(live, hero);
  const empty = !messages.length && !live;
  // the first question of an empty chat launches its rings from the hero stack, which stays until they land
  const showHero = (empty && !(chatId && session.isPending)) || (!!live && !messages.length && rings.landed < 5);

  return (
    <main className="relative flex min-h-0 min-w-0 flex-col">
      <h1 className="sr-only">Paper notebook</h1>
      {showHero && (
        <div className="pointer-events-none absolute inset-x-0 top-0 bottom-[90px] grid place-items-center text-center">
          <div className="-translate-y-5">
            <HeroStack ref={hero} />
            <p className="mx-auto mt-2 max-w-[34ch] text-muted transition-opacity duration-400" style={{ opacity: empty ? 1 : 0 }}>
              {HERO_TEXT}
            </p>
          </div>
        </div>
      )}
      <div className="flex-1 overflow-y-auto px-4 pt-8 pb-4 min-[900px]:px-[max(32px,8%)]" aria-live="polite">
        {chatId && session.isError && (
          <p role="alert" className="text-sm text-muted">
            This chat could not be loaded. {session.error.message}
          </p>
        )}
        <PastTurns messages={messages} onOpenNote={onOpenNote} />
        {live && <LiveTurn s={live} rings={rings} onOpenNote={onOpenNote} onRetry={() => send(live.question)} onSaved={onSaved} />}
      </div>
      <Composer disabled={!!state?.streaming} onSend={send} dock={dock} />
    </main>
  );
}
