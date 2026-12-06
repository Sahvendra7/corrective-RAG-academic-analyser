"use client";

import { useQuery } from "@tanstack/react-query";
import { AnswerBlock } from "@/components/AnswerBlock";
import { Composer } from "@/components/Composer";
import { NoteStatus } from "@/components/NoteStatus";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { STAGES } from "@/lib/stages";
import type { Message } from "@/lib/types";
import { type ChatStreamState, useChatStream } from "@/lib/useChatStream";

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

function Stages({ stages }: { stages: ChatStreamState["stages"] }) {
  return (
    <ol data-testid="stages" aria-label="Progress" className="mb-3.5 flex flex-wrap gap-[18px] text-[13px] text-muted">
      {STAGES.map((label, i) => (
        <li key={label} data-stage data-state={stages[i]} className="group flex items-center gap-2 data-[state=done]:text-paper">
          <span data-slot-ring aria-hidden className="size-[22px] flex-none rounded-full border border-dashed border-[#3d4b6b] group-data-[state=done]:border-solid group-data-[state=done]:border-gold" />
          {label}
        </li>
      ))}
    </ol>
  );
}

function LiveTurn({ s, onOpenNote, onRetry }: { s: ChatStreamState; onOpenNote: (id: string) => void; onRetry: () => void }) {
  return (
    <div className="mb-8">
      <UserTurn text={s.question} rewritten={s.rewritten} />
      {s.memory.length > 0 && (
        <div className="mb-4 flex flex-wrap justify-end gap-2 text-[13px] text-muted">
          {s.memory.map((n) => (
            <button key={n.id} type="button" onClick={() => onOpenNote(n.id)} className="rounded-sm hover:text-paper">
              Used your note “<b className="font-medium text-gold-hi">{n.title}</b>”
            </button>
          ))}
        </div>
      )}
      <Stages stages={s.stages} />
      {s.result && <AnswerBlock result={s.result} />}
      {s.result?.message_id && !s.streaming && <NoteStatus messageId={s.result.message_id} onOpenNote={onOpenNote} />}
      {s.error && (
        <div role="alert" className="flex flex-wrap items-center gap-3 rounded-md border border-line bg-panel px-3.5 py-2.5 text-sm">
          <span>{s.error.message}</span>
          <Button size="sm" variant="outline" onClick={onRetry} disabled={s.streaming}>
            Try again
          </Button>
        </div>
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

  let messages = (chatId && session.data?.messages) || [];
  const live = state && state.sessionId === chatId ? state : state?.sessionId === null ? state : null;
  if (live) {
    // the live turn stays on screen until the next question; hide its saved copy
    messages = messages.filter((m) => m.id !== live.result?.message_id);
    const last = messages.at(-1);
    if (last?.role === "user" && last.content === live.question) messages = messages.slice(0, -1);
  }
  const empty = !messages.length && !live;

  return (
    <main className="relative flex min-h-0 min-w-0 flex-col">
      <h1 className="sr-only">Paper notebook</h1>
      <div className="flex-1 overflow-y-auto px-4 pt-8 pb-4 min-[900px]:px-[max(32px,8%)]" aria-live="polite">
        {empty && !(chatId && session.isPending) && (
          <div className="grid h-full place-items-center text-center">
            <div className="-translate-y-5">
              <div data-hero-stack aria-hidden className="mx-auto h-[220px] w-[160px]" />
              <p className="mx-auto mt-2 max-w-[34ch] text-muted">
                Ask about any of the 480 indexed papers. Notes from your earlier chats are used to understand follow-ups.
              </p>
            </div>
          </div>
        )}
        {chatId && session.isError && <p role="alert" className="text-sm text-muted">This chat could not be loaded. {session.error.message}</p>}
        <PastTurns messages={messages} onOpenNote={onOpenNote} />
        {live && <LiveTurn s={live} onOpenNote={onOpenNote} onRetry={() => send(live.question)} />}
      </div>
      <Composer disabled={!!state?.streaming} onSend={send} />
    </main>
  );
}
