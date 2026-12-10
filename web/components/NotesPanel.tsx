"use client";

import { useQuery } from "@tanstack/react-query";
import { Download, Search } from "lucide-react";
import { useDeferredValue, useState } from "react";
import { NoteCard } from "@/components/NoteCard";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import type { Note } from "@/lib/types";

export type NotesTab = "chat" | "all";

const TAB = "text-muted data-active:bg-[#22304c] data-active:text-paper";

function byPinned(notes: Note[]): Note[] {
  return [...notes].sort((a, b) => b.pinned - a.pinned);
}

function NoteList({ scope, chatId, q, openNoteId }: { scope: NotesTab; chatId: string | null; q: string; openNoteId: string | null }) {
  const sessionId = scope === "chat" ? chatId : null;
  const notes = useQuery({
    queryKey: ["notes", scope === "chat" ? sessionId ?? "none" : "all", q],
    queryFn: () => api.notes({ session_id: sessionId ?? undefined, q: q || undefined }),
    enabled: scope === "all" || !!sessionId,
  });

  if (scope === "chat" && !chatId) return <p className="text-sm text-muted">Notes taken in this chat appear here.</p>;
  if (notes.isPending) return <p className="text-sm text-muted">Loading notes…</p>;
  if (notes.isError) return <p role="alert" className="text-sm text-muted">Notes could not be loaded. {notes.error.message}</p>;
  if (!notes.data.length)
    return (
      <p className="text-sm text-muted">
        {q ? "No notes match that search." : scope === "chat" ? "No notes from this chat yet. Ask a question and the notes agent decides what to keep." : "Your notebook is empty. Notes appear as you ask questions."}
      </p>
    );
  return (
    <div className="grid gap-3">
      {byPinned(notes.data).map((n) => (
        <NoteCard key={n.id} note={n} highlight={n.id === openNoteId} />
      ))}
    </div>
  );
}

export function NotesPanel({
  tab,
  onTabChange,
  chatId,
  openNoteId,
}: {
  tab: NotesTab;
  onTabChange: (tab: NotesTab) => void;
  chatId: string | null;
  openNoteId: string | null;
}) {
  const [search, setSearch] = useState("");
  const q = useDeferredValue(search.trim());
  return (
    <section aria-label="Notes" className="flex h-full min-h-0 flex-col gap-3 p-4">
      <Tabs value={tab} onValueChange={(v) => onTabChange(v as NotesTab)} className="flex min-h-0 flex-1 flex-col gap-3">
        <TabsList className="w-full rounded-md bg-ink">
          <TabsTrigger value="chat" className={TAB}>This chat</TabsTrigger>
          <TabsTrigger value="all" className={TAB}>All notes</TabsTrigger>
        </TabsList>
        <div className="relative">
          <Search aria-hidden className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted" />
          <Input aria-label="Search notes" placeholder="Search notes" className="pl-8" value={search} onChange={(e) => setSearch(e.target.value)} />
        </div>
        {(["chat", "all"] as const).map((scope) => (
          <TabsContent key={scope} value={scope} className="min-h-0 flex-1 overflow-y-auto">
            <NoteList scope={scope} chatId={chatId} q={q} openNoteId={openNoteId} />
          </TabsContent>
        ))}
      </Tabs>
      <a
        href={api.exportUrl(tab === "chat" ? chatId ?? undefined : undefined)}
        download
        className="flex items-center justify-center gap-2 rounded-md border border-line px-2 py-2 text-sm hover:bg-[#22304c]"
      >
        <Download aria-hidden className="size-4" />
        Export notes as Markdown
      </a>
    </section>
  );
}
