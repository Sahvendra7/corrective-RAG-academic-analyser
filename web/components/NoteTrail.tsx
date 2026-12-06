"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import type { NoteEvent } from "@/lib/types";

const VERB: Record<NoteEvent["action"], string> = { create: "Created", update: "Updated", skip: "Skipped", failed: "Failed" };

export function NoteTrail({ noteId }: { noteId: string }) {
  const events = useQuery({ queryKey: ["note-events", noteId], queryFn: () => api.noteEvents(noteId) });
  if (events.isPending) return <p className="text-xs text-muted">Loading history…</p>;
  if (events.isError) return <p className="text-xs text-muted">History could not be loaded. {events.error.message}</p>;
  if (!events.data.length) return <p className="text-xs text-muted">No changes recorded yet.</p>;
  return (
    <ol className="grid gap-1 text-xs text-muted">
      {events.data.map((e) => (
        <li key={e.id}>
          <time dateTime={e.created_at} className="mr-1.5">
            {new Date(e.created_at).toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" })}
          </time>
          {VERB[e.action]} by {e.actor === "user" ? "you" : "the agent"}: {e.reason}
        </li>
      ))}
    </ol>
  );
}
