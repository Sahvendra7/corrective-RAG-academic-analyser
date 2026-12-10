"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { History, Pencil, Pin, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { NoteTrail } from "@/components/NoteTrail";
import { RingIcon } from "@/components/rings/StageRing";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { api } from "@/lib/api";
import type { Note } from "@/lib/types";

export function NoteCard({ note, highlight }: { note: Note; highlight: boolean }) {
  const qc = useQueryClient();
  const ref = useRef<HTMLElement>(null);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(note.body);
  const [history, setHistory] = useState(false);
  const refresh = () => qc.invalidateQueries({ queryKey: ["notes"] });

  useEffect(() => {
    if (highlight) ref.current?.scrollIntoView({ block: "nearest" });
  }, [highlight]);

  const edit = useMutation({
    mutationFn: (patch: { body?: string; pinned?: boolean }) => api.editNote(note.id, patch),
    onSuccess: () => {
      refresh();
      qc.invalidateQueries({ queryKey: ["note-events", note.id] });
    },
    onError: (e) => toast.error(`The note was not saved. ${e.message}`),
  });
  const remove = useMutation({
    mutationFn: () => api.deleteNote(note.id),
    onSuccess: () => {
      refresh();
      toast("Note deleted", {
        action: {
          label: "Undo",
          onClick: () =>
            api
              .restoreNote(note.id)
              .then(refresh)
              .catch((e: Error) => toast.error(`The note could not be restored. ${e.message}`)),
        },
      });
    },
    onError: (e) => toast.error(`The note was not deleted. ${e.message}`),
  });

  const save = () => {
    setEditing(false);
    const body = draft.trim();
    if (body && body !== note.body) edit.mutate({ body });
    else setDraft(note.body);
  };
  const titleId = `note-title-${note.id}`;
  const pinned = !!note.pinned;

  return (
    <article
      ref={ref}
      aria-labelledby={titleId}
      data-note-card={note.id}
      data-highlight={highlight}
      className="relative rounded-md border border-line bg-[#1d2a44] px-3.5 py-3 transition-colors data-[highlight=true]:border-gold"
    >
      <h3 id={titleId} className="mb-1 flex items-center gap-2 pr-16 text-sm font-semibold break-words">
        <span data-note-icon>
          <RingIcon />
        </span>
        {note.title}
      </h3>
      <div className="absolute top-2 right-2 flex">
        <Button
          variant="ghost"
          size="icon-xs"
          aria-label="Pin"
          aria-pressed={pinned}
          className="text-muted aria-pressed:text-gold"
          onClick={() => edit.mutate({ pinned: !pinned })}
        >
          <Pin />
        </Button>
        <Button variant="ghost" size="icon-xs" aria-label="Delete" className="text-muted" onClick={() => remove.mutate()}>
          <Trash2 />
        </Button>
      </div>

      {editing ? (
        <Textarea
          aria-label="Note text"
          value={draft}
          autoFocus
          maxLength={4000}
          className="min-h-28 font-serif text-[15px]"
          onChange={(e) => setDraft(e.target.value)}
          onBlur={save}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) save();
            if (e.key === "Escape") {
              setDraft(note.body);
              setEditing(false);
            }
          }}
        />
      ) : (
        <p className="font-serif text-[15px] leading-normal break-words whitespace-pre-wrap text-[#d8d3c5]">{note.body}</p>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
        {note.paper_ids.length > 0 && <span>{note.paper_ids.join(", ")}</span>}
        {!!note.user_edited && <span>Edited by you</span>}
        <span className="ml-auto flex gap-1">
          <Button
            variant="ghost"
            size="xs"
            className="text-muted"
            onClick={() => {
              setDraft(note.body);
              setEditing(true);
            }}
          >
            <Pencil /> Edit
          </Button>
          <Button variant="ghost" size="xs" className="text-muted" aria-expanded={history} onClick={() => setHistory((h) => !h)}>
            <History /> History
          </Button>
        </span>
      </div>
      {history && (
        <div className="mt-2 border-t border-line pt-2">
          <NoteTrail noteId={note.id} />
        </div>
      )}
    </article>
  );
}
