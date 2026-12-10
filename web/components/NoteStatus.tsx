"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { toast } from "sonner";
import { type RingState, StageRing } from "@/components/rings/StageRing";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { useNoteDecision } from "@/lib/useNoteDecision";

/** The notes agent's line under an answer. */
export function NoteStatus({
  messageId,
  onOpenNote,
  ringLanded = true,
  onSaved,
}: {
  messageId?: string;
  onOpenNote: (id: string) => void;
  /** false until the launch puts the fifth ring in this slot */
  ringLanded?: boolean;
  /** a create or update decision arrived for this answer */
  onSaved?: (noteId: string) => void;
}) {
  const qc = useQueryClient();
  const { data: d } = useNoteDecision(messageId);
  const notes = useQuery({ queryKey: ["notes", "all", ""], queryFn: () => api.notes(), enabled: !!d?.note_id });
  const saved = (d?.status === "create" || d?.status === "update") && d.note_id ? d.note_id : null;
  const announced = useRef<string | null>(null);
  useEffect(() => {
    if (saved && announced.current !== saved) {
      announced.current = saved;
      onSaved?.(saved);
    }
  }, [saved, onSaved]);

  const ring: RingState = !ringLanded ? "empty" : !d ? "waiting" : d.status === "pending" ? "running" : d.status === "failed" ? "ghost" : "done";
  // the live turn (onSaved set) always keeps its slot: the launch lands its fifth ring there
  if (!messageId || (!d && onSaved))
    return (
      <div className="mt-4 flex min-h-[26px] items-center gap-2 text-[13px] text-muted">
        <StageRing state={ring} data-note-slot="" />
        <span>{messageId ? "Taking notes…" : "The notes agent waits for the answer"}</span>
      </div>
    );
  if (!d) return null;
  const title = notes.data?.find((n) => n.id === d.note_id)?.title;

  const retry = async () => {
    try {
      await api.retryNote(messageId);
      qc.setQueryData(["note-decision", messageId], { status: "pending", reason: null, note_id: null, label: null });
      qc.invalidateQueries({ queryKey: ["note-decision", messageId] });
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "The retry could not start.");
    }
  };

  const link = (text: string) =>
    d.note_id && title ? (
      <button type="button" className="text-left hover:text-paper" onClick={() => onOpenNote(d.note_id!)}>
        {text}
      </button>
    ) : (
      <span>{text}</span>
    );

  return (
    <div data-note-status={d.status} aria-live="polite" className="mt-4 flex min-h-[26px] items-center gap-2 text-[13px] text-muted">
      <StageRing state={ring} data-note-slot="" />
      {d.status === "pending" && <span>Taking notes…</span>}
      {d.status === "create" && link(`Added note “${title ?? "…"}”`)}
      {d.status === "update" && link(`Added to “${title ?? "…"}”`)}
      {d.status === "skip" && <span>No note: {d.reason}</span>}
      {d.status === "failed" && (
        <>
          <span>Couldn&apos;t save a note</span>
          <Button size="sm" variant="outline" onClick={retry}>
            Retry
          </Button>
        </>
      )}
    </div>
  );
}
