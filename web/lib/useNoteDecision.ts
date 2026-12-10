"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { ApiError, api } from "./api";
import type { NoteDecision } from "./types";

export const POLL_MS = 3000;

/** The notes agent's decision for an answer; polls while pending. `null` when the answer has none. */
export function useNoteDecision(messageId: string | undefined) {
  const qc = useQueryClient();
  const query = useQuery<NoteDecision | null>({
    queryKey: ["note-decision", messageId],
    queryFn: async () => {
      try {
        return await api.noteDecision(messageId!);
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
    enabled: !!messageId,
    refetchInterval: (q) => (q.state.data?.status === "pending" ? POLL_MS : false),
  });

  // When a pending decision resolves, the notes list may have changed.
  const was = useRef<string | undefined>(undefined);
  const status = query.data?.status;
  useEffect(() => {
    if (was.current === "pending" && status && status !== "pending") qc.invalidateQueries({ queryKey: ["notes"] });
    was.current = status;
  }, [status, qc]);

  return query;
}
