"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { streamMessage } from "./sse";
import { stageOf } from "./stages";
import type { Draft, Result, StreamEvent } from "./types";

export type StageState = "idle" | "running" | "done";

export type ChatStreamState = {
  /** Changes on every send; the rings restart with it. */
  turn: number;
  question: string;
  sessionId: string | null;
  streaming: boolean;
  memory: { id: string; title: string }[];
  /** memory_used arrived: the stream has started. */
  started: boolean;
  rewritten?: string;
  stages: StageState[];
  /** The answer before its claim check; `result` replaces it. */
  draft?: Draft;
  result?: Result;
  error?: { code: string; message: string };
};

const IDLE: StageState[] = ["idle", "idle", "idle", "idle"];

export function apply(s: ChatStreamState, e: StreamEvent): ChatStreamState {
  switch (e.event) {
    case "memory_used":
      return { ...s, memory: e.notes, started: true };
    case "rewritten_query":
      return { ...s, rewritten: e.query };
    case "node_update": {
      const k = stageOf(e.node);
      if (k === null) return s;
      // a node update arrives when the node finishes: it and every earlier stage are done,
      // and the next one runs, again if a rewritten question or answer sent the pipeline back to it
      const stages = s.stages.map((st, i): StageState => (i <= k ? "done" : i === k + 1 ? "running" : st));
      return { ...s, stages };
    }
    case "answer_draft":
      return { ...s, draft: e };
    case "result":
      return { ...s, result: e, stages: ["done", "done", "done", "done"] };
    case "error":
      return { ...s, error: { code: e.code, message: e.message }, stages: s.stages.map((st) => (st === "running" ? "idle" : st)) };
    default:
      return s;
  }
}

/** Streams one question at a time into the chat; creates the chat first when none is selected. */
export function useChatStream(sessionId: string | null, opts: { onSession?: (id: string) => void } = {}) {
  const qc = useQueryClient();
  const [state, setState] = useState<ChatStreamState | null>(null);
  const abort = useRef<AbortController | null>(null);
  const onSession = useRef(opts.onSession);
  useEffect(() => {
    onSession.current = opts.onSession;
  });

  useEffect(() => () => abort.current?.abort(), []);

  // Switching to another chat drops the live turn of the previous one.
  useEffect(() => {
    setState((s) => (s && s.sessionId && s.sessionId !== sessionId ? (abort.current?.abort(), null) : s));
  }, [sessionId]);

  const send = useCallback(
    async (query: string) => {
      abort.current?.abort();
      const ac = new AbortController();
      abort.current = ac;
      setState({ turn: performance.now(), question: query, sessionId, streaming: true, memory: [], started: false, stages: ["running", "idle", "idle", "idle"] });
      let id = sessionId;
      try {
        if (!id) {
          id = (await api.createSession()).id;
          setState((s) => s && { ...s, sessionId: id });
          onSession.current?.(id);
        }
        await streamMessage(id, { query }, (e) => setState((s) => s && apply(s, e)), ac.signal);
      } catch (err) {
        if (ac.signal.aborted) return;
        const message = err instanceof Error ? err.message : "The request failed.";
        setState((s) => s && { ...s, error: { code: "network", message }, stages: IDLE });
      } finally {
        if (!ac.signal.aborted) {
          setState((s) => s && { ...s, streaming: false });
          qc.invalidateQueries({ queryKey: ["sessions"] });
          if (id) qc.invalidateQueries({ queryKey: ["session", id] });
          qc.invalidateQueries({ queryKey: ["notes"] });
        }
      }
    },
    [sessionId, qc],
  );

  return { send, state };
}
