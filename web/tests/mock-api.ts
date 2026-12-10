import type { Page, Route } from "@playwright/test";
import type { Message, Note, NoteDecision, NoteEvent, Result, Session, StreamEvent } from "../lib/types";

export type Fixtures = {
  sessions?: Session[];
  messages?: Record<string, Message[]>;
  notes?: Note[];
  noteEvents?: Record<string, NoteEvent[]>;
  /** Note decision per message; a list is served in order, the last one repeating. */
  decisions?: Record<string, NoteDecision | NoteDecision[]>;
  /** Events for each stream request, in order; the last list repeats. */
  streams?: StreamEvent[][];
  /** Delay before the stream body is sent, in ms (to observe the streaming state). */
  streamDelayMs?: number;
};

export const now = () => new Date().toISOString();
const daysAgo = (n: number) => new Date(Date.now() - n * 86_400_000).toISOString();

export function session(id: string, title: string, days = 0): Session {
  return { id, title, created_at: daysAgo(days), updated_at: daysAgo(days) };
}

export function note(id: string, title: string, body = "A finding from the paper.", extra: Partial<Note> = {}): Note {
  return {
    id,
    title,
    body,
    paper_ids: ["2404.16891"],
    source_session_id: null,
    source_message_id: null,
    pinned: 0,
    user_edited: 0,
    created_at: now(),
    updated_at: now(),
    deleted_at: null,
    ...extra,
  };
}

export function result(answer: string, extra: Partial<Result> = {}): Result {
  return {
    answer,
    answer_text: answer,
    citations: [{ n: 1, arxiv_id: "2404.16891", title: "Attacks on Third-Party APIs", source: "paper" }],
    evidence: [
      {
        n: 1,
        cited: true,
        source: "paper",
        title: "Attacks on Third-Party APIs of Large Language Models",
        arxiv_id: "2404.16891",
        url: "",
        section: "Evaluation",
        pages: "p. 6",
        grade: "relevant",
        score: 0.8,
        text: "The attack success rate is the harmonic mean of the insertion and deletion rates.",
      },
    ],
    grade: "relevant",
    source: "papers",
    rewritten_query: "",
    retry_count: 0,
    web_search_used: false,
    hallucination: false,
    grounding: {},
    warnings: [],
    trace: [],
    llm_calls: 3,
    retrieval_ms: 10,
    generation_ms: 100,
    ...extra,
  };
}

/** The usual successful stream: memory, the four stages, the result, done. */
export function answerStream(answer: string, opts: { rewritten?: string; memory?: { id: string; title: string }[]; messageId?: string } = {}): StreamEvent[] {
  const r = "req1";
  const events: StreamEvent[] = [{ event: "memory_used", notes: opts.memory ?? [], request_id: r }];
  if (opts.rewritten) events.push({ event: "rewritten_query", query: opts.rewritten, request_id: r });
  for (const node of ["retriever", "grader", "generator", "hallucination_checker"])
    events.push({ event: "node_update", node, status: node, detail: "", request_id: r });
  const { answer_text, citations, evidence } = result(answer);
  events.splice(-1, 0, { event: "answer_draft", request_id: r, answer, answer_text, citations, evidence });
  const id = opts.messageId ?? "m-answer";
  events.push({ event: "result", request_id: r, ...result(answer), message_id: id, note_job_id: id });
  events.push({ event: "done", request_id: r });
  return events;
}

export async function mockApi(page: Page, fx: Fixtures = {}) {
  const sessions = [...(fx.sessions ?? [])];
  const messages: Record<string, Message[]> = structuredClone(fx.messages ?? {});
  const notes = [...(fx.notes ?? [])];
  let streamCount = 0;
  const decisionReads: Record<string, number> = {};
  const calls: { method: string; path: string; body: unknown }[] = [];

  await page.route("**/api/**", async (route: Route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname.replace(/^\/api/, "");
    const method = req.method();
    const body = req.postData() ? JSON.parse(req.postData()!) : undefined;
    calls.push({ method, path, body });
    const ok = (data: unknown, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(data) });
    let m: RegExpMatchArray | null;

    if (path === "/sessions" && method === "GET") return ok([...sessions].sort((a, b) => b.updated_at.localeCompare(a.updated_at)));
    if (path === "/sessions" && method === "POST") {
      const s = session(`s-new-${sessions.length + 1}`, "New chat");
      sessions.unshift(s);
      return ok(s);
    }
    if ((m = path.match(/^\/sessions\/([^/]+)\/messages\/stream$/))) {
      const sid = m[1];
      const lists = fx.streams ?? [answerStream("An answer [1].")];
      const events = lists[Math.min(streamCount++, lists.length - 1)];
      const s = sessions.find((x) => x.id === sid);
      if (s && s.title === "New chat") s.title = String(body?.query ?? "").slice(0, 48);
      const rewritten = (events.find((e) => e.event === "rewritten_query") as { query?: string } | undefined)?.query;
      const res = events.find((e) => e.event === "result") as (StreamEvent & { event: "result" }) | undefined;
      messages[sid] = [
        ...(messages[sid] ?? []),
        { id: `u-${streamCount}`, session_id: sid, role: "user", content: body?.query, standalone_query: rewritten ?? body?.query, result: null, created_at: now() },
        ...(res
          ? [{ id: res.message_id!, session_id: sid, role: "assistant" as const, content: res.answer, standalone_query: null, result: res, created_at: now() }]
          : []),
      ];
      if (fx.streamDelayMs) await new Promise((r) => setTimeout(r, fx.streamDelayMs));
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: ": keepalive\n\n" + events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""),
      });
    }
    if ((m = path.match(/^\/sessions\/([^/]+)$/))) {
      const s = sessions.find((x) => x.id === m![1]);
      if (!s) return ok({ detail: "Chat not found" }, 404);
      if (method === "GET") return ok({ ...s, messages: messages[s.id] ?? [] });
      if (method === "PATCH") {
        s.title = body.title;
        return ok({ id: s.id, title: s.title });
      }
      if (method === "DELETE") {
        sessions.splice(sessions.indexOf(s), 1);
        return ok({ deleted: true });
      }
    }
    if (path === "/notes" && method === "GET") {
      const sid = url.searchParams.get("session_id");
      const q = url.searchParams.get("q")?.toLowerCase();
      return ok(
        notes.filter(
          (n) =>
            !n.deleted_at &&
            (!sid || n.source_session_id === sid) &&
            (!q || (n.title + n.body).toLowerCase().includes(q)),
        ),
      );
    }
    if ((m = path.match(/^\/notes\/([^/]+)\/events$/))) return ok(fx.noteEvents?.[m[1]] ?? []);
    if ((m = path.match(/^\/notes\/([^/]+)\/restore$/))) {
      const n = notes.find((x) => x.id === m![1])!;
      n.deleted_at = null;
      return ok(n);
    }
    if ((m = path.match(/^\/notes\/([^/]+)$/))) {
      const n = notes.find((x) => x.id === m![1]);
      if (!n) return ok({ detail: "Note not found" }, 404);
      if (method === "PATCH") {
        if (body.title !== undefined) n.title = body.title;
        if (body.body !== undefined) n.body = body.body;
        if (body.pinned !== undefined) n.pinned = body.pinned ? 1 : 0;
        if (body.title !== undefined || body.body !== undefined) n.user_edited = 1;
        return ok(n);
      }
      if (method === "DELETE") {
        n.deleted_at = now();
        return ok({ deleted: true });
      }
    }
    if ((m = path.match(/^\/messages\/([^/]+)\/note-decision$/))) {
      const d = fx.decisions?.[m[1]];
      if (!d) return ok({ detail: "No note decision for this message" }, 404);
      if (!Array.isArray(d)) return ok(d);
      const i = (decisionReads[m[1]] = (decisionReads[m[1]] ?? -1) + 1);
      return ok(d[Math.min(i, d.length - 1)]);
    }
    if ((m = path.match(/^\/messages\/([^/]+)\/notes\/retry$/))) return ok({ status: "pending" }, 202);
    if (path === "/papers") return ok({ papers: [] });
    return ok({ detail: "not mocked" }, 404);
  });

  return { calls, sessions, notes };
}
