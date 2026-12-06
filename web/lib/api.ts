import type { Note, NoteDecision, NoteEvent, Paper, Session, SessionWithMessages } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }

  static async from(res: Response): Promise<ApiError> {
    let message = res.statusText || `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") message = body.detail;
      else if (Array.isArray(body?.detail) && body.detail[0]?.msg) message = body.detail[0].msg;
    } catch {
      // not JSON; keep the status text
    }
    return new ApiError(res.status, message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: init?.body ? { "Content-Type": "application/json", ...init.headers } : init?.headers,
  });
  if (!res.ok) throw await ApiError.from(res);
  return (await res.json()) as T;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  body: body === undefined ? undefined : JSON.stringify(body),
});

function query(params: Record<string, string | undefined>): string {
  const q = new URLSearchParams(Object.entries(params).filter((e): e is [string, string] => !!e[1]));
  return q.size ? `?${q}` : "";
}

export const api = {
  papers: () => request<{ papers: Paper[] }>("/papers").then((r) => r.papers),

  sessions: () => request<Session[]>("/sessions"),
  session: (id: string) => request<SessionWithMessages>(`/sessions/${id}`),
  createSession: () => request<Session>("/sessions", json("POST")),
  renameSession: (id: string, title: string) => request<{ id: string; title: string }>(`/sessions/${id}`, json("PATCH", { title })),
  deleteSession: (id: string) => request<{ deleted: boolean }>(`/sessions/${id}`, json("DELETE")),

  notes: (p: { session_id?: string; q?: string; since?: string } = {}) => request<Note[]>(`/notes${query(p)}`),
  exportUrl: (session_id?: string) => `/api/notes/export.md${query({ session_id })}`,
  editNote: (id: string, patch: { title?: string; body?: string; pinned?: boolean }) =>
    request<Note>(`/notes/${id}`, json("PATCH", patch)),
  deleteNote: (id: string) => request<{ deleted: boolean }>(`/notes/${id}`, json("DELETE")),
  restoreNote: (id: string) => request<Note>(`/notes/${id}/restore`, json("POST")),
  noteEvents: (id: string) => request<NoteEvent[]>(`/notes/${id}/events`),

  noteDecision: (messageId: string) => request<NoteDecision>(`/messages/${messageId}/note-decision`),
  retryNote: (messageId: string) => request<{ status: "pending" }>(`/messages/${messageId}/notes/retry`, json("POST")),
};
