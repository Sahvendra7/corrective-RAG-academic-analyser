// Mirrors the backend JSON (src/api/server.py serialise_result, src/notebook/db.py rows).

export type Citation = { n: number; arxiv_id?: string; title?: string; source?: string; url?: string };

export type Evidence = {
  n: number;
  cited: boolean;
  source: string;
  title: string;
  arxiv_id: string;
  url: string;
  section: string;
  pages: string;
  grade: string;
  score: number | null;
  text: string;
};

export type Result = {
  answer: string;
  answer_text: string;
  citations: Citation[];
  evidence: Evidence[];
  grade: string;
  source: string;
  rewritten_query: string;
  retry_count: number;
  web_search_used: boolean;
  hallucination: boolean;
  grounding: {
    verifier_failed?: boolean;
    hallucination?: boolean;
    reasoning?: string;
    unsupported_claims?: string[];
    unsupported_numbers?: string[];
  };
  warnings: string[];
  trace: { node: string; ms: number; detail?: string }[];
  llm_calls: number;
  retrieval_ms: number;
  generation_ms: number;
  message_id?: string;
  note_job_id?: string;
};

/** An answer whose claims have not been checked yet. */
export type Draft = Pick<Result, "answer" | "answer_text" | "citations" | "evidence">;

export type Message = {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  standalone_query: string | null;
  result: Result | null;
  created_at: string;
};

export type Session = { id: string; title: string; created_at: string; updated_at: string };
export type SessionWithMessages = Session & { messages: Message[] };

export type Note = {
  id: string;
  title: string;
  body: string;
  paper_ids: string[];
  source_session_id: string | null;
  source_message_id: string | null;
  pinned: number;
  user_edited: number;
  created_at: string;
  updated_at: string;
  deleted_at: string | null;
};

export type NoteAction = "create" | "update" | "skip" | "failed";

export type NoteEvent = {
  id: string;
  note_id: string | null;
  message_id: string | null;
  action: NoteAction;
  reason: string;
  actor: "agent" | "user";
  label: string | null;
  created_at: string;
};

export type NoteDecision = {
  status: NoteAction | "pending";
  reason: string | null;
  note_id: string | null;
  label: string | null;
};

export type Paper = { arxiv_id: string; title: string; published: string; url: string };

export type StreamEvent =
  | { event: "memory_used"; notes: { id: string; title: string }[]; request_id: string }
  | { event: "rewritten_query"; query: string; request_id: string }
  | { event: "node_update"; node: string; status: string; detail: string; request_id: string }
  | ({ event: "answer_draft"; request_id: string } & Draft)
  | ({ event: "result"; request_id: string } & Result)
  | { event: "error"; code: string; message: string }
  | { event: "done"; request_id: string };
