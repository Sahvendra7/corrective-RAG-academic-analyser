import { expect, it } from "vitest";
import type { StreamEvent } from "./types";
import { apply, type ChatStreamState } from "./useChatStream";

const node = (n: string): StreamEvent => ({ event: "node_update", node: n, status: n, detail: "", request_id: "r" });
const draft = (text: string): StreamEvent => ({ event: "answer_draft", request_id: "r", answer: text, answer_text: text, citations: [], evidence: [] });

it("shows the draft while its claims are checked, and the rewritten one while it is checked again", () => {
  let s: ChatStreamState = { turn: 0, question: "q", sessionId: "s", streaming: true, memory: [], started: true, stages: ["running", "idle", "idle", "idle"] };
  const feed = (...es: StreamEvent[]) => es.forEach((e) => (s = apply(s, e)));
  feed(node("retriever"), node("grader"), node("generator"), draft("first"));
  expect([s.draft?.answer, s.stages[3]]).toEqual(["first", "running"]);
  feed(node("hallucination_checker"));
  expect(s.stages[3]).toBe("done");
  feed(node("generator"), draft("second"));
  expect([s.draft?.answer, s.stages[3], s.result]).toEqual(["second", "running", undefined]);
});
