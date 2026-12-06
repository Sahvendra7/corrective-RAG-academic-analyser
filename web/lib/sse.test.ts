import { describe, expect, it } from "vitest";
import { createSSEParser } from "./sse";
import type { StreamEvent } from "./types";

function collect() {
  const events: StreamEvent[] = [];
  return { events, feed: createSSEParser((e) => events.push(e)) };
}

describe("createSSEParser", () => {
  it("emits an event split across three chunks once", () => {
    const { events, feed } = collect();
    feed('data: {"event": "rewrit');
    feed('ten_query", "query": "q", "request_id": "r"}');
    feed("\n\n");
    expect(events).toEqual([{ event: "rewritten_query", query: "q", request_id: "r" }]);
  });

  it("ignores keepalive comments", () => {
    const { events, feed } = collect();
    feed(": keepalive\n\n");
    expect(events).toEqual([]);
  });

  it("emits two events from one chunk", () => {
    const { events, feed } = collect();
    feed('data: {"event": "done", "request_id": "a"}\n\ndata: {"event": "done", "request_id": "b"}\n\n');
    expect(events).toHaveLength(2);
  });

  it("skips malformed JSON without throwing", () => {
    const { events, feed } = collect();
    expect(() => feed("data: {not json\n\n")).not.toThrow();
    feed('data: {"event": "done", "request_id": "a"}\n\n');
    expect(events).toEqual([{ event: "done", request_id: "a" }]);
  });

  it("accepts CRLF line endings", () => {
    const { events, feed } = collect();
    feed('data: {"event": "done", "request_id": "a"}\r\n\r\n');
    expect(events).toHaveLength(1);
  });
});
