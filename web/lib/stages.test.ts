import { expect, it } from "vitest";
import { STAGES, stageOf } from "./stages";

it("maps pipeline nodes to the four visible stages", () => {
  expect(STAGES).toHaveLength(4);
  expect(stageOf("retriever")).toBe(0);
  expect(stageOf("rewriter")).toBe(0);
  expect(stageOf("web_search")).toBe(0);
  expect(stageOf("grader")).toBe(1);
  expect(stageOf("draft")).toBe(2);
  expect(stageOf("generator")).toBe(2);
  expect(stageOf("hallucination_checker")).toBe(3);
  expect(stageOf("unknown")).toBeNull();
});
