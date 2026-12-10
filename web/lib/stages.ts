export const STAGES = ["Searching papers", "Checking relevance", "Writing answer", "Checking claims"] as const;

export type Stage = 0 | 1 | 2 | 3;

const NODE_STAGE: Record<string, Stage> = {
  retriever: 0,
  rewriter: 0,
  web_search: 0,
  grader: 1,
  draft: 2,
  generator: 2,
  hallucination_checker: 3,
};

export function stageOf(node: string): Stage | null {
  return NODE_STAGE[node] ?? null;
}
