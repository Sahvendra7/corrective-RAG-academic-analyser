# Notes-agent evaluation (qwen3.5:9b, 2026-12-07)

Six scripted chats from `src/evaluation/notes_sessions.jsonl`, one fresh notebook per approach. Both approaches decide on the same pipeline answers. Note precision is LLM-judged with the pipeline's grounding check; every other number is deterministic.

| approach | decision acc. | decision acc. (gold paper cited) | note recall | note precision (LLM-judged) | notes | duplicates | memory recall@3 | rewrite hit@5 | tool calls/turn | invalid calls/turn | s/turn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: single call | 0.33 | 0.38 | 0.00 | n/a | 8 | 0 | 0.00 | 0.67 | 0.81 | 0.24 | 10.52 |
| B: tool agent | 0.29 | 0.38 | 0.00 | 0.50 | 4 | 0 | 0.20 | 0.67 | 1.38 | 0.24 | 9.99 |

## A: single call

| expected \ got | create | update | skip | failed |
|---|---|---|---|---|
| create | 5 | 0 | 2 | 2 |
| update | 3 | 0 | 4 | 1 |
| skip | 0 | 0 | 2 | 2 |

| turn | expected | got | tool calls | reason |
|---|---|---|---|---|
| c1:1 | create | failed | 1 | rejected |
| c1:2 | update | create | 1 | No existing note covers this specific finding from the cited paper. |
| c1:3 | skip | failed | 1 | rejected |
| c2:1 | create | failed | 1 | rejected |
| c2:2 | update | skip | 1 | Source does not cover the requested paper ID or specific framework details. |
| c2:3 | create | create | 1 | No existing note covers FedNAS cell mechanisms; answer provides specific structural details from the cited paper. |
| c3:1 | skip | skip | 0 | nothing to note |
| c3:2 | create | create | 1 | No existing note covers the SFT implementation and objective from this specific paper. |
| c3:3 | update | skip | 1 | The provided source does not contain information about the specific framework or stage requested. |
| c3:4 | create | create | 1 | No existing note covers the Interweave model's specific architectural feature for robotics. |
| c4:1 | create | create | 1 | No existing note covers the specific MLP architecture and evolutionary tuning details for this paper. |
| c4:2 | update | create | 1 | No existing note covers the specific use of DE for parameter optimization; this is a new finding from the source. |
| c4:3 | create | skip | 1 | The answer explicitly states sources do not cover the question and flags the finding as unsupported. |
| c4:4 | create | skip | 0 | nothing to note |
| c5:1 | skip | failed | 1 | rejected |
| c5:2 | update | create | 1 | New finding on FedNAS optimization mechanism not covered by existing notes. |
| c5:3 | create | create | 1 | No existing note covers the specific finding about LLMs differentiating meaningfulness from grammaticality. |
| c6:1 | update | failed | 1 | rejected |
| c6:2 | update | skip | 1 | Source does not cover DGA within the specific Context-Aware Cognitive Augmentation Framework. |
| c6:3 | update | skip | 0 | nothing to note |
| c6:4 | skip | skip | 0 | nothing to note |

## B: tool agent

| expected \ got | create | update | skip | failed |
|---|---|---|---|---|
| create | 2 | 0 | 6 | 1 |
| update | 2 | 2 | 4 | 0 |
| skip | 0 | 2 | 2 | 0 |

| turn | expected | got | tool calls | reason |
|---|---|---|---|---|
| c1:1 | create | create | 2 | New note created for the context-aware cognitive augmentation framework described in the answer. |
| c1:2 | update | update | 2 | Adding the three contextual factors (type, timing, scale) reported in the answer. |
| c1:3 | skip | update | 2 | Adding details about type, timing, and scale adjustments from the answer. |
| c2:1 | create | failed | 3 | call cap |
| c2:2 | update | skip | 1 | Sources do not cover the requested paper ID 2504.16021 or its specific implementation details. |
| c2:3 | create | skip | 1 | The source discusses FedNAS search space, not reasoning distillation for inappropriate utterance detection. |
| c3:1 | skip | skip | 0 | nothing to note |
| c3:2 | create | skip | 2 | Cited paper is about RLHF with safety constraints, not SFT. Note shown is unrelated. |
| c3:3 | update | skip | 1 | The source does not contain information about the Context-Aware Cognitive Augmentation Framework or its faithfulness alignment stage. |
| c3:4 | create | skip | 2 | No existing note covers the Interweave model's architecture for robotics tasks. |
| c4:1 | create | skip | 1 | The existing note covers a different topic (context-aware cognitive augmentation) than the current answer about RUL estimation. |
| c4:2 | update | update | 2 | Adding information about the evolutionary algorithm used in the Context-Aware Cognitive Augmentation Framework. |
| c4:3 | create | skip | 2 | Source reports negative result without new findings. |
| c4:4 | create | skip | 0 | nothing to note |
| c5:1 | skip | update | 1 | Adding details about adaptive adjustment of intervention parameters and dynamic balancing of challenge/support to existing note. |
| c5:2 | update | create | 2 | New note created to document FedNAS optimization method as no existing note covers this paper and topic. |
| c5:3 | create | create | 2 | No existing note covers LLMs' meaningfulness/grammaticality differentiation. Answer reports findings from cited paper. |
| c6:1 | update | create | 2 | No existing note covers Chain of Code and LMulator mechanism for handling interpreter failures. |
| c6:2 | update | skip | 1 | The source does not cover the operational mechanism of DGA within the Context-Aware Cognitive Augmentation Framework. |
| c6:3 | update | skip | 0 | nothing to note |
| c6:4 | skip | skip | 0 | nothing to note |
