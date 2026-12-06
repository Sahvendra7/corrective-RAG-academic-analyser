# Notes-agent evaluation (qwen3.5:9b, 2026-12-07)

Six scripted chats from `src/evaluation/notes_sessions.jsonl`, one fresh notebook per approach. Both approaches decide on the same pipeline answers. Note precision is LLM-judged with the pipeline's grounding check; every other number is deterministic.

| approach | decision acc. | note recall | note precision (LLM-judged) | notes | duplicates | memory recall@3 | rewrite hit@5 | tool calls/turn | invalid calls/turn | s/turn |
|---|---|---|---|---|---|---|---|---|---|---|
| A: single call | 0.24 | 0.00 | n/a | 7 | 0 | 0.00 | 0.67 | 0.81 | 0.38 | 9.74 |
| B: tool agent | 0.29 | 0.00 | 0.00 | 1 | 0 | 0.20 | 0.67 | 1.38 | 0.10 | 11.65 |

## A: single call

| expected \ got | create | update | skip | failed |
|---|---|---|---|---|
| create | 3 | 0 | 1 | 5 |
| update | 4 | 0 | 3 | 1 |
| skip | 0 | 0 | 2 | 2 |

| turn | expected | got | tool calls | reason |
|---|---|---|---|---|
| c1:1 | create | failed | 1 | rejected |
| c1:2 | update | create | 1 | New finding identified; no existing notes found to update. |
| c1:3 | skip | failed | 1 | rejected |
| c2:1 | create | failed | 1 | rejected |
| c2:2 | update | skip | 1 | Source does not contain requested paper or details; only discusses a different study. |
| c2:3 | create | create | 1 | New information about FedNAS cell I/O mechanisms not previously noted. |
| c3:1 | skip | skip | 0 | nothing to note |
| c3:2 | create | failed | 1 | rejected |
| c3:3 | update | skip | 1 | The provided source does not contain information about the requested framework or stage. |
| c3:4 | create | create | 1 | New finding about Interweave's unique architecture for robotics tasks not previously noted. |
| c4:1 | create | failed | 1 | rejected |
| c4:2 | update | create | 1 | New finding about DE usage in RUL framework not previously noted. |
| c4:3 | create | failed | 1 | rejected |
| c4:4 | create | skip | 0 | nothing to note |
| c5:1 | skip | failed | 1 | rejected |
| c5:2 | update | create | 1 | New finding about joint optimization of alpha and w in FedNAS. |
| c5:3 | create | create | 1 | New finding regarding LLM development of meaningfulness vs. grammaticality differentiation. |
| c6:1 | update | failed | 1 | rejected |
| c6:2 | update | create | 1 | New information about DGA mechanism found; no existing note covers this specific algorithm. |
| c6:3 | update | skip | 0 | nothing to note |
| c6:4 | skip | skip | 0 | nothing to note |

## B: tool agent

| expected \ got | create | update | skip | failed |
|---|---|---|---|---|
| create | 1 | 0 | 8 | 0 |
| update | 0 | 3 | 5 | 0 |
| skip | 0 | 2 | 2 | 0 |

| turn | expected | got | tool calls | reason |
|---|---|---|---|---|
| c1:1 | create | create | 2 | New note created for the context-aware cognitive augmentation framework described in the answer. |
| c1:2 | update | update | 2 | Adding the three contextual factors (type, timing, scale) mentioned in the answer. |
| c1:3 | skip | update | 2 | Adding details on type, timing, and scale adjustments to the existing note. |
| c2:1 | create | skip | 2 | No existing note found for the Soft Inductive Bias Approach paper. The search result is unrelated. |
| c2:2 | update | skip | 1 | The requested paper 2504.16021 is not available in the provided sources. |
| c2:3 | create | skip | 1 | The source discusses FedNAS search space, not reasoning distillation for inappropriate utterance detection. No relevant info found. |
| c3:1 | skip | skip | 0 | nothing to note |
| c3:2 | create | skip | 2 | No existing note found for SFT stage of RLHF paper. Skipping to avoid creating new note without prior context. |
| c3:3 | update | update | 2 | Adding information about faithfulness alignment stage and DPO from the source text. |
| c3:4 | create | skip | 2 | No existing note found for Chain of Code robotics interweave CoC. |
| c4:1 | create | skip | 2 | Existing note is about a different framework. No similar note exists for this RUL paper. |
| c4:2 | update | update | 2 | Adding information about DE usage and lack of modifications from the provided answer. |
| c4:3 | create | skip | 1 | The answer contains unsupported claims and no new finding to note. |
| c4:4 | create | skip | 0 | nothing to note |
| c5:1 | skip | update | 2 | Adding details about adaptive parameters and dynamic balancing of challenge/support to existing note. |
| c5:2 | update | skip | 2 | No existing note found about FedNAS architecture optimization. |
| c5:3 | create | skip | 1 | No existing note found on LLM meaningfulness/grammaticality differentiation. The similar note is about a different topic. |
| c6:1 | update | skip | 2 | No existing note found about Chain of Code or LMulator. The search result is unrelated. |
| c6:2 | update | skip | 1 | The source does not contain information about the DGA within the Context-Aware Cognitive Augmentation Framework. |
| c6:3 | update | skip | 0 | nothing to note |
| c6:4 | skip | skip | 0 | nothing to note |
