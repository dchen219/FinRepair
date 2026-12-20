# Architecture

FinRepair trains a tool-using agent to answer numeric questions about a company filing. The agent has to find the right
table, read it, calculate, and cite the rows it used. It is rewarded only when a deterministic verifier can prove the
calculation from the filing's own accounting identities.

```
             task (question + filing documents)            gold answer, accepted operands (never shown to the agent)
                         │                                                │
                         ▼                                                │
 ┌────────────── src/agent ───────────────┐                                │
 │ runtime.run_episode   one tool call per turn, max 10 steps             │
 │   ├── backends        model / scripted / HTTP; Hermes <tool_call> parsing
 │   ├── rollout.Guard   10,000-token context guard (ContextLimit = failure)
 │   └── navigation.NavEnvironment                                        │
 │         search_document  BM25 over an index document; grants ids       │
 │         read_table       only documents/tables a search has granted    │
 │         calculate        AST-restricted exact arithmetic               │
 │         submit_answer    answer + evidence row ids; ends the episode   │
 └──────────────┬─────────────────────────┘                                │
                │ transcript (messages, submission, termination)          │
                ▼                                                          ▼
 ┌────────────── evaluation ──────────────────────────────────────────────────┐
 │ verdict.assess      → VERIFIED / INVALID / UNRESOLVED                        │
 │   ├── reference_grader   answer format, the reference route, cell provenance │
 │   ├── grade              identity grader: proves the route with exact        │
 │   │                      linear algebra over the filing's identities (v1/v2.1)│
 │   └── identities         System: calculation links, member sums, roll-forwards│
 │ replay.verify       re-executes a trajectory in a fresh environment          │
 │ compare             paired task-cluster bootstrap between two models         │
 └──────────────┬────────────────────────────────────────────────────────────────┘
                │ assessment
                ▼
 ┌────────────── src/rewards ──────┐      ┌────────────── src/training ─────────────────────────┐
 │ outcome    1 if VERIFIED else 0  │ ───▶ │ grpo        batched sampler, group advantages,       │
 │ grounding  g in [0,1]            │      │             policy-gradient step, KL probe, scheduler│
 │ reward     outcome + w·g         │      │ grpo_loop   checkpoints, exact resume, CLI           │
 └──────────────────────────────────┘      │ sft, masks  LoRA SFT with assistant-token masks      │
                                           └──────────────────────────────────────────────────────┘
```

## Modules

| Path | Role |
|---|---|
| `src/agent/runtime.py` | The episode loop: prompt, tool calls, observations, termination (`submitted`, `max_steps`, `no_tool_call`, `backend_error`). |
| `src/agent/backends.py` | `TransformersBackend`, a `Scripted` backend for tests, OpenAI-compatible and Ollama HTTP backends (local endpoints only unless a budget guard is given). Parses Hermes-style `<tool_call>` blocks. |
| `src/agent/tools/` | Single-page tools (`ToolEnvironment`), the BM25 document search, the table parser and the restricted calculator. |
| `src/agent/navigation.py` | The navigation contract (`m0v2-nav-v1`): an index document plus one document per table. `read_table` works only on (document, table) pairs that an earlier search granted. |
| `src/agent/filing.py` | Restores a task's documents. Document ids are content hashes. |
| `src/agent/rollout.py` | One complete episode with the context guard. A prompt over 10,000 tokens ends the episode as `ContextLimit`. |
| `src/agent/diagnostics.py` | Per-episode navigation diagnostics that read only the transcript, never the task. |
| `evaluation/reference_grader.py` | Grades against the accepted reference route: answer parsing, operand selection, evidence, cell provenance (a number counts only if a table cell showed it before the calculation). |
| `evaluation/grade.py` | The identity grader. It accepts any route that the filing's identities prove equal to the target, with the right periods and exactly cited rows. `rules="v1"` was the training reward and `rules="v2.1"` scored the reported results. |
| `evaluation/verdict.py` | Combines both graders into one verdict. Technical failures are kept apart from wrong answers. |
| `evaluation/replay.py` | Re-executes a recorded call sequence and checks the verdict, identifier errors, withheld-number leaks and the context guard. |
| `src/rewards/` | Terminal outcome reward and the evidence-grounding score. |
| `src/training/` | LoRA SFT and online multi-turn GRPO (see [training.md](training.md)). |

## Design decisions

- **Gold isolation.** Answers, accepted operands and withheld totals live in the task record. The agent's prompt and tool
  outputs are built only from document content. The grounding reward reads the accepted operands only after the episode
  has ended, just as the outcome reward reads the answer.
- **Exact arithmetic.** The calculator and the graders use `Decimal`/`Fraction`, and routes are proven by linear algebra over rationals.
- **One tool call per turn and hash-based ids.** These keep transcripts replayable: `replay.verify` regenerates every tool
  output and must reach the same verdict.
- **Sound but incomplete verification.** The identity grader is designed never to accept a wrong route (see
  [evaluation.md](evaluation.md)). Its price is that it rejects some valid alternative routes.
