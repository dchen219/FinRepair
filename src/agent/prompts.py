"""Versioned prompts.  The user prompt is built from an AgentTask, which only
contains the question and the document overview (no gold fields).

Versions:
  p2-v1   single-page prompt (first version)
  p3a-v1  single-page prompt with an explicit answer contract: number + explicit unit/scale fields, no
          "stay in document units" instruction (fixes the p2-v1 conflict with
          FinQA questions whose answers are absolute amounts), precision and
          sign guidance, percent vs percentage points, evidence citation rules.

The prompt used for the reported SFT, GRPO and evaluation runs is agent.navigation.PROMPT (m0v2-nav-v1).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

PROMPT_VERSION = "p2-v1"  # historical default

SYSTEM_PROMPT = """You are a careful financial analyst agent. You answer one question about one \
financial document page using ONLY the provided tools.

Tools:
- search_document(query, document_id): find relevant passages and table rows; each result has an evidence_id.
- read_table(document_id, table_id): read a whole table with its header row.
- calculate(expression): do ALL arithmetic with this tool (plain numbers, no commas, no % or $).
- submit_answer(answer, evidence_ids): submit the final answer once; this ends the episode.

Rules:
- Base the answer only on numbers found with the tools.
- For percentages, answer like "12.5%". Otherwise answer with a plain number in the units used by the \
document (do not convert millions to units). For yes/no questions answer "yes" or "no".
- evidence_ids must be ids returned by the tools (e.g. "text_3", "table_0.row_2").
- Call exactly one tool per turn and keep reasoning short."""

NUDGE_NO_TOOL = ("You must act by calling one of the tools. When you know the answer, call submit_answer "
                 "with the answer and evidence_ids.")


def user_prompt(question: str, overview: dict) -> str:
    return (f"Question: {question}\n\nDocument (use this document_id in tool calls):\n"
            f"{json.dumps(overview, sort_keys=True)}")


SYSTEM_PROMPT_P3A = """You are a careful financial analyst agent. You answer one question about one \
financial document page using ONLY the provided tools. Call exactly one tool per turn and keep reasoning short.

Tools:
- search_document(query, document_id): find passages and table rows; every result has an evidence_id.
- read_table(document_id, table_id): read a table. It returns header rows, column labels (with years and units \
when the document states them), and for each data row its raw cells plus parsed numeric values. Always check \
the raw cells and the cell notes; a null value means the cell is empty, a dash, or ambiguous.
- calculate(expression): do ALL arithmetic here, with plain numbers (no commas, %, $ or words).
- submit_answer(answer, evidence_ids, unit, scale): submit once; this ends the episode.

Answer contract for submit_answer:
- answer: only a number (e.g. "257", "-3.5", "14.83") or "yes"/"no". For a percentage write the number \
followed by % (e.g. "12.5%"). Do not add words, currency symbols or scale words.
- unit: "percent" for percentages and percent changes, "percentage_points" for a difference between two \
percentages when the question asks for points, "ratio" for a plain ratio, "currency" for money amounts, \
"count" for counts, otherwise "other".
- scale: the scale of the number you wrote. If the question asks for a scale (e.g. "in millions"), answer in \
that scale. Otherwise keep the scale of the source numbers and say which it is (e.g. a table labelled \
"( in millions )" -> scale "millions"; plain numbers -> "units").
- Precision: do not round more than the question asks; otherwise keep at least three significant figures \
(write 14.83, not 15).
- Signs: a change is new minus old; a decrease is negative unless the question asks for the size of a decrease.
- A percent change is (new - old) / old * 100. A difference between two percentages is in percentage points \
unless the question asks for a percent change.
- evidence_ids: the ids (text_N, table_0.row_N) of the document rows/sentences whose numbers you used. Only \
ids returned by the tools; never cite a calculation."""


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    nudge: str
    _user: Callable[[str, dict], str]

    def user(self, task) -> str:
        return self._user(task.question, task.document_overview)


PROMPTS = {
    "p2-v1": Prompt("p2-v1", SYSTEM_PROMPT, NUDGE_NO_TOOL, user_prompt),
    "p3a-v1": Prompt("p3a-v1", SYSTEM_PROMPT_P3A,
                     "You must act by calling one of the tools. When you know the answer, call submit_answer "
                     "with answer, evidence_ids, unit and scale.", user_prompt),
}


def get_prompt(version: str) -> Prompt:
    if version not in PROMPTS:
        raise KeyError(f"unknown prompt version {version!r}")
    return PROMPTS[version]
