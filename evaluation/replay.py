"""Replay check for tool-use trajectories: admits a trajectory as training data only if its calls, executed again in a fresh environment, are VERIFIED."""
from __future__ import annotations

import json
import re
from decimal import Decimal

from agent import diagnostics as DG, navigation as NV
from agent.backends import ModelTurn, parse_hermes_tool_calls
from agent.filing import restore
from agent.runtime import AgentTask, RuntimeConfig, run_episode
from agent.trajectory_logger import TrajectoryLogger

from .verdict import assess

# identifiers and structural counts are not evidence
STRUCTURAL = {"evidence_id", "document_id", "table_id", "section", "kind", "score", "n_results", "n_rows", "n_cols", "n_text_passages", "header_note", "column", "ok", "tables", "query"}
DECIMAL = re.compile(r"(?<![\d.])\d*\.\d+(?![\d]|\.\d)")


# ------------------------------------------------------------------ leak check
def digits(s: str) -> str:
    return s.replace(",", "")


def _shows_exact(text: str, magnitude: str) -> bool:
    return re.search(r"(?<![\d.])" + re.escape(magnitude) + r"(?![\d]|\.\d)", digits(text)) is not None


def shows(text: str, magnitude_: str) -> bool:
    """The same digits, or a printed decimal that is the same number."""
    if _shows_exact(text, magnitude_):
        return True
    want = Decimal(magnitude_)
    return any(Decimal(m) == want for m in DECIMAL.findall(digits(text)))


def content(x) -> list[str]:
    """Text the agent can read as evidence, without identifiers and structural counts."""
    if isinstance(x, dict):
        return [s for k, v in x.items() if k not in STRUCTURAL for s in content(v)]
    if isinstance(x, list):
        return [s for v in x for s in content(v)]
    return [] if isinstance(x, bool) or x is None else [str(x)]


def visible_content(messages: list[dict]) -> str:
    """System text, question, document overview and every search or table result (not calculation results)."""
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "system":
            out.append(m["content"])
        elif m["role"] == "user":
            head, _, tail = m["content"].partition("\n{")
            out.append(head)
            if tail:
                try:
                    out += content(json.loads("{" + tail))
                except ValueError:
                    out.append(tail)                                   # not readable as JSON: keep everything
        elif m["role"] == "tool" and m["name"] in ("search_document", "read_table"):
            out += content(json.loads(m["content"]))
    return "\n".join(out)


def leaked(t: dict, messages: list[dict]) -> list[str]:
    """Withheld magnitudes that the agent was shown."""
    lines = visible_content(messages).split("\n")
    return [x for x in t["withheld_magnitudes"] if any(shows(s, x) for s in lines)]


# ------------------------------------------------------------------ replay
class Replay:
    name, checkpoint, deterministic, sampling = "replay", "replay (not a model)", True, None

    def __init__(self, raws):
        self.raws, self.k, self.messages = list(raws), 0, []

    def generate(self, messages, tools):
        self.messages = messages
        raw = self.raws.pop(0) if self.raws else ""
        v, c = parse_hermes_tool_calls(raw, f"r{self.k}")
        self.k += 1
        return ModelTurn(v, c, raw, {"prompt_tokens": 0, "completion_tokens": 0}, 0.0, 0.0, "stop")


def verify(t: dict, raws: list[str], sys_, count=None, max_steps: int = 10, context_tokens: int = 10000) -> dict:
    """Replays a call sequence in a fresh environment; every tool output is regenerated.  ok only if every criterion holds."""
    docs = restore(t)
    env, ag = NV.NavEnvironment(docs), Replay(raws)
    res = run_episode(AgentTask(t["task_id"], t["question"], docs[0].overview()), env, ag, RuntimeConfig(max_steps=max_steps), TrajectoryLogger(None), episode_id=t["task_id"] + "#replay", prompt=NV.PROMPT)
    msgs = ag.messages
    nav = DG.diagnose(msgs, docs[0].document_id, res.termination_reason, res.submission)
    a = assess(t, NV.grader_messages(msgs), res.submission, docs, sys_, res.termination_reason)
    n = count(msgs, NV.SPECS) if count else None
    why = [w for w, bad in (("not submitted", res.termination_reason != "submitted"), ("identifier error", bool(nav["counts"].get("invalid_identifier"))),
                            (f"verdict {a['verdict']}", a["verdict"] != "VERIFIED"), ("withheld number shown", bool(leaked(t, msgs[1:]))),
                            ("over the context guard", n is not None and n > context_tokens), ("unused route turns", bool(ag.raws))) if bad]
    return {"ok": not why, "why": why, "messages": msgs, "submission": res.submission, "verdict": a["verdict"], "reference_agreement": a["reference_agreement"], "tokens": n,
            "steps": sum(m["role"] == "assistant" for m in msgs)}
