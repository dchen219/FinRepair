"""Complete episodes through the runtime, with a context guard.  The backend is injected; nothing here loads a model."""
from __future__ import annotations

import copy
import time

from . import navigation as NV
from .diagnostics import diagnose
from .filing import restore
from .runtime import AgentTask, RuntimeConfig, run_episode
from .trajectory_logger import TrajectoryLogger

MAX_STEPS = 10


class ContextLimit(RuntimeError):
    pass


class Guard:
    """Refuses a prompt longer than the measured limit (counted as a technical failure, never as a wrong answer) and keeps per-turn metadata."""

    def __init__(self, inner, count, limit: int, memory=None):
        self.inner, self.count, self.limit, self.memory = inner, count, limit, memory
        self.name, self.checkpoint, self.deterministic = inner.name, inner.checkpoint, inner.deterministic
        self.messages, self.turns = [], []

    def generate(self, messages, tools):
        self.messages = messages
        n = self.count(messages, tools)
        if n > self.limit:
            self.turns.append({"prompt_tokens": n, "context_limit": self.limit, "refused": True})
            raise ContextLimit(f"{n} prompt tokens over the limit {self.limit}")
        t0 = time.perf_counter()
        x = self.inner.generate(messages, tools)
        self.turns.append({"prompt_tokens": n, "completion_tokens": x.usage.get("completion_tokens"), "finish_reason": x.finish_reason, "seconds": round(time.perf_counter() - t0, 3), "raw_output": x.raw_output, **(self.memory() if self.memory else {})})
        return x


def rollout(t: dict, backend: Guard, meta: dict, max_steps: int = MAX_STEPS) -> dict:
    """One complete episode.  The gold is never passed."""
    docs = restore(t)
    env = NV.NavEnvironment(docs)
    res = run_episode(AgentTask(t["task_id"], t["question"], docs[0].overview()), env, backend, RuntimeConfig(max_steps=max_steps, episode_timeout_s=float("inf")), TrajectoryLogger(None), episode_id=f"{t['task_id']}#{meta['rollout']}", prompt=NV.PROMPT)
    msgs = copy.deepcopy(backend.messages)
    return {"task_id": t["task_id"], "cik": t["cik"], "source_relations": t.get("source_relations", []), **meta, "prompt_version": NV.PROMPT_VERSION, "tool_version": NV.TOOL_VERSION, "messages": msgs, "submission": res.submission,
            "termination": res.termination_reason, "context_limit": any("ContextLimit" in e for e in res.errors), "errors": res.errors, "turns": backend.turns, "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "wall_time_s": res.wall_time_s,
            "truncated_turns": sum(x.get("finish_reason") not in (None, "stop") and not x.get("refused") for x in backend.turns), "navigation": diagnose(msgs, env.index_id, res.termination_reason, res.submission)}
