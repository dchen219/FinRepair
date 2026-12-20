"""Minimal single-agent function-calling loop.

The runtime sees only an AgentTask (question + document overview) and a
ToolEnvironment.  It never receives gold data and never calls the grader;
grading happens after the episode, outside this module.

Termination reasons:
  submitted        submit_answer accepted
  max_steps        step budget exhausted
  timeout          episode wall-clock budget exhausted (checked between turns;
                   per-turn generation is additionally capped by the backend)
  no_tool_call     model replied without a tool call too many consecutive times
  backend_error    the backend raised (network, budget, OOM, ...)
  budget_exceeded  a paid backend refused the call because of the budget
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field

from .tools.environment import ToolEnvironment
from .backends import BudgetExceeded, ModelBackend
from .prompts import Prompt, get_prompt
from .trajectory_logger import TrajectoryLogger, sha256_obj


@dataclass(frozen=True)
class AgentTask:
    """Everything the agent is allowed to know about a task."""
    task_id: str
    question: str
    document_overview: dict

    def __post_init__(self):
        forbidden = {"answer", "exe_ans", "program", "gold_inds", "steps", "explanation", "gold"}
        if forbidden & set(self.document_overview):
            raise ValueError("document_overview contains private evaluation fields")


@dataclass
class RuntimeConfig:
    max_steps: int = 10
    episode_timeout_s: float = 600.0
    max_consecutive_no_tool: int = 2
    one_tool_call_per_turn: bool = True


@dataclass
class EpisodeResult:
    episode_id: str
    task_id: str
    termination_reason: str
    submission: dict | None
    n_model_turns: int
    n_tool_calls: int
    n_invalid_tool_calls: int
    n_tool_errors: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    wall_time_s: float
    errors: list[str] = field(default_factory=list)


def run_episode(task: AgentTask, env: ToolEnvironment, backend: ModelBackend, cfg: RuntimeConfig,
                logger: TrajectoryLogger, episode_id: str | None = None, run_id: str | None = None,
                prompt: Prompt | None = None) -> EpisodeResult:
    """`prompt` defaults to p2-v1; the tool specs come from `env`.  Training and evaluation pass
    agent.navigation.PROMPT and a NavEnvironment."""
    prompt = prompt or get_prompt("p2-v1")
    tool_specs = env.tool_specs
    episode_id = episode_id or uuid.uuid4().hex[:16]
    t_start = time.perf_counter()
    messages = [{"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user(task)}]
    common = {"episode_id": episode_id, "task_id": task.task_id}
    logger.log("episode_start", **common, run_id=run_id, backend=backend.name, checkpoint=backend.checkpoint,
               prompt_version=prompt.version, tool_version=env.tool_version, runtime_config=asdict(cfg),
               environment=env.state_fingerprint(), tool_specs_sha256=sha256_obj(tool_specs),
               initial_messages=messages)
    st = {"turns": 0, "calls": 0, "invalid": 0, "tool_err": 0, "pt": 0, "ct": 0, "cost": 0.0, "no_tool": 0}
    errors: list[str] = []
    reason = "max_steps"

    for step in range(cfg.max_steps):
        if time.perf_counter() - t_start > cfg.episode_timeout_s:
            reason = "timeout"
            break
        try:
            turn = backend.generate(messages, tool_specs)
        except BudgetExceeded as e:
            errors.append(f"budget: {e}")
            reason = "budget_exceeded"
            break
        except Exception as e:  # noqa: BLE001 - any backend failure terminates the episode
            errors.append(f"backend: {type(e).__name__}: {e}")
            logger.log("runtime_note", **common, step=step, kind="backend_error", detail=errors[-1])
            reason = "backend_error"
            break
        st["turns"] += 1
        st["pt"] += turn.usage.get("prompt_tokens", 0)
        st["ct"] += turn.usage.get("completion_tokens", 0)
        st["cost"] += turn.cost_usd
        logger.log("model_turn", **common, step=step, text=turn.text, raw_output=turn.raw_output,
                   tool_calls=[asdict(c) for c in turn.tool_calls], usage=turn.usage,
                   latency_s=round(turn.latency_s, 3), cost_usd=turn.cost_usd, finish_reason=turn.finish_reason)
        calls = turn.tool_calls
        if not calls:
            st["no_tool"] += 1
            messages.append({"role": "assistant", "content": turn.text})
            if st["no_tool"] >= cfg.max_consecutive_no_tool:
                reason = "no_tool_call"
                break
            messages.append({"role": "user", "content": prompt.nudge})
            logger.log("runtime_note", **common, step=step, kind="nudge", detail=prompt.nudge)
            continue
        st["no_tool"] = 0
        executed = calls[:1] if cfg.one_tool_call_per_turn else calls
        for c in calls[len(executed):]:
            logger.log("runtime_note", **common, step=step, kind="skipped_extra_call", detail=c.call_id)
        messages.append({"role": "assistant", "content": turn.text,
                         "tool_calls": [{"call_id": c.call_id, "name": c.name or "", "arguments": c.arguments or {}}
                                        for c in executed]})
        submitted = False
        for c in executed:
            st["calls"] += 1
            if c.parse_error or c.name is None or c.arguments is None:
                obs = {"ok": False, "error": {"code": "malformed_tool_call",
                                              "message": c.parse_error or "tool call could not be parsed"}}
            else:
                obs = env.call(c.name, c.arguments)
            code = None if obs.get("ok") else obs["error"]["code"]
            if code in ("malformed_tool_call", "unknown_tool", "malformed_arguments", "invalid_arguments"):
                st["invalid"] += 1
            elif code:
                st["tool_err"] += 1
            logger.log("tool_observation", **common, step=step, call_id=c.call_id, tool=c.name,
                       arguments=c.arguments, arguments_raw=c.arguments_raw, observation=obs,
                       observation_sha256=sha256_obj(obs), error_code=code)
            messages.append({"role": "tool", "call_id": c.call_id, "name": c.name or "",
                             "content": json.dumps(obs, ensure_ascii=False)})
            if c.name == "submit_answer" and obs.get("ok"):
                submitted = True
        if submitted:
            reason = "submitted"
            break

    res = EpisodeResult(episode_id, task.task_id, reason, env.submission, st["turns"], st["calls"], st["invalid"],
                        st["tool_err"], st["pt"], st["ct"], round(st["cost"], 6),
                        round(time.perf_counter() - t_start, 3), errors)
    logger.log("episode_end", **common, **{k: v for k, v in asdict(res).items() if k not in common})
    return res
