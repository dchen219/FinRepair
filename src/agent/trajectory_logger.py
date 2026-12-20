"""Structured JSONL trace logging.

One trace = ordered events for one episode:
  episode_start      task_id, episode_id, backend, checkpoint, prompt_version,
                     tool_version, runtime config, environment fingerprint, prompts
  model_turn         step, text, raw_output, tool_calls, usage, latency, cost, finish_reason
  tool_observation   step, call_id, tool, arguments, observation, observation_sha256, error_code
  runtime_note       step, kind (e.g. nudge, skipped_call), detail
  episode_end        termination_reason, submission, totals, errors
Grades are NOT written here; the grader writes grades.jsonl separately.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

TRACE_FORMAT_VERSION = "finrepair.trace.v2"


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_obj(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


class TrajectoryLogger:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.events: list[dict] = []
        self._seq = 0

    def log(self, event: str, **fields) -> dict:
        rec = {"trace_format": TRACE_FORMAT_VERSION, "seq": self._seq, "event": event,
               "wall_time": round(time.time(), 3), **fields}
        self._seq += 1
        self.events.append(rec)
        return rec

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            for e in self.events:
                f.write(canonical(e) + "\n")
        self.events = []


def load_traces(path: Path) -> dict[str, list[dict]]:
    """episode_id -> ordered events."""
    out: dict[str, list[dict]] = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            out.setdefault(e["episode_id"], []).append(e)
    for v in out.values():
        v.sort(key=lambda e: e["seq"])
    return out
