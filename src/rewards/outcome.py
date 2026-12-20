"""Outcome reward: terminal, binary, from the verifier's verdict.

1 if VERIFIED: the answer is right, the identity grader proves the calculation, and the cited rows are exactly the rows used.
0 otherwise: wrong, UNRESOLVED, no submission, step limit or context limit.  A technical failure other than the context limit stops training instead
of becoming a reward (training.grpo.Engine.run).
"""
from __future__ import annotations


def outcome(verdict: str, cfg: dict) -> float:
    return cfg["reward"]["verified"] if verdict == "VERIFIED" else cfg["reward"]["otherwise"]
