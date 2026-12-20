"""Rewards for online GRPO.  Both are computed only after an episode has ended, from the assessment of evaluation.verdict."""
from __future__ import annotations

from .outcome import outcome


def reward(assessment: dict, cfg: dict) -> float:
    """outcome + grounding_weight * g.  Without a grounding weight in the config this is the outcome alone (run R1); with weight 0.5, run R2."""
    w = cfg["reward"].get("grounding_weight", 0.0)
    return outcome(assessment["verdict"], cfg) + (w * assessment["grounding"]["g"] if w else 0.0)
