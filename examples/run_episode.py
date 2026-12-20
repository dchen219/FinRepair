"""Replay one scripted episode on the synthetic filing: the real runtime, navigation tools and graders, no model.

    python examples/run_episode.py [task index 0-5]

The turns come from a scripted reference policy that knows the operands.  They are NOT model output; they only show the
tool contract, the transcript format and how an episode is graded (verdict, grounding score, rewards).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import rewards as RW  # noqa: E402
from agent import navigation as NV  # noqa: E402
from agent.filing import restore  # noqa: E402
from evaluation import identities as ID, replay as RP, verdict as VD  # noqa: E402
from rewards import grounding as GD  # noqa: E402


def main(i: int = 0) -> None:
    data = json.loads((ROOT / "examples/synthetic_tasks.json").read_text(encoding="utf-8"))
    t, sys_ = data["tasks"][i], ID.System(data["packs"]["1"])
    r = RP.verify(t, t["reference"]["raw_outputs"], sys_)
    print(f"task {t['task_id']}: {t['question']}\n")
    for m in r["messages"][1:]:
        text = m["content"] if m["role"] != "assistant" else json.dumps(m.get("tool_calls"))
        print(f"[{m['role']}] {text[:300]}{' ...' if len(text) > 300 else ''}\n")
    msgs, docs = NV.grader_messages(r["messages"]), restore(t)
    for rules in ("v1", "v2.1"):
        a = VD.assess(t, msgs, r["submission"], docs, sys_, "submitted" if r["submission"] else "max_steps", rules=rules)
        print(f"verdict (identity rules {rules}): {a['verdict']}  why: {a['why']}")
    print("replay check:", "ok" if r["ok"] else r["why"])
    cfg = {"reward": {"verified": 1.0, "otherwise": 0.0, "grounding_weight": 0.5}}
    if t["form"] == "sum" and len(t["parts"]) == 1:
        a = {**a, "grounding": GD.grounding(t, msgs, r["submission"], docs, sys_, a["verdict"], "submitted" if r["submission"] else "max_steps")}
        print(f"outcome reward: {RW.outcome(a['verdict'], cfg)}   grounding g: {a['grounding']['g']:.3f}   R2 reward: {RW.reward(a, cfg):.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
