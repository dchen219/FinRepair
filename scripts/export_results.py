"""Export the aggregate result tables in results/ from the private research archive (maintainer only).

    python scripts/export_results.py --archive PATH_TO_PRIVATE_ARCHIVE

The archive holds the SFT and GRPO training logs and the per-episode E2 outcome file. Those contain task ids, which
identify companies and filings, so they are not published. This script writes only aggregates that carry no task,
company or document identity, and it checks every number it can against a second record:

- SFT: resume-replay rows are dropped after checking that each replays an existing step bitwise (replay_equal).
- GRPO: reward_mean equals the mean of the logged per-rollout rewards; for R2 it equals outcome + 0.5 * g.
- E2: per-model counts recomputed from the episode file equal the stored per-model counts.

Columns marked "derived" in results/PROVENANCE.md are computed here from logged values; nothing is interpolated or filled in.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

SFT_LOG = "03_SFT/M2s11_final_checkpoint/train_log.jsonl"
GRPO_LOGS = {"R1": "04_GRPO/R1_outcome_only/final_checkpoint/train_log.jsonl",
             "R2": "04_GRPO/R2_outcome_plus_grounding/final_checkpoint/train_log.jsonl"}
E2_EPISODES = "05_Evaluation/results/e2_episode_outcomes.csv"
E2_DETAILED = "05_Evaluation/results/finrepair_detailed_results_v1.csv"

SFT_STEPS_PER_EPOCH = 277          # configs/sft.json: 1,107 examples, 4 per step, 3 epochs, 831 steps
GROUNDING_WEIGHT = 0.5             # configs/grpo_grounding.json
MODELS = ["M0", "M2s11", "R1", "R2"]
PAIRS = [("M0", "M2s11"), ("M2s11", "R1"), ("M2s11", "R2"), ("R1", "R2")]


def jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/{name} ({len(rows)} rows)")


def r(x, n=6):
    return "" if x is None else round(x, n)


def sft(archive: Path, checks: dict) -> None:
    log = jsonl(archive / SFT_LOG)
    replays = [x for x in log if "replay_of_session" in x]
    main = [x for x in log if "replay_of_session" not in x]
    steps = [x["step"] for x in main]
    assert steps == list(range(1, len(main) + 1)), "SFT steps must be 1..N exactly once"
    assert all(x["replay_equal"] for x in replays), "a resume replay differed"
    assert all(x["step"] in set(steps) for x in replays)
    checks["sft"] = {"steps": len(main), "sessions": len({x["session"] for x in main}), "resume_replay_rows_dropped": len(replays),
                     "resume_replays_bitwise_equal": True, "steps_per_epoch": SFT_STEPS_PER_EPOCH, "epochs": math.ceil(len(main) / SFT_STEPS_PER_EPOCH),
                     "validation_loss_recorded": False, "learning_rate_logged": False}
    write("sft_training_log.csv", [{
        "step": x["step"], "epoch": math.ceil(x["step"] / SFT_STEPS_PER_EPOCH), "session": x["session"], "examples": x["examples"],
        "loss": r(x["loss"], 8), "grad_norm": r(x["grad_norm"], 8), "supervised_tokens": x["supervised_tokens"], "tokens": x["tokens"],
    } for x in main])


def grpo(archive: Path, checks: dict) -> None:
    rows, verdict_rows, schedules = [], [], {}
    for run, rel in GRPO_LOGS.items():
        log = jsonl(archive / rel)
        schedules[run] = [sorted(g["task_id"] for g in x["groups"]) for x in log]
        for x in log:
            gs = x["groups"]
            rewards = [v for g in gs for v in g["rewards"]]
            assert len(rewards) == x["episodes"]
            assert abs(statistics.fmean(rewards) - x["reward_mean"]) < 1e-9
            assert abs(statistics.fmean(statistics.pvariance(g["rewards"]) for g in gs) - x["within_group_variance"]) < 1e-9
            if run == "R2":
                outcomes = [v for g in gs for v in g["outcomes"]]
                gvals = [v for g in gs for v in g["grounding"]]
                assert abs(statistics.fmean(gvals) - x["grounding_mean"]) < 1e-9
                assert all(abs(o + GROUNDING_WEIGHT * gv - rw) < 1e-3 for o, gv, rw in zip(outcomes, gvals, rewards))
                outcome_mean = statistics.fmean(outcomes)
            else:
                outcomes = rewards
                outcome_mean = statistics.fmean(rewards)
            verdicts = [v for g in gs for v in g["verdicts"]]
            assert abs(sum(v == "VERIFIED" for v in verdicts) / len(verdicts) - x["verified"]) < 1e-9
            assert all((v == "VERIFIED") == (o == 1.0) for v, o in zip(verdicts, outcomes))
            kl = x.get("kl_probe") or {}
            n = x["episodes"]
            rows.append({
                "run": run, "iteration": x["iteration"], "update": x["update"], "updated": int(x["updated"]), "episodes": n,
                "reward_mean": r(x["reward_mean"]), "reward_variance": r(x["reward_variance"]),
                "within_group_variance": r(x["within_group_variance"]),
                "within_group_std_mean": r(statistics.fmean(statistics.pstdev(g["rewards"]) for g in gs)),
                "informative_groups": x["informative_groups"], "groups": len(gs),
                "outcome_informative_groups": x.get("outcome_informative_groups", x["informative_groups"]),
                "outcome_mean": r(outcome_mean),
                "grounding_mean": r(x.get("grounding_mean")),
                "grounding_term": r(GROUNDING_WEIGHT * x["grounding_mean"]) if "grounding_mean" in x else "",
                "verified": r(x["verified"]), "answer_correct": r(x["answer_correct"]), "submitted": r(x["submitted"]),
                "context_limit": r(x["context_limit"]), "step_limit": r(x["step_limit"]),
                "tool_calls_per_episode": r(x["tool_calls"] / n), "tool_error_rate": r(x["tool_error_rate"]),
                "generated_tokens_per_episode": r(x["generated_tokens"] / n), "unique_rollout_share": r(x["unique_rollout_share"]),
                "policy_loss": r(x.get("loss"), 8), "grad_norm": r(x.get("grad_norm"), 8), "logprob_gap": r(x.get("logprob_gap"), 8),
                "kl_probe_mean": r(kl.get("mean"), 10), "kl_probe_p99": r(kl.get("p99"), 10), "kl_probe_max_token": r(kl.get("max_token"), 8),
                "post_update_kl": r(x.get("post_update_kl"), 12), "trained_sequences": x.get("trained_sequences", ""), "trained_tokens": x.get("trained_tokens", ""),
            })
            for g in gs:
                for i, v in enumerate(g["verdicts"]):
                    verdict_rows.append((run, v, g["rewards"][i], g["grounding"][i] if "grounding" in g else None))
        checks[f"grpo_{run}"] = {"iterations": len(log), "updates": sum(x["updated"] for x in log),
                                 "iterations_without_update": [x["iteration"] for x in log if not x["updated"]],
                                 "rollouts": sum(x["episodes"] for x in log), "reward_mean_matches_rollout_rewards": True}
    checks["grpo_R2"]["reward_equals_outcome_plus_half_g"] = True
    a, b = schedules["R1"], schedules["R2"]
    checks["grpo_task_schedule"] = {"iterations_compared": min(len(a), len(b)),
                                    "iterations_with_identical_task_set": sum(x == y for x, y in zip(a, b))}
    write("grpo_training_log.csv", rows)

    # Rollout-level reward against the training verdict (training grader rules v1); counts only.
    cnt = Counter((run, v, round(rw, 4), None if g is None else round(g, 4)) for run, v, rw, g in verdict_rows)
    write("grpo_reward_by_verdict.csv", [{"run": run, "training_verdict": v, "reward": rw, "grounding_g": "" if g is None else g, "rollouts": n}
                                          for (run, v, rw, g), n in sorted(cnt.items(), key=lambda k: (k[0][0], k[0][1], k[0][2], k[0][3] or 0))])


def e2(archive: Path, checks: dict) -> None:
    with open(archive / E2_EPISODES, encoding="utf-8") as f:
        eps = list(csv.DictReader(f))
    for e in eps:
        for k in ("verified", "frozen_end_to_end", "answer_correct", "context_limit"):
            e[k] = int(e[k])
        e["submitted"] = int(e["termination"] == "submitted")
        e["group"] = e["task_id"].split(":")[1]
    # ContextLimit and submission: mutually exclusive?
    both = sum(e["context_limit"] and e["submitted"] for e in eps)
    cl_terms = Counter(e["termination"] for e in eps if e["context_limit"])
    checks["e2_context_limit_vs_submission"] = {"episodes_context_limit_and_submitted": both,
                                                "termination_of_context_limit_episodes": dict(cl_terms),
                                                "context_limit_among_backend_error": f"{sum(e['context_limit'] for e in eps if e['termination'] == 'backend_error')}/"
                                                                                     f"{sum(e['termination'] == 'backend_error' for e in eps)}"}
    assert both == 0

    write("e2_outcome_breakdown.csv", [
        {"model": m, "termination": "context_limit" if cl else t, "verdict": v, "episodes": n}
        for (m, t, cl, v), n in sorted(Counter((e["model"], e["termination"], e["context_limit"], e["verdict"]) for e in eps).items(),
                                       key=lambda k: (MODELS.index(k[0][0]), k[0][1], k[0][3]))])

    rows = []
    for m in MODELS:
        for gname in sorted({e["group"] for e in eps}):
            s = [e for e in eps if e["model"] == m and e["group"] == gname]
            rows.append({"model": m, "task_group": gname, "tasks": len({e["task_id"] for e in s}), "episodes": len(s),
                         **{k: sum(e[k] for e in s) for k in ("verified", "answer_correct", "frozen_end_to_end", "submitted", "context_limit")}})
    write("e2_task_group_results.csv", rows)

    by = {(e["model"], e["task_id"], e["rollout"]): e for e in eps}
    keys = sorted({(e["task_id"], e["rollout"]) for e in eps})
    rows = []
    for a, b in PAIRS:
        c = Counter((by[(a, *k)]["submitted"], by[(a, *k)]["verified"], by[(b, *k)]["submitted"], by[(b, *k)]["verified"]) for k in keys)
        for (sa, va, sb, vb), n in sorted(c.items()):
            rows.append({"model_a": a, "model_b": b, "a_submitted": sa, "a_verified": va, "b_submitted": sb, "b_verified": vb, "episodes": n})
    write("e2_paired_transitions.csv", rows)

    # Per-model episode measures: recomputed where the episode file allows it, else taken from the stored E2 table.
    with open(archive / E2_DETAILED, encoding="utf-8") as f:
        det = [x for x in csv.DictReader(f) if x["set"] == "E2" and x["arm_or_comparison"] in MODELS]
    stored = {(x["arm_or_comparison"], x["metric"]): (int(float(x["value_a"])), int(x["n_a"])) for x in det}
    out = []
    recomputable = {"verified": "verified", "frozen_end_to_end": "frozen_end_to_end", "answer_correct": "answer_correct",
                    "submitted": "submitted", "context_limit": "context_limit"}
    for m in MODELS:
        s = [e for e in eps if e["model"] == m]
        mine = {k: (sum(e[c] for e in s), len(s)) for k, c in recomputable.items()}
        mine["max_steps"] = (sum(e["termination"] == "max_steps" for e in s), len(s))
        mine["no_tool_call"] = (sum(e["termination"] == "no_tool_call" for e in s), len(s))
        mine["verified_given_submitted"] = (sum(e["verified"] for e in s if e["submitted"]), sum(e["submitted"] for e in s))
        for (mm, metric), (v, n) in sorted(stored.items()):
            if mm != m:
                continue
            if metric in mine:
                assert mine[metric] == (v, n), (m, metric, mine[metric], (v, n))
        for metric, (v, n) in mine.items():
            out.append({"model": m, "measure": metric, "count": v, "denominator": n, "source": "recomputed from episode verdicts"})
        for (mm, metric), (v, n) in sorted(stored.items()):
            if mm == m and metric not in mine:
                out.append({"model": m, "measure": metric, "count": v, "denominator": n,
                            "source": "stored E2 failure diagnostics (evaluation/failures.py codes)"})
    checks["e2_counts_match_stored"] = True
    write("e2_episode_measures.csv", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, type=Path)
    a = ap.parse_args()
    checks: dict = {}
    sft(a.archive, checks)
    grpo(a.archive, checks)
    e2(a.archive, checks)
    with open(OUT / "export_checks.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=1)
        f.write("\n")
    print("wrote results/export_checks.json")


if __name__ == "__main__":
    main()
