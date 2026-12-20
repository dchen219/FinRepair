"""Paired comparison of two models on the same tasks and seeds (B - A), with task-cluster and company-cluster bootstrap intervals.

Episodes are matched by (task_id, rollout).  A task's value is the mean over its rollouts.  Every episode is in the denominator: a ContextLimit episode
counts as not VERIFIED.  The interval is the percentile of 10,000 paired resamples of the tasks (numpy PCG64, seed 20261127), the procedure behind the
reported intervals.  Tasks of one company are not independent, so the company-cluster interval is reported beside it as a sensitivity check.  Both
describe uncertainty over tasks only, not over training seeds.

  python -m evaluation.compare A.csv B.csv          CSV with columns task_id, rollout, cik and 0/1 metric columns (e.g. verified, context_limit)
"""
from __future__ import annotations

import csv
import sys

import numpy as np

SEED, RESAMPLES = 20261127, 10000


def task_means(rows: list[dict], metric: str) -> dict[str, float]:
    out: dict[str, list[float]] = {}
    for r in rows:
        out.setdefault(r["task_id"], []).append(float(r[metric]))
    return {t: float(np.mean(v)) for t, v in out.items()}


def paired(a: list[dict], b: list[dict], metric: str, seed: int = SEED, n: int = RESAMPLES) -> dict:
    """{A, B, diff, ci95_task, ci95_company} in proportions; refuses unmatched episodes."""
    key = lambda r: (r["task_id"], int(r["rollout"]))  # noqa: E731
    if sorted(map(key, a)) != sorted(map(key, b)):
        raise ValueError("the two runs do not have the same (task, rollout) episodes")
    tasks = list(dict.fromkeys(r["task_id"] for r in a))
    cik = {r["task_id"]: str(r["cik"]) for r in a}
    cos = sorted(set(cik.values()))
    ma, mb = task_means(a, metric), task_means(b, metric)
    d = np.array([mb[t] - ma[t] for t in tasks])
    rng = np.random.default_rng(seed)
    it, ic = rng.integers(0, len(tasks), (n, len(tasks))), rng.integers(0, len(cos), (n, len(cos)))
    s = np.array([sum(d[i] for i, t in enumerate(tasks) if cik[t] == c) for c in cos])
    k = np.array([sum(cik[t] == c for t in tasks) for c in cos])
    ci = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    return {"metric": metric, "tasks": len(tasks), "episodes": len(a), "A": float(np.mean([float(r[metric]) for r in a])), "B": float(np.mean([float(r[metric]) for r in b])),
            "diff": float(d.mean()), "ci95_task": ci(d[it].mean(1)), "ci95_company": ci(s[ic].sum(1) / k[ic].sum(1))}


def conditional(a: list[dict], b: list[dict], seed: int = SEED, n: int = RESAMPLES) -> dict:
    """VERIFIED among submitted episodes, B - A (ratio of sums, same task resampling).  The submitted sets differ between models: descriptive only."""
    tasks = list(dict.fromkeys(r["task_id"] for r in a))

    def sums(rows):
        out = {t: [0, 0] for t in tasks}
        for r in rows:
            s = int(r["submitted"])
            out[r["task_id"]][0] += s and int(r["verified"])
            out[r["task_id"]][1] += s
        return np.array([out[t] for t in tasks])
    A, B = sums(a), sums(b)
    i = np.random.default_rng(seed).integers(0, len(tasks), (n, len(tasks)))
    f = lambda M: M[i].sum(1)[:, 0] / M[i].sum(1)[:, 1]  # noqa: E731
    return {"A": A.sum(0).tolist(), "B": B.sum(0).tolist(), "diff": round(float(B.sum(0)[0] / B.sum(0)[1] - A.sum(0)[0] / A.sum(0)[1]), 4),
            "ci95_task": np.percentile(f(B) - f(A), [2.5, 97.5]).round(4).tolist()}


def read(p) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    a, b = read(sys.argv[1]), read(sys.argv[2])
    for m in [c for c in a[0] if c not in ("task_id", "rollout", "cik", "model")]:
        print(paired(a, b, m))
