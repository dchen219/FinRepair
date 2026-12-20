"""Paired bootstrap on synthetic episode rows (no evaluation data)."""
import random

import pytest

from evaluation import compare as C


def rows(p, seed):
    rg = random.Random(seed)
    return [{"task_id": f"t{t}", "rollout": r, "cik": t % 5, "verified": int(rg.random() < p), "submitted": 1} for t in range(40) for r in range(3)]


def test_difference_interval_and_determinism():
    a, b = rows(.3, 1), rows(.6, 2)
    x = C.paired(a, b, "verified")
    assert x["diff"] == pytest.approx(x["B"] - x["A"]) and x["episodes"] == 120 and x["tasks"] == 40
    assert x["ci95_task"][0] < x["diff"] < x["ci95_task"][1] and x["ci95_company"][0] <= x["diff"] <= x["ci95_company"][1]
    assert C.paired(a, b, "verified") == x and C.paired(a, a, "verified")["ci95_task"] == [0.0, 0.0]


def test_unmatched_episodes_are_refused():
    with pytest.raises(ValueError):
        C.paired(rows(.3, 1), rows(.3, 1)[:-1], "verified")


def test_conditional_accuracy_is_a_ratio_of_sums():
    a, b = rows(.5, 3), rows(.5, 4)
    for r in b[:30]:
        r["submitted"] = 0
    x = C.conditional(a, b)
    assert x["B"][1] == 90 and x["diff"] == pytest.approx(round(x["B"][0] / x["B"][1] - x["A"][0] / x["A"][1], 4))
