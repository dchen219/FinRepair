"""Outcome and grounding rewards, and the replay check, on the synthetic filing.  Scripted turns stand in for the model."""
import pytest

import rewards as RW
import test_grading as G
import test_navigation as N
from agent import navigation as NV
from evaluation import replay as RP, verdict as BR
from rewards import grounding as GD

CFG_R1 = {"reward": {"verified": 1.0, "otherwise": 0.0}}
CFG_R2 = {"reward": {"verified": 1.0, "otherwise": 0.0, "grounding_weight": 0.5}}


def episode(expr, answer, cells=None, ids=None, submit=True):
    """Search the index, read the tables of `cells`, calculate, submit.  Returns the assessment with the grounding score."""
    t = G.F1
    cells = cells or [G.CASH(), G.REC(), G.PRE()]
    raws = [N.wide(t), *[N.RD(d) for d in dict.fromkeys(d for d, _ in cells)], ("calculate", {"expression": expr})]
    if submit:
        raws.append(("submit_answer", {"answer": answer, "evidence_ids": ids or list(dict.fromkeys(f"table_0.row_{r}" for _, r in cells))}))
    r, m, docs = N.nav_episode(t, raws + ([] if submit else [N.wide(t)] * 6))
    msgs = NV.grader_messages(m)
    a = BR.assess(t, msgs, r.submission, docs, G.SYS, r.termination_reason)
    return {**a, "grounding": GD.grounding(t, msgs, r.submission, docs, G.SYS, a["verdict"], r.termination_reason)}


def test_outcome_reward_is_one_only_for_verified():
    a = episode("910 + 340 + 75", "1325")
    assert a["verdict"] == "VERIFIED" and RW.reward(a, CFG_R1) == 1.0 and RW.reward(a, CFG_R2) == 1.5 and a["grounding"]["why"] == "verified"
    for b in (episode("910 + 340 + 75", "1326"), episode("910 + 340 + 75", "", submit=False)):
        assert b["verdict"] != "VERIFIED" and RW.reward(b, CFG_R1) == 0.0


def test_grounding_gives_partial_credit_and_penalises_missing_lines_signs_and_padding():
    missing = episode("910 + 340", "1250")                                      # two right lines, one missing; all three rows cited
    assert missing["verdict"] == "INVALID" and missing["grounding"]["matched"] == 2 and missing["grounding"]["g"] == pytest.approx(2 / (2 + 3 - 2 + 1))
    sign = episode("910 - 340 + 75", "645")                                     # one line with the wrong sign
    assert sign["grounding"]["matched"] == 2 and sign["grounding"]["g"] == pytest.approx(2 / (3 + 3 - 2 + 0))
    assert RW.reward(missing, CFG_R2) == pytest.approx(0.5 * missing["grounding"]["g"]) and RW.reward(missing, CFG_R1) == 0.0


def test_grounding_is_zero_without_a_derivation():
    assert episode("910 + 340 + 75", "", submit=False)["grounding"]["why"] == "no_submission"
    one = episode("910", "910", cells=[G.CASH()])                               # a single copied line is no derivation
    assert one["grounding"]["g"] == 0.0
    mental = episode("910 + 340", "1325")                                       # the answer is no calculation result
    assert mental["grounding"]["why"] == "answer_is_no_calculation_result" and mental["grounding"]["g"] == 0.0
    unseen = episode("910 + 340 + 75", "1325", ids=["table_0.row_3", "table_0.row_4", "table_0.row_5", "text_0"])
    assert unseen["grounding"]["g"] == 0.0


def test_the_pinned_assessment_is_not_changed_by_grounding():
    a = episode("910 + 340", "1250")
    a.pop("grounding")
    t = G.F1
    assert a["verdict"] == "INVALID" and a["why"] == ["outcome_incorrect"] and BR.training_label(a) == "negative" and "grounding" not in a
    assert t["parts"][0]["accepted"]                                            # private labels exist, but no prompt or tool output carries them


@pytest.mark.parametrize("i", range(6))
def test_reference_trajectories_replay_under_the_navigation_contract(synthetic, i):
    t = synthetic["tasks"][i]
    r = RP.verify(t, t["reference"]["raw_outputs"], G.SYS)
    if t["reference"]["navigation_replay"] == "VERIFIED":
        assert r["ok"] and r["verdict"] == "VERIFIED" and not r["why"]
    else:                                                                       # reads a table the index never granted
        assert not r["ok"] and "identifier error" in r["why"] and r["verdict"] != "VERIFIED"


def test_replay_refuses_a_trajectory_that_shows_a_withheld_number(synthetic):
    t = synthetic["tasks"][0]
    leaky = {**t, "withheld_magnitudes": ["910"]}                               # pretend a printed number were withheld
    r = RP.verify(leaky, t["reference"]["raw_outputs"], G.SYS)
    assert not r["ok"] and "withheld number shown" in r["why"]
    assert RP.shows("total 1,325 and .5", "1325") and RP.shows("x .5 y", "0.5") and not RP.shows("13250", "1325")
