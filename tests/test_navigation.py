"""Navigation tool contract and per-episode diagnostics.  Synthetic documents; scripted agents; no model, no network.

Passing these tests shows what the contract does.  It does not show that a model will follow it.
"""
import copy
import json

import pytest

import test_grading as G
from agent import diagnostics as DG, navigation as NV
from agent.backends import ModelTurn, parse_hermes_tool_calls
from agent.filing import make_document, restore
from agent.prompts import get_prompt
from agent.runtime import AgentTask, RuntimeConfig, run_episode
from agent.tools.environment import TOOL_SPECS, ToolEnvironment
from agent.trajectory_logger import TrajectoryLogger
from evaluation import reference_grader as RG, verdict as BR


A = make_document("CIK1/x", ["Head."], [["", "2025", "2024"], ["Cash", "10", "8"], ["Receivables", "5", "4"]])


B2 = make_document("CIK1/x", ["Head."], [["", "2025"], ["Inventory", "7"], ["Prepaid", "3"]])


C3 = make_document("CIK1/x", ["Head."], [["", "2025"], ["Debt", "9"]])


GONE = "doc_ffffffffffff"


def line(d, title):
    return f"{d if isinstance(d, str) else d.document_id}: {title}. Columns: 2025. 2 rows."


INDEX = make_document("CIK1/x", ["Test Co. Form 10-K.", line(A, "Balance sheet cash"), line(B2, "Balance sheet inventory"), line(C3, "Debt schedule"), line(GONE, "Missing pension schedule")], [])


def env():
    return NV.NavEnvironment([INDEX, A, B2, C3])


def search(e, q, d=None, **k):
    return e.call("search_document", {"query": q, "document_id": d or INDEX.document_id, **k})


def read(e, d, t="table_0"):
    return e.call("read_table", {"document_id": d, "table_id": t})


def code(o):
    return (o.get("error") or {}).get("code")


class Turns:
    name, checkpoint, deterministic, sampling = "t", "t", True, None

    def __init__(self, raws):
        self.raws, self.messages, self.k = list(raws), [], 0

    def generate(self, messages, tools):
        self.messages = messages
        raw = self.raws.pop(0) if self.raws else ""
        raw = raw if isinstance(raw, str) else "<tool_call>\n" + json.dumps({"name": raw[0], "arguments": raw[1]}) + "\n</tool_call>"
        v, c = parse_hermes_tool_calls(raw, f"t{self.k}")
        self.k += 1
        return ModelTurn(v, c, raw, {}, 0.0, 0.0, "stop")


def run(raws, e=None, prompt=None, agent=None):
    e, b = e or env(), agent or Turns(raws)
    r = run_episode(AgentTask("t", "What is cash?", INDEX.overview()), e, b, RuntimeConfig(max_steps=10), TrajectoryLogger(None), prompt=prompt or NV.PROMPT)
    return r, b.messages, DG.diagnose(b.messages, INDEX.document_id, r.termination_reason, r.submission)


SE = lambda q="balance sheet cash", d=None: ("search_document", {"query": q, "document_id": d or INDEX.document_id})  # noqa: E731


RD = lambda d, t="table_0": ("read_table", {"document_id": d, "table_id": t})  # noqa: E731


SUB = ("submit_answer", {"answer": "15", "evidence_ids": ["table_0.row_1"]})


CALC = ("calculate", {"expression": "10 + 5"})


def test_index_leads_to_the_document_of_the_result():
    e = env()
    o = search(e, "cash")
    x = o["results"][0]
    assert o["searched_document_id"] == INDEX.document_id and "document_id" not in o
    assert (x["document_id"], x["table_id"]) == (A.document_id, "table_0")
    assert read(e, x["document_id"], x["table_id"])["ok"]


def test_the_head_line_of_the_index_leads_to_no_table():
    x = search(env(), "form 10-K")["results"][0]
    assert x["document_id"] == INDEX.document_id and x["table_id"] is None


def test_search_inside_a_table_document_returns_its_own_ids():
    e = env()
    search(e, "cash")
    x = search(e, "receivables", A.document_id)["results"][0]
    assert x["kind"] == "table_row" and (x["document_id"], x["table_id"]) == (A.document_id, "table_0")


def test_read_output_calculate_and_submit_are_those_of_tools_v1():
    e, p = env(), ToolEnvironment([INDEX, A, B2, C3])
    search(e, "cash")
    assert read(e, A.document_id) == read(p, A.document_id)
    for n, a in (("calculate", {"expression": "10 / 4"}), ("calculate", {"expression": "10 +"}), ("submit_answer", {"answer": "1", "evidence_ids": ["text_99"]})):
        assert e.call(n, a) == p.call(n, a)
    assert NV.strip_descriptions(NV.SPECS) == NV.strip_descriptions(TOOL_SPECS)


def test_results_text_and_order_are_those_of_tools_v1():
    a, b = search(env(), "balance sheet cash"), ToolEnvironment([INDEX, A, B2, C3]).call("search_document", {"query": "balance sheet cash", "document_id": INDEX.document_id})
    drop = lambda o: [{k: v for k, v in x.items() if k not in ("document_id", "table_id")} for x in o["results"]]  # noqa: E731
    assert drop(a) == drop(b)


def test_index_id_is_refused_for_read_table_before_and_after_search():
    e = env()
    for _ in range(2):
        o = read(e, INDEX.document_id)
        assert code(o) == "table_not_found" and "index document" in o["error"]["message"]
        search(e, "cash")


def test_right_document_wrong_table():
    e = env()
    search(e, "cash")
    o = read(e, A.document_id, "table_1")
    assert code(o) == "table_not_found" and "same search result" in o["error"]["message"]


def test_existing_but_undiscovered_and_nonexistent_documents_get_the_same_answer():
    e = env()
    search(e, "cash")
    a, b = read(e, C3.document_id), read(e, "doc_123456789abc")
    assert a == b and code(a) == "unknown_document"
    assert search(e, "debt", C3.document_id) == search(e, "debt", "doc_123456789abc")


def test_errors_list_no_ids_and_nothing_is_replaced():
    e = env()
    search(e, "cash")
    for o in (read(e, INDEX.document_id), read(e, A.document_id, "table_9"), read(e, C3.document_id), read(e, "doc_123456789abc"), search(e, "x", "doc_123456789abc")):
        assert not o["ok"] and set(o["error"]) == {"code", "message"} and "doc_" not in o["error"]["message"] and "table_0" not in o["error"]["message"]


def test_a_failed_read_grants_nothing():
    e = env()
    before = set(e.granted)
    read(e, A.document_id)
    assert e.granted == before == set()


def test_every_returned_candidate_can_be_read_in_any_order_and_again():
    e = env()
    got = [(x["document_id"], x["table_id"]) for x in search(e, "balance sheet")["results"] if x["table_id"]]
    assert {A.document_id, B2.document_id} <= {d for d, _ in got}
    for d, t in [*reversed(got), *got]:
        assert read(e, d, t)["ok"]
    search(e, "debt")
    assert read(e, A.document_id)["ok"] and read(e, C3.document_id)["ok"]


def test_a_later_empty_search_takes_nothing_back():
    e = env()
    search(e, "cash")
    assert search(e, "zzzz")["results"] == [] and read(e, A.document_id)["ok"]


def test_ids_of_one_result_cannot_be_mixed_with_another_table():
    e = env()
    e.granted |= {(A.document_id, "table_0"), (B2.document_id, "table_7")}
    assert code(read(e, A.document_id, "table_7")) == "table_not_found"


def test_the_ledger_is_per_episode():
    e = env()
    search(e, "cash")
    assert read(e, A.document_id)["ok"] and not read(env(), A.document_id)["ok"]


def test_recovery_after_table_not_found():
    r, m, n = run([SE(), RD(INDEX.document_id), RD(A.document_id), CALC, SUB])
    assert r.termination_reason == "submitted" and n["identifier_errors_recovered"] == [1, 1] and n["read_success"] == 0.5 and n["evidence_acquired_before_submission"]
    assert n["counts"]["read_index_id"] == 1 and n["counts"]["read_grounded_pair"] == 1


def test_no_recovery_is_counted_with_repeats():
    r, m, n = run([SE(), RD(INDEX.document_id), RD(INDEX.document_id), SE("inventory"), RD(INDEX.document_id)])
    assert n["identifier_errors_recovered"] == [0, 3] and n["counts"]["repeated_failed"] == 2 and n["counts"]["repeated_failed_without_new_information"] == 1 and not n["evidence_acquired"]


def test_a_success_before_the_error_is_no_recovery():
    _, _, n = run([SE(), RD(A.document_id), RD(INDEX.document_id)])
    assert n["errors_recovered"] == n["identifier_errors_recovered"] == [0, 1]


def ctx(prompt, e):
    return NV.contradictions(prompt.system, prompt.user(AgentTask("t", "What is cash?", INDEX.overview())), e, INDEX.document_id, "cash")


def test_the_single_page_prompt_contradicts_multi_document_tools_and_the_navigation_prompt_does_not():
    old = ctx(get_prompt("p2-v1"), ToolEnvironment([INDEX, A, B2, C3]))
    assert "the prompt tells the agent to use the index id in all tool calls, but the index has no table" in old and len(old) == 7
    assert ctx(NV.PROMPT, env()) == []


@pytest.mark.parametrize("change,word", [
    (lambda p, e: (p.system.replace("read_table(document_id, table_id)", "read_table(table_id)"), e), "signature of read_table"),
    (lambda p, e: (p.system.replace("- calculate(", "- compute("), e), "tools listed"),
    (lambda p, e: (p.system.replace("Never invent", "Invent"), e), "rules are missing"),
    (lambda p, e: (p.system + " one financial document page", e), "one document"),
    (lambda p, e: (p.system, ToolEnvironment([INDEX, A])), "search results do not return"),
])
def test_contradiction_check_notices_planted_faults(change, word):
    s, e = change(NV.PROMPT, env())
    u = NV.PROMPT.user(AgentTask("t", "q", INDEX.overview()))
    assert any(word in x for x in NV.contradictions(s, u, e, INDEX.document_id, "cash"))


def test_user_prompt_names_the_index_id_once_and_no_table():
    u = NV.PROMPT.user(AgentTask("t", "What is cash?", INDEX.overview()))
    assert u.count(INDEX.document_id) == 1 and f'"index_document_id": "{INDEX.document_id}"' in u and "table_0" not in u
    assert not any(d.document_id in u + NV.SYSTEM for d in (A, B2, C3)) and "gold" not in u
    with pytest.raises(ValueError):
        NV.user_prompt("q", A.overview())


def test_navigation_prompt_differs_from_the_single_page_prompt_only_in_navigation_text():
    old = [x for x in get_prompt("p2-v1").system.split("\n") if x.startswith("- ") and "search_document(" not in x]
    assert all(x in NV.SYSTEM.split("\n") for x in old) and NV.PROMPT.nudge == get_prompt("p2-v1").nudge


def test_a_line_that_names_a_missing_document_leads_nowhere():
    e = env()
    x = search(e, "pension")["results"][0]
    assert x["document_id"] is None and x["table_id"] is None and code(read(e, GONE)) == "unknown_document"


def test_an_id_inside_a_table_document_grants_nothing_about_another():
    t = make_document("CIK1/x", [f"{C3.document_id}: see there"], [["", "2025"], ["Cash", "1"]])
    i = make_document("CIK1/x", [line(t, "Cash note")], [])
    e = NV.NavEnvironment([i, t, C3])
    e.call("search_document", {"query": "cash", "document_id": i.document_id})
    x = e.call("search_document", {"query": "see there", "document_id": t.document_id})["results"][0]
    assert x["document_id"] == t.document_id and not read(e, C3.document_id)["ok"]


@pytest.mark.parametrize("obs", [{"ok": True}, {"ok": True, "results": None}, {"ok": True, "results": ["x"]}, {"ok": True, "results": [{"text": "x"}]}])
def test_malformed_search_results_are_a_harness_fault(obs):
    m = [{"role": "system", "content": ""}, {"role": "user", "content": ""}, {"role": "assistant", "content": "", "tool_calls": [{"name": "search_document", "arguments": {"query": "q", "document_id": INDEX.document_id}}]}, {"role": "tool", "content": json.dumps(obs)}]
    assert DG.diagnose(m, INDEX.document_id)["harness"] == ["malformed_search_result"]


def test_schema_errors_and_unparsable_calls():
    r, m, n = run(['<tool_call>\n{bad</tool_call>', ("read_table", {"document_id": A.document_id}), ("lookup", {}), "thinking", SE()])
    assert n["counts"]["schema_invalid"] == 3 and n["counts"]["selected_unknown_or_unparsed"] == 2 and n["counts"]["turns_without_tool_call"] >= 1 and n["schema_validity"] == 0.25


def call(n, a):
    return (n, a)


def nav_episode(t, raws):
    docs = restore(t)
    b = Turns(raws)
    r = run_episode(AgentTask(t["task_id"], t["question"], docs[0].overview()), NV.NavEnvironment(docs), b, RuntimeConfig(max_steps=10), TrajectoryLogger(None), prompt=NV.PROMPT)
    return r, b.messages, docs


def wide(t):
    return ("search_document", {"query": "columns rows", "document_id": t["documents"][0]["document_id"], "top_k": 10})


def solved(answer="1325", expr="910 + 340 + 75", reads=True):
    t = G.F1
    cells = [G.CASH(), G.REC(), G.PRE()]
    ds = list(dict.fromkeys(d for d, _ in cells))
    raws = [wide(t), *([RD(d) for d in ds] if reads else []), ("calculate", {"expression": expr}), ("submit_answer", {"answer": answer, "evidence_ids": list(dict.fromkeys(f"table_0.row_{r}" for _, r in cells))})]
    r, m, docs = nav_episode(t, raws)
    a = BR.assess(t, NV.grader_messages(m), r.submission, docs, G.SYS, r.termination_reason)
    n = DG.diagnose(m, docs[0].document_id, r.termination_reason, r.submission)
    return a, n, m


def test_verdicts_are_kept_under_the_navigation_environment():
    a, n, m = solved()
    assert a["verdict"] == "VERIFIED" and BR.training_label(a) == "positive" and DG.classify(n, a)["class"] is None


def test_adapter_renames_one_key_only():
    _, _, m = solved()
    x = NV.grader_messages(m)
    for p, q in zip(m, x):
        if p["role"] != "tool":
            assert p == q
        else:
            o, u = json.loads(p["content"]), json.loads(q["content"])
            assert {("document_id" if k == "searched_document_id" else k): v for k, v in o.items()} == u
    assert NV.grader_messages(x) == x


def test_both_identifier_error_codes_count_as_invalid_in_the_reference_grader():
    assert set(DG.ID_CODES) <= RG.INVALID


def test_wrong_number_without_table_is_navigation_not_finance():
    a, n, _ = solved("999", "900 + 99", reads=False)
    c = DG.classify(n, a)
    assert a["verdict"] == "INVALID" and c["class"] == "Tool Navigation Failure" and c["codes"] == ["no_table_read"]


def test_wrong_number_after_reading_is_suspected_finance_never_confirmed():
    a, n, _ = solved("1250", "910 + 340")
    c = DG.classify(n, a)
    assert a["verdict"] == "INVALID" and c["class"] == "Financial Reasoning Failure" and c["status"] == "suspected"


def test_right_number_unproven_stays_uncertain_and_unlabelled():
    a, n, _ = solved(expr="1000 + 325")
    assert a["verdict"] == "UNRESOLVED" and DG.classify(n, a)["class"] == "Evaluation Uncertainty" and BR.training_label(a) is None


def test_technical_and_harness_faults_come_first():
    a, n, _ = solved("1250", "910 + 340")
    assert DG.classify(n, {**a, "technical": True})["class"] == "Harness/Environment Failure"
    assert DG.classify({**n, "harness": ["granted_table_refused"]}, a)["class"] == "Harness/Environment Failure"


def test_no_submission_after_reading_is_uncertain_and_without_reading_navigation():
    t = G.F1
    for raws, want in (([wide(t), RD(G.CASH()[0])] + [wide(t)] * 8, "Evaluation Uncertainty"), ([wide(t)] + [RD(t["documents"][0]["document_id"])] * 9, "Tool Navigation Failure")):
        r, m, docs = nav_episode(t, raws)
        a = BR.assess(t, NV.grader_messages(m), r.submission, docs, G.SYS, r.termination_reason)
        assert a["why"] == ["no_submission"] and DG.classify(DG.diagnose(m, docs[0].document_id, r.termination_reason, r.submission), a)["class"] == want and BR.training_label(a) is None


def test_incomplete_evidence_is_not_called_finance():
    a, n, _ = solved("1250", "910 + 340")
    a = copy.deepcopy(a)
    a["failures"].append({"kind": "evidence", "code": "reference_table_not_read", "status": "suspected"})
    assert DG.classify(n, a)["class"] == "Evaluation Uncertainty"


def test_diagnostics_use_no_task_field():
    import inspect
    assert list(inspect.signature(DG.diagnose).parameters) == ["messages", "index_id", "termination", "submission"]
