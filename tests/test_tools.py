"""Tool contracts, malformed inputs, provenance, gold isolation, determinism.  The record is synthetic."""
import json

import pytest

from agent.tools import TOOL_SPECS, ToolEnvironment
from agent.tools.calculator import CalcError, evaluate
from agent.tools.document import PageDocument

REC = {
    "filename": "XYZ/2018/page_10.pdf",
    "pre_text": ["revenue grew strongly in 2018 .", "( in millions )"],
    "post_text": ["operating costs were stable ."],
    "table": [["", "2018", "2017"], ["net sales", "$ 1,200", "$ 1,000"], ["operating costs", "300", "250"]],
    "qa": {"question": "SECRET QUESTION", "answer": "20%", "program": "subtract(1200, 1000), divide(#0, 1000)",
           "exe_ans": 0.2, "gold_inds": {"table_1": "the net sales of 2018 is $ 1,200 ;"}},
    "table_retrieved": [{"ind": "table_1", "score": 1.0}],
}


@pytest.fixture
def env():
    return ToolEnvironment([PageDocument.from_finqa_record(REC)])


@pytest.fixture
def doc_id():
    return PageDocument.from_finqa_record(REC).document_id


def test_tool_specs_are_valid_json_schemas():
    import jsonschema
    assert [t["name"] for t in TOOL_SPECS] == ["search_document", "read_table", "calculate", "submit_answer"]
    for t in TOOL_SPECS:
        jsonschema.Draft202012Validator.check_schema(t["parameters"])
        assert t["parameters"]["additionalProperties"] is False
    json.dumps(TOOL_SPECS)


def test_document_holds_no_gold_fields():
    d = PageDocument.from_finqa_record(REC)
    blob = json.dumps(d.__dict__, default=lambda o: o.__dict__)
    for secret in ("SECRET QUESTION", "subtract(1200", "gold_inds", "exe_ans", "table_retrieved", "the net sales of"):
        assert secret not in blob


def test_search_is_deterministic_and_has_provenance(env, doc_id):
    a = env.call("search_document", {"query": "net sales 2018", "document_id": doc_id})
    b = ToolEnvironment([PageDocument.from_finqa_record(REC)]).call(
        "search_document", {"query": "net sales 2018", "document_id": doc_id})
    assert a == b and a["ok"]
    top = a["results"][0]
    assert top["evidence_id"] == "table_0.row_1" and top["table_header"] == ["", "2018", "2017"]
    assert all({"evidence_id", "kind", "section", "score", "text"} <= set(r) for r in a["results"])


def test_search_no_hits_and_errors(env, doc_id):
    r = env.call("search_document", {"query": "zebra", "document_id": doc_id})
    assert r["ok"] and r["n_results"] == 0 and "message" in r
    assert env.call("search_document", {"query": "...", "document_id": doc_id})["error"]["code"] == "empty_query"
    assert env.call("search_document", {"query": "x", "document_id": "doc_nope"})["error"]["code"] == "unknown_document"
    assert env.call("search_document", {"query": "", "document_id": doc_id})["error"]["code"] == "invalid_arguments"
    assert env.call("search_document", {"query": "x", "document_id": doc_id, "top_k": 99})["error"]["code"] == "invalid_arguments"


def test_read_table_preserves_header_units_periods(env, doc_id):
    r = env.call("read_table", {"document_id": doc_id, "table_id": "table_0"})
    assert r["ok"] and r["header"] == ["", "2018", "2017"] and r["n_rows"] == 3
    assert r["rows"][1] == {"evidence_id": "table_0.row_1", "cells": ["net sales", "$ 1,200", "$ 1,000"]}
    assert {"unit": "millions", "evidence_id": "text_1", "column": None, "span": "in millions"} in r["units_hints"]
    assert [p["years"] for p in r["period_columns"]] == [["2018"], ["2017"]]


def test_read_table_missing_table_is_explicit(doc_id):
    rec = dict(REC, table=[])
    d = PageDocument.from_finqa_record(rec)
    e = ToolEnvironment([d])
    r = e.call("read_table", {"document_id": d.document_id, "table_id": "table_0"})
    assert r["error"]["code"] == "table_not_found" and r["error"]["available"] == []
    r = ToolEnvironment([PageDocument.from_finqa_record(REC)]).call(
        "read_table", {"document_id": doc_id, "table_id": "table_7"})
    assert r["error"]["code"] == "table_not_found"


@pytest.mark.parametrize("expr,val", [("(1200-1000)/1000", 0.2), ("2**10", 1024.0), ("-3+abs(-2)", -1.0),
                                      ("round(2/3, 3)", 0.667), ("max(1, 5, 3)", 5.0)])
def test_calculator_values(expr, val):
    assert evaluate(expr) == val


@pytest.mark.parametrize("expr,code", [
    ("__import__('os').system('x')", "disallowed_syntax"), ("open('f')", "disallowed_syntax"),
    ("a + 1", "disallowed_syntax"), ("(1).real", "disallowed_syntax"), ("1/0", "division_by_zero"),
    ("2**1000", "exponent_too_large"), ("1,200 + 3", "disallowed_syntax"), ("5% * 2", "disallowed_syntax"),
    ("$5", "disallowed_syntax"), ("1 +", "syntax_error"), ("", "empty_expression"), ("1" * 400, "expression_too_long"),
    ("[1,2]", "disallowed_syntax"), ("'a'*3", "disallowed_syntax"), ("(-8) ** 0.5", "complex_result"),
])
def test_calculator_rejects(expr, code):
    with pytest.raises(CalcError) as e:
        evaluate(expr)
    assert e.value.code == code


def test_calculate_tool_wraps_errors(env):
    assert env.call("calculate", {"expression": "1/0"}) == {
        "ok": False, "error": {"code": "division_by_zero", "message": "division by zero"}}
    assert env.call("calculate", {"expression": "2*3"})["value"] == 6.0


def test_calculator_source_has_no_eval():
    import agent.tools.calculator as c
    src = open(c.__file__, encoding="utf-8").read().split('"""', 2)[-1]
    assert "eval(" not in src and "exec(" not in src


@pytest.mark.parametrize("args,code", [
    ({"answer": "20%"}, "invalid_arguments"),
    ({"answer": "20%", "evidence_ids": []}, "invalid_arguments"),
    ({"answer": "  ", "evidence_ids": ["text_0"]}, "empty_answer"),
    ({"answer": "20%", "evidence_ids": ["table_9.row_1"]}, "unknown_evidence_id"),
    ({"answer": "20%", "evidence_ids": ["text_0"], "confidence": 1}, "invalid_arguments"),
])
def test_submit_validation(env, args, code):
    assert env.call("submit_answer", args)["error"]["code"] == code
    assert env.submission is None


def test_submit_gives_no_correctness_feedback(env, doc_id):
    env.call("read_table", {"document_id": doc_id, "table_id": "table_0"})
    r = env.call("submit_answer", {"answer": "999", "evidence_ids": ["table_0.row_1", "text_2"]})
    assert r == {"ok": True, "accepted": True, "message": "answer recorded; episode ends"}
    assert env.submission["evidence_seen_before_submit"] == [True, False]
    assert env.call("calculate", {"expression": "1+1"})["error"]["code"] == "episode_finished"


@pytest.mark.parametrize("name,args", [("grade", {}), ("search_document", "notjson"), ("read_table", None)])
def test_unknown_tool_and_malformed(env, name, args):
    r = env.call(name, args)
    assert not r["ok"] and r["error"]["code"] in ("unknown_tool", "malformed_arguments")
