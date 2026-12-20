"""Assistant-token masks.  One example is one executed assistant turn; prompt tokens (system, user, tool output, earlier turns) never carry loss.

full         every token of the executed assistant turn
format-only  the turn's structure: wrapper, tool name, JSON keys and punctuation, quotes, end token.  Argument VALUES carry no loss, and a token that mixes structure and value carries none.
"""
from __future__ import annotations

import json
import re
from typing import Iterator

IGNORE = -100


class DataError(ValueError):
    pass


CALL = re.compile(r'<tool_call>\n(\{"name": "[a-z_]+", "arguments": )(\{.*\})(\}\n</tool_call>)', re.S)


def turn_examples(rec: dict) -> Iterator[dict]:
    """{task_id, prompt_messages, completion} for every assistant turn of a replayed trajectory; the completion is the exact raw text of that turn."""
    msgs, turns = rec["messages"], iter(rec["raw_outputs"])
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            yield {"task_id": rec["task_id"], "prompt_messages": msgs[:i], "completion": next(turns)}


def value_spans(completion: str) -> list[tuple[int, int]]:
    """Character spans of argument values: the inside of strings, whole numbers, and list items' insides."""
    m = CALL.fullmatch(completion)
    if not m:
        raise DataError("not a canonical tool call")
    start, args = m.start(2), m.group(2)
    if json.dumps(json.loads(args)) != args:
        raise DataError("arguments are not canonical JSON")
    spans, i, dec = [], 1, json.JSONDecoder()
    while args[i] != "}":
        key, i = dec.raw_decode(args, i)
        i += 2                                                                 # ': '
        j = i
        val, i = dec.raw_decode(args, i)
        if isinstance(val, str):
            spans.append((start + j + 1, start + i - 1))
        elif isinstance(val, list) and all(isinstance(x, str) for x in val):
            k = j + 1
            while args[k] != "]":
                a = k
                _, k = dec.raw_decode(args, k)
                spans.append((start + a + 1, start + k - 1))
                k += 2 if args[k] == "," else 0
        else:
            spans.append((start + j, start + i))
        i += 2 if args[i] == "," else 0
    return [s for s in spans if s[1] > s[0]]


def format_labels(completion: str, ids: list[int], offsets: list[tuple[int, int]]) -> list[int]:
    """Token labels of one completion; offsets are the tokenizer's character spans."""
    spans = value_spans(completion)
    if len(ids) != len(offsets) or (offsets and offsets[-1][1] != len(completion)):
        raise DataError("offsets do not cover the completion")
    return [IGNORE if any(a < e and s < b for s, e in spans) else t for t, (a, b) in zip(ids, offsets)]


def tokenize(ex: dict, render, encode_with_offsets, eos: list[int], max_len: int, arm: str) -> dict:
    """One training example.  Prompt tokens never carry loss; nothing is truncated."""
    if arm not in ("full", "format-only"):
        raise ValueError(arm)
    p, _ = encode_with_offsets(render(ex["prompt_messages"]))
    c, off = encode_with_offsets(ex["completion"])
    if len(p) + len(c) + len(eos) > max_len:
        raise DataError(f"{ex['task_id']}: longer than {max_len} tokens")
    lab = list(c) if arm == "full" else format_labels(ex["completion"], c, off)
    return {"input_ids": p + c + eos, "labels": [IGNORE] * len(p) + lab + eos}
