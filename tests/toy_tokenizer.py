"""A small deterministic tokenizer with the methods the trainers use, so that CPU tests need no model download.

Words seen in the given texts get their own ids; any other text falls back to one id per character.  Encoding is exactly reversible.
The chat template is a plain rendering of roles, tool calls and tool results; it stands in for Qwen3's template and is not equal to it.
"""
from __future__ import annotations

import json
import re

WORD = re.compile(r"\w+|\s|[^\w\s]")
SPECIAL = ("<|eos|>", "<|pad|>")
CHARS = [chr(i) for i in range(32, 127)] + ["\n", "\t"]


class ToyTokenizer:
    def __init__(self, words):
        self.vocab = list(SPECIAL) + CHARS + sorted(set(words) - set(CHARS))
        self.ids = {w: i for i, w in enumerate(self.vocab)}
        self.eos_token_id, self.pad_token_id = 0, 1

    @classmethod
    def for_texts(cls, texts):
        from agent import navigation as NV
        texts = [*texts, NV.SYSTEM, json.dumps(NV.SPECS), TEMPLATE_WORDS]
        return cls(w for t in texts for w in WORD.findall(t) if len(w) > 1)

    def __len__(self):
        return len(self.vocab)

    def _pieces(self, s):
        for m in WORD.finditer(s):
            w = m.group(0)
            if w in self.ids:
                yield w, m.start(), m.end()
            else:
                for k, ch in enumerate(w):
                    yield (ch if ch in self.ids else "?"), m.start() + k, m.start() + k + 1

    def encode(self, s, add_special_tokens=False):
        return [self.ids[w] for w, _, _ in self._pieces(s)]

    def __call__(self, s, add_special_tokens=False, return_offsets_mapping=False):
        ps = list(self._pieces(s))
        out = {"input_ids": [self.ids[w] for w, _, _ in ps]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(a, b) for _, a, b in ps]
        return out

    def decode(self, ids, skip_special_tokens=True):
        return "".join("" if (i < len(SPECIAL) and skip_special_tokens) else self.vocab[i] if i < len(self.vocab) else "" for i in ids)

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False, enable_thinking=False):
        out = ["<|im_start|>system\n" + json.dumps(tools or []) + "<|im_end|>\n"]
        for m in messages:
            body = m.get("content") or ""
            for c in m.get("tool_calls") or []:
                body += "\n<tool_call>\n" + json.dumps({"name": c["function"]["name"], "arguments": c["function"]["arguments"]}) + "\n</tool_call>"
            out.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)


TEMPLATE_WORDS = "<|im_start|> <|im_end|> system user assistant tool tool_call name arguments"
