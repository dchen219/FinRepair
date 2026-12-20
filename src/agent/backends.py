"""Pluggable model backends.

All backends implement `generate(messages, tools) -> ModelTurn`.
  * TransformersBackend   local open-weights model, cost 0; greedy unless an explicit `sampling`
                          config is given
  * OpenAICompatBackend   any /v1/chat/completions server (llama.cpp, vLLM, Ollama, hosted)
  * AnthropicBackend      Claude Messages API
  * ScriptedBackend       fixed turns, tests only (never reported as model results)
  * ReplayBackend         re-emits recorded model turns from a trace (replay)

Paid backends refuse to construct without an explicit BudgetGuard
(max_usd + per-million-token prices supplied by the operator) and refuse a
call whose worst-case cost would exceed the remaining budget.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    call_id: str
    name: str | None
    arguments_raw: str
    arguments: dict | None
    parse_error: str | None = None


@dataclass
class ModelTurn:
    text: str
    tool_calls: list[ToolCall]
    raw_output: str
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    latency_s: float = 0.0
    cost_usd: float = 0.0
    finish_reason: str | None = None


class ModelBackend(Protocol):
    name: str
    checkpoint: str
    deterministic: bool

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelTurn: ...


class BudgetNotConfigured(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetGuard:
    max_usd: float
    usd_per_mtok_input: float
    usd_per_mtok_output: float
    spent_usd: float = 0.0

    def __post_init__(self):
        for v in (self.max_usd, self.usd_per_mtok_input, self.usd_per_mtok_output):
            if not isinstance(v, (int, float)) or v < 0:
                raise BudgetNotConfigured("budget and prices must be non-negative numbers")

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.usd_per_mtok_input + completion_tokens * self.usd_per_mtok_output) / 1e6

    def check(self, est_prompt_tokens: int, max_completion_tokens: int) -> None:
        if self.spent_usd + self.cost(est_prompt_tokens, max_completion_tokens) > self.max_usd:
            raise BudgetExceeded(f"call could exceed budget (spent {self.spent_usd:.4f} of {self.max_usd} USD)")

    def charge(self, prompt_tokens: int, completion_tokens: int) -> float:
        c = self.cost(prompt_tokens, completion_tokens)
        self.spent_usd += c
        return c


# ------------------------------------------------------------------ parsing
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def parse_hermes_tool_calls(text: str, id_prefix: str) -> tuple[str, list[ToolCall]]:
    """Parse Qwen/Hermes-style `<tool_call>{"name":..,"arguments":{..}}</tool_call>` blocks."""
    calls = []
    for i, m in enumerate(_TOOL_CALL_RE.finditer(text)):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                raise ValueError("tool call must be an object with a string 'name'")
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(ToolCall(f"{id_prefix}_{i}", obj["name"], raw, args if isinstance(args, dict) else None,
                                  None if isinstance(args, dict) else "arguments is not an object"))
        except (json.JSONDecodeError, ValueError) as e:
            calls.append(ToolCall(f"{id_prefix}_{i}", None, raw, None, f"unparseable tool call: {e}"))
    visible = _TOOL_CALL_RE.sub("", text).strip()
    return visible, calls


# ------------------------------------------------------------------ local transformers
class TransformersBackend:
    deterministic = True  # greedy decoding; numerics can still differ between devices

    def __init__(self, model_id: str, revision: str, device: str = "cpu", dtype: str = "bfloat16",
                 max_new_tokens: int = 384, max_time_s: float = 180.0, enable_thinking: bool = False,
                 num_threads: int | None = None, quantization: str | None = None,
                 local_path: str | None = None, expected_sha256: str | None = None,
                 sampling: dict | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if num_threads:
            torch.set_num_threads(num_threads)
        torch.manual_seed(0)
        self._torch = torch
        ckpt_suffix = f"+{quantization}" if quantization else ""
        if quantization == "nf4_prequantized":
            # local NF4 checkpoint saved with save_pretrained; verified by sha256 before use
            import hashlib
            from pathlib import Path
            lp = Path(local_path).expanduser()
            h = hashlib.sha256()
            with open(lp / "model.safetensors", "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
            if expected_sha256 and h.hexdigest() != expected_sha256:
                raise ValueError("prequantized checkpoint sha256 mismatch")
            self.tok = AutoTokenizer.from_pretrained(lp)
            self.model = AutoModelForCausalLM.from_pretrained(lp, device_map=device)
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            ckpt_suffix = f"+nf4-prequantized:{h.hexdigest()[:12]}"
        else:
            self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if quantization is None:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                                              dtype=getattr(torch, dtype)).to(device)
        elif quantization == "nf4_prequantized":
            pass
        elif quantization in ("nf4", "int8"):
            from transformers import BitsAndBytesConfig
            q = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                    bnb_4bit_compute_dtype=getattr(torch, dtype))
                 if quantization == "nf4" else BitsAndBytesConfig(load_in_8bit=True))
            self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, quantization_config=q,
                                                              dtype=getattr(torch, dtype), device_map=device)
        else:
            raise ValueError(f"unsupported quantization {quantization!r}")
        self.quantization = quantization
        self.model.eval()
        self.device, self.max_new_tokens, self.max_time_s = device, max_new_tokens, max_time_s
        self.enable_thinking = enable_thinking
        self.name = "transformers"
        self.checkpoint = f"{model_id}@{revision}{ckpt_suffix}"
        self._n = 0
        self.sampling = validate_sampling(sampling)
        if self.sampling is not None:
            self.deterministic = False   # instance attribute; the class default (greedy) is unchanged

    def generation_kwargs(self) -> dict:
        """Decoding arguments for model.generate.  Greedy (the historical default) unless `sampling` was given."""
        kw = {"max_new_tokens": self.max_new_tokens, "do_sample": False, "max_time": self.max_time_s,
              "pad_token_id": self.tok.eos_token_id}
        if self.sampling is not None:
            s = self.sampling
            kw.update(do_sample=True, temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"])
            if s.get("min_p"):      # min_p = 0 means the filter is disabled; it is then not passed at all
                kw["min_p"] = s["min_p"]
        return kw

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        tmpl_tools = [{"type": "function", "function": t} for t in tools]
        prompt = self.tok.apply_chat_template(_to_hf_messages(messages), tools=tmpl_tools, add_generation_prompt=True,
                                              tokenize=False, enable_thinking=self.enable_thinking)
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with self._torch.no_grad():
            out = self.model.generate(**enc, **self.generation_kwargs())
        lat = time.perf_counter() - t0
        new = out[0][enc["input_ids"].shape[1]:]
        raw = self.tok.decode(new, skip_special_tokens=True)
        hit_eos = bool(len(new)) and int(new[-1]) in _eos_ids(self.tok, self.model)
        finish = "stop" if hit_eos else ("length" if len(new) >= self.max_new_tokens else "time_or_length")
        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        self._n += 1
        visible, calls = parse_hermes_tool_calls(text, f"t{self._n}")
        return ModelTurn(visible, calls, raw, {"prompt_tokens": int(enc["input_ids"].shape[1]),
                                               "completion_tokens": int(len(new))}, lat, 0.0, finish)


def validate_sampling(sampling: dict | None) -> dict | None:
    """None -> greedy.  Otherwise {do_sample: true, temperature > 0, 0 < top_p <= 1, top_k >= 1, 0 <= min_p < 1}."""
    if sampling is None:
        return None
    s = dict(sampling)
    if s.get("do_sample") is not True:
        raise ValueError("sampling config must set do_sample: true (omit it for greedy decoding)")
    t, p, k, m = s.get("temperature"), s.get("top_p"), s.get("top_k"), s.get("min_p", 0.0)
    if not (isinstance(t, (int, float)) and t > 0 and isinstance(p, (int, float)) and 0 < p <= 1
            and isinstance(k, int) and k >= 1 and isinstance(m, (int, float)) and 0 <= m < 1):
        raise ValueError(f"invalid sampling config {sampling!r}")
    return {"do_sample": True, "temperature": float(t), "top_p": float(p), "top_k": int(k), "min_p": float(m)}


def _eos_ids(tok, model) -> set[int]:
    ids = model.generation_config.eos_token_id
    ids = ids if isinstance(ids, list) else [ids]
    return {i for i in ids + [tok.eos_token_id] if i is not None}


def _to_hf_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or "",
                        "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                       for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


# ------------------------------------------------------------------ HTTP backends
def _is_local(url: str) -> bool:
    return bool(re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?/", url))


class OpenAICompatBackend:
    """POST {base_url}/chat/completions.  Non-local endpoints require a BudgetGuard."""
    deterministic = False

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, budget: BudgetGuard | None = None,
                 max_tokens: int = 384, timeout_s: float = 120.0, temperature: float = 0.0, transport=None):
        import httpx
        if not _is_local(base_url.rstrip("/") + "/") and budget is None:
            raise BudgetNotConfigured("non-local endpoint requires an explicit budget")
        self.base_url, self.model, self.budget = base_url.rstrip("/"), model, budget
        self.max_tokens, self.temperature = max_tokens, temperature
        key = os.environ.get(api_key_env) if api_key_env else None
        self._client = httpx.Client(timeout=timeout_s, transport=transport,
                                    headers={"Authorization": f"Bearer {key}"} if key else {})
        self.name, self.checkpoint = "openai_compat", f"{model}@{self.base_url}"
        self._n = 0

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        if self.budget:
            self.budget.check(_approx_tokens(messages), self.max_tokens)
        msgs = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                msgs.append({"role": "assistant", "content": m.get("content") or None,
                             "tool_calls": [{"id": c["call_id"], "type": "function",
                                             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                            for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["call_id"], "content": m["content"]})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        body = {"model": self.model, "messages": msgs, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "tools": [{"type": "function", "function": t} for t in tools]}
        t0 = time.perf_counter()
        r = self._client.post(f"{self.base_url}/chat/completions", json=body)
        lat = time.perf_counter() - t0
        r.raise_for_status()
        d = r.json()
        ch = d["choices"][0]
        msg = ch["message"]
        self._n += 1
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            raw = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw)
                calls.append(ToolCall(tc.get("id") or f"o{self._n}_{i}", tc["function"]["name"], raw,
                                      args if isinstance(args, dict) else None,
                                      None if isinstance(args, dict) else "arguments is not an object"))
            except json.JSONDecodeError as e:
                calls.append(ToolCall(tc.get("id") or f"o{self._n}_{i}", tc["function"]["name"], raw, None,
                                      f"unparseable arguments: {e}"))
        text = msg.get("content") or ""
        if not calls and "<tool_call>" in text:
            text, calls = parse_hermes_tool_calls(text, f"o{self._n}")
        u = d.get("usage") or {}
        usage = {"prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0)}
        cost = self.budget.charge(usage["prompt_tokens"], usage["completion_tokens"]) if self.budget else 0.0
        return ModelTurn(text, calls, json.dumps(msg), usage, lat, cost, ch.get("finish_reason"))


class AnthropicBackend:
    """Claude Messages API via httpx.  Always requires a BudgetGuard."""
    deterministic = False
    API_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str, budget: BudgetGuard | None, api_key_env: str = "ANTHROPIC_API_KEY",
                 max_tokens: int = 512, timeout_s: float = 120.0, temperature: float = 0.0, transport=None):
        import httpx
        if budget is None:
            raise BudgetNotConfigured("AnthropicBackend requires an explicit BudgetGuard (max_usd and prices)")
        key = os.environ.get(api_key_env)
        if not key:
            raise BudgetNotConfigured(f"environment variable {api_key_env} is not set")
        self.model, self.budget, self.max_tokens, self.temperature = model, budget, max_tokens, temperature
        self._client = httpx.Client(timeout=timeout_s, transport=transport,
                                    headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                             "content-type": "application/json"})
        self.name, self.checkpoint = "anthropic", model
        self._n = 0

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        self.budget.check(_approx_tokens(messages), self.max_tokens)
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant":
                content = ([{"type": "text", "text": m["content"]}] if m.get("content") else [])
                content += [{"type": "tool_use", "id": c["call_id"], "name": c["name"], "input": c["arguments"]}
                            for c in m.get("tool_calls") or []]
                msgs.append({"role": "assistant", "content": content or [{"type": "text", "text": ""}]})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["call_id"], "content": m["content"]}
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
            else:
                msgs.append({"role": "user", "content": m["content"]})
        body = {"model": self.model, "system": system, "messages": msgs, "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                          for t in tools]}
        t0 = time.perf_counter()
        r = self._client.post(self.API_URL, json=body)
        lat = time.perf_counter() - t0
        r.raise_for_status()
        d = r.json()
        self._n += 1
        text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
        calls = [ToolCall(b["id"], b["name"], json.dumps(b.get("input")), b.get("input")
                          if isinstance(b.get("input"), dict) else None)
                 for b in d.get("content", []) if b.get("type") == "tool_use"]
        u = d.get("usage") or {}
        usage = {"prompt_tokens": u.get("input_tokens", 0), "completion_tokens": u.get("output_tokens", 0)}
        cost = self.budget.charge(usage["prompt_tokens"], usage["completion_tokens"])
        return ModelTurn(text, calls, json.dumps(d.get("content")), usage, lat, cost, d.get("stop_reason"))


def _approx_tokens(messages: list[dict]) -> int:
    """Conservative pre-call estimate (chars/3) used only for budget checks."""
    return sum(len(json.dumps(m)) for m in messages) // 3 + 2000


# ------------------------------------------------------------------ test / replay backends
class ScriptedBackend:
    """Emits pre-written turns.  For tests only; traces are labelled backend=scripted_test."""
    deterministic = True

    def __init__(self, turns: list[ModelTurn | Exception]):
        self._turns = list(turns)
        self.name, self.checkpoint = "scripted_test", "scripted"
        self.seen_messages: list[list[dict]] = []

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        self.seen_messages.append(json.loads(json.dumps(messages)))
        if not self._turns:
            return ModelTurn("", [], "", finish_reason="script_exhausted")
        t = self._turns.pop(0)
        if isinstance(t, Exception):
            raise t
        return t


class ReplayBackend:
    """Re-emits the model turns recorded in a trace, in order."""
    deterministic = True

    def __init__(self, trace_events: list[dict]):
        self._turns = [e for e in trace_events if e["event"] == "model_turn"]
        header = next(e for e in trace_events if e["event"] == "episode_start")
        self.name, self.checkpoint = "replay", header["checkpoint"]
        self._i = 0

    def generate(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        if self._i >= len(self._turns):
            raise RuntimeError("replay exhausted: runtime requested more turns than were recorded")
        e = self._turns[self._i]
        self._i += 1
        calls = [ToolCall(**c) for c in e["tool_calls"]]
        return ModelTurn(e["text"], calls, e["raw_output"], e["usage"], e["latency_s"], e["cost_usd"],
                         e["finish_reason"])
