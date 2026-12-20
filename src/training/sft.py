"""LoRA SFT with assistant-token loss.  CPU-tested with a tiny random Qwen3 (tests/test_training.py).

  load_examples     schema checks; an example from an evaluation company is refused
  encode            masks.tokenize: prompt (including earlier assistant turns) carries no loss; refuses, never truncates
  order             per-seed permutation per epoch; steps of grad_accum examples
  masked_loss       mean cross entropy over supervised tokens; logits only at supervised positions
  train             AdamW, constant schedule, clipping, NaN/Inf stop, atomic checkpoints with a sha256 manifest, exact resume

The reported SFT adapter was trained with this step under strict deterministic kernels (configs/sft.json); that harness is not included.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
from pathlib import Path

from . import masks as MK

from .masks import IGNORE, DataError  # noqa: F401


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, ensure_ascii=False).encode()


def rows(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


ROLES = {"system", "user", "assistant", "tool"}


def cik_of(task_id: str) -> int:
    return int(task_id.split(":")[2])


def check_example(r: dict) -> None:
    if not isinstance(r.get("task_id"), str) or len(r["task_id"].split(":")) < 4:
        raise DataError(f"bad task_id: {r.get('task_id')!r}")
    pm = r.get("prompt_messages")
    if not isinstance(pm, list) or len(pm) < 2 or pm[0].get("role") != "system" or pm[1].get("role") != "user":
        raise DataError(f"{r['task_id']}: prompt must start with the system and user messages")
    if any(m.get("role") not in ROLES for m in pm):
        raise DataError(f"{r['task_id']}: unknown role in the prompt")
    if pm[-1]["role"] not in ("user", "tool"):
        raise DataError(f"{r['task_id']}: the prompt must end before an assistant turn")
    c = r.get("completion")
    if not isinstance(c, str) or "<tool_call>" not in c:
        raise DataError(f"{r['task_id']}: the completion must be one executed tool-call turn")


def load_examples(path, evaluation_ciks: set[int], train_ciks: set[int] | None = None) -> list[dict]:
    out = rows(path)
    for r in out:
        check_example(r)
        c = cik_of(r["task_id"])
        if c in evaluation_ciks:
            raise DataError(f"{r['task_id']}: evaluation company {c}")
        if train_ciks is not None and c not in train_ciks:
            raise DataError(f"{r['task_id']}: company {c} is not a training company")
    return out


def encoder(tok):
    """(render, encode_with_offsets, eos) for masks.tokenize, with the navigation prompt's tool specs."""
    from agent.backends import _to_hf_messages
    from agent.navigation import SPECS
    tools = [{"type": "function", "function": t} for t in SPECS]

    def render(m):
        return tok.apply_chat_template(_to_hf_messages(m), tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)

    def enc(s):
        e = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        return e["input_ids"], [tuple(x) for x in e["offset_mapping"]]
    return render, enc, tok.encode("<|im_end|>\n", add_special_tokens=False)


def encode(r: dict, render, enc, eos, max_len: int, mode: str) -> dict:
    try:
        t = MK.tokenize(r, render, enc, eos, max_len, mode)
    except Exception as e:                                                       # never truncate
        raise DataError(str(e)) from e
    lab = t["labels"]
    first = next((i for i, x in enumerate(lab) if x != IGNORE), None)
    if first is None:
        raise DataError(f"{r['task_id']}: no supervised token")
    p_len = len(enc(render(r["prompt_messages"]))[0])
    if any(x != IGNORE for x in lab[:p_len]):
        raise DataError(f"{r['task_id']}: a prompt token carries loss")
    if mode == "full" and t["input_ids"][p_len:] != lab[p_len:]:
        raise DataError(f"{r['task_id']}: completion labels differ from the completion tokens")
    return {**t, "task_id": r["task_id"], "prompt_tokens": p_len, "supervised": sum(x != IGNORE for x in lab)}


def arm_examples(arm: str, m2: list[dict], m3: list[dict], m4: list[dict]) -> tuple[list[dict], str]:
    """(examples, label mode) of the four SFT arms.  M1 format-only and M2 full train on the same turns; M3 and M4 add repair turns.  M3 and M4 append their rows after the same M2 rows, so they have the same length and positions."""
    if len(m3) != len(m4) or [x["completion"] for x in m3] != [x["completion"] for x in m4] or [x["task_id"] for x in m3] != [x["task_id"] for x in m4]:
        raise DataError("M3 and M4 are not matched turn by turn")
    return {"M1": (m2, "format-only"), "M2": (m2, "full"), "M3": (m2 + m3, "full"), "M4": (m2 + m4, "full")}[arm]


def order(n: int, seed: int, accum: int, epochs: int) -> list[list[int]]:
    """Steps of example indices: each epoch one permutation (seeded per epoch), cut into groups of accum; a last short group is kept."""
    steps = []
    for ep in range(epochs):
        idx = list(range(n))
        random.Random(seed * 1000 + ep).shuffle(idx)
        steps += [idx[i:i + accum] for i in range(0, n, accum)]
    return steps


def data_hash(exs: list[dict], mode: str) -> str:
    return sha(canon([[x["task_id"], x["prompt_messages"], x["completion"]] for x in exs] + [mode]))


def lora_named(m):
    return sorted(((n, p) for n, p in m.named_parameters() if p.requires_grad), key=lambda x: x[0])


def masked_loss(torch, m, ex: dict, dev):
    """Mean cross entropy over the supervised tokens; logits only where the next label is supervised."""
    base = m.get_base_model() if hasattr(m, "get_base_model") else m
    ids = torch.tensor([ex["input_ids"]], device=dev)
    lab = torch.tensor(ex["labels"], device=dev)
    h = base.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
    keep = lab[1:] != IGNORE
    logits = base.lm_head(h[keep]).float()
    return torch.nn.functional.cross_entropy(logits, lab[1:][keep])


def rng_state(torch) -> dict:
    s = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng(torch, s: dict) -> None:
    random.setstate(s["python"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(torch, out: Path, step: int, m, opt, sched, meta: dict) -> Path:
    final = out / f"step_{step:06d}"
    tmp = out / f".tmp_step_{step:06d}"
    if final.exists():
        raise FileExistsError(final)
    tmp.mkdir(parents=True)
    blobs = {"lora.pt": {n: p.detach().cpu().clone() for n, p in lora_named(m)}, "optimizer.pt": opt.state_dict(), "scheduler.pt": sched.state_dict(), "rng.pt": rng_state(torch)}
    for name, obj in blobs.items():
        buf = io.BytesIO()
        torch.save(obj, buf)
        (tmp / name).write_bytes(buf.getvalue())
    (tmp / "meta.json").write_text(json.dumps({**meta, "step": step}, indent=1, sort_keys=True), encoding="utf-8")
    man = {p.name: sha(p.read_bytes()) for p in sorted(tmp.iterdir())}
    (tmp / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, final)                                                       # atomic on the same file system
    return final


def latest_checkpoint(out: Path) -> Path | None:
    cs = sorted(p for p in out.glob("step_*") if (p / "MANIFEST.json").exists())
    return cs[-1] if cs else None


def load_checkpoint(torch, ck: Path, m, opt, sched, meta: dict) -> int:
    man = json.loads((ck / "MANIFEST.json").read_text(encoding="utf-8"))
    got = {p.name: sha(p.read_bytes()) for p in sorted(ck.iterdir()) if p.name != "MANIFEST.json"}
    if got != man:
        raise DataError(f"{ck.name}: checkpoint files differ from their manifest")
    mt = json.loads((ck / "meta.json").read_text(encoding="utf-8"))
    for k in ("config_sha256", "data_sha256", "seed", "arm"):
        if mt.get(k) != meta.get(k):
            raise DataError(f"{ck.name}: {k} differs from this run")
    lp = torch.load(io.BytesIO((ck / "lora.pt").read_bytes()), weights_only=True)
    named = dict(lora_named(m))
    if sorted(lp) != sorted(named):
        raise DataError("checkpoint LoRA tensors do not match the model")
    with torch.no_grad():
        for n, p in named.items():
            p.copy_(lp[n])
    opt.load_state_dict(torch.load(io.BytesIO((ck / "optimizer.pt").read_bytes())))
    sched.load_state_dict(torch.load(io.BytesIO((ck / "scheduler.pt").read_bytes())))
    set_rng(torch, torch.load(io.BytesIO((ck / "rng.pt").read_bytes()), weights_only=False))
    return mt["step"]


def train(torch, m, exs: list[dict], cfg: dict, out: Path, meta: dict, dev="cpu", stop_after: int | None = None, every: int | None = None) -> dict:
    """exs: encoded examples.  Resumes from the latest complete checkpoint in out.  Returns a log."""
    lp = [p for _, p in lora_named(m)]
    oc = cfg["optimizer"]
    opt = torch.optim.AdamW(lp, lr=oc["lr"], betas=tuple(oc["betas"]), eps=oc["eps"], weight_decay=oc["weight_decay"], foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)               # constant, as registered
    steps = order(len(exs), meta["seed"], cfg["batch"]["grad_accum"], cfg["epochs"])
    meta = {**meta, "order_sha256": sha(canon(steps)), "steps_total": len(steps)}
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    ck = latest_checkpoint(out)
    if ck is not None:
        start = load_checkpoint(torch, ck, m, opt, sched, meta)
    else:
        random.seed(meta["seed"])
        torch.manual_seed(meta["seed"])
    every = every or cfg["checkpoint"]["every_steps"]
    log = []
    m.train()
    for s in range(start, len(steps)):
        opt.zero_grad(set_to_none=True)
        losses = []
        for i in steps[s]:
            loss = masked_loss(torch, m, exs[i], dev)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {s + 1}: non-finite loss")
            (loss / len(steps[s])).backward()
            losses.append(float(loss.detach()))
        if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in lp):
            raise FloatingPointError(f"step {s + 1}: missing or non-finite gradient")
        gn = float(torch.nn.utils.clip_grad_norm_(lp, oc["grad_clip"]))
        opt.step()
        sched.step()
        log.append({"step": s + 1, "loss": sum(losses) / len(losses), "grad_norm": gn, "examples": len(steps[s]),
                    "supervised_tokens": sum(exs[i]["supervised"] for i in steps[s]), "tokens": sum(len(exs[i]["input_ids"]) for i in steps[s])})
        if (s + 1) % every == 0 or s + 1 == len(steps):
            save_checkpoint(torch, out, s + 1, m, opt, sched, meta)
        if stop_after is not None and s + 1 >= stop_after:
            break
    return {"log": log, "last_step": log[-1]["step"] if log else start, "meta": meta}


def peft_import():
    import peft
    return peft
