"""The GRPO training loop: model loading, LoRA wrapping, checkpoints with exact resume, and a command line.

  python -m training.grpo_loop CONFIG --tasks TASKS.jsonl --packs PACKS.json --eligible IDS.json --exclude-ciks CIKS.json --init-adapter DIR --out DIR

Adapted from the training driver used for runs R1 and R2.  The parts that only applied to the original server (GPU authorization records, GPU UUID
checks, a GPU-hour ledger on disk) are left out; the loop, the checkpoint rule, the KL stop and the resume rule are the same.  The loop is tested on CPU with
a tiny random model (tests/test_training.py).  The model-loading path needs Qwen3-8B, a GPU and the training data, none of which is part of this
repository, and was not re-run after this code was curated.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path

from . import grpo as G


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def append(p: Path, *recs) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        f.flush()
        os.fsync(f.fileno())


class Budget:
    """Wall-clock budget of one session; over(need_s) is true if need_s more seconds would exceed it."""

    def __init__(self, hours: float | None):
        self.cap, self.t0 = None if hours is None else hours * 3600, time.time()

    def over(self, need_s: float) -> bool:
        return self.cap is not None and time.time() - self.t0 + need_s > self.cap

    def beat(self) -> None:
        pass


# ------------------------------------------------------------------ model
def adapter(torch, ck: Path) -> dict:
    """LoRA tensors of a checkpoint directory (lora.pt), after its MANIFEST.json was verified."""
    if sha(ck / "lora.pt") != json.loads((ck / "MANIFEST.json").read_text(encoding="utf-8"))["lora.pt"]:
        raise SystemExit(f"STOP: {ck}/lora.pt differs from its manifest")
    return torch.load(io.BytesIO((ck / "lora.pt").read_bytes()), map_location="cpu", weights_only=True)


def put_adapter(torch, m, tensors: dict) -> None:
    named = dict(G.TR.lora_named(m))
    if sorted(named) != sorted(tensors):
        raise SystemExit("STOP: the adapter tensors do not match the model")
    with torch.no_grad():
        for n, p in named.items():
            if p.shape != tensors[n].shape:
                raise SystemExit(f"STOP: shape of {n}")
            p.copy_(tensors[n])


def wrap(m, lc: dict):
    """Frozen base, gradient checkpointing, LoRA on the projections named in lc."""
    peft = G.TR.peft_import()
    for p in m.parameters():
        p.requires_grad_(False)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    return peft.get_peft_model(m, peft.LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias=lc["bias"], target_modules=lc["target_modules"], task_type="CAUSAL_LM"))


def load(cfg: dict, init_adapter: Path):
    """Base model (a local NF4 checkpoint directory, or the hub id and revision with 4-bit quantization), LoRA, and the initial adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    b = cfg["base_model"]
    path = os.environ.get("FINREPAIR_BASE_MODEL")
    torch.cuda.set_per_process_memory_fraction(cfg["limits"]["cuda_memory_fraction"])
    if path:
        tok, m = AutoTokenizer.from_pretrained(path), AutoModelForCausalLM.from_pretrained(path, device_map="cuda:0")
    else:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        tok = AutoTokenizer.from_pretrained(b["id"], revision=b["revision"])
        m = AutoModelForCausalLM.from_pretrained(b["id"], revision=b["revision"], quantization_config=q, device_map="cuda:0")
    m = wrap(m, cfg["lora"])
    put_adapter(torch, m, adapter(torch, init_adapter))
    eos = m.get_base_model().generation_config.eos_token_id
    return torch, m, G.Engine(torch, m, tok, cfg, "cuda:0", set(eos if isinstance(eos, list) else [eos]), f"{init_adapter.name}/GRPO")


def optimizer(torch, m, cfg: dict):
    g = cfg["grpo"]
    o = torch.optim.AdamW([p for _, p in G.TR.lora_named(m)], lr=g["lr"], betas=tuple(g["betas"]), eps=g["adam_eps"], weight_decay=g["weight_decay"], foreach=False)
    return o, torch.optim.lr_scheduler.LambdaLR(o, lambda s: 1.0)


def meta(cfg: dict, data_sha256: str) -> dict:
    """Identity of a run; a checkpoint is resumed only into the same config, data, seed and arm."""
    return {"experiment": cfg["experiment"], "arm": "GRPO", "seed": cfg["grpo"]["seed"], "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), "data_sha256": data_sha256}


# ------------------------------------------------------------------ the loop
def train(loaded, cfg: dict, tasks: list[dict], sysd: dict, out: Path, max_updates: int, max_iterations: int, data_sha256: str = "", clock=None, dev="cuda:0", grader=None) -> str:
    """Iterations until max_updates optimizer steps, max_iterations, the budget or the KL stop.  Resumes from the latest checkpoint in out:
    iterations logged after that checkpoint are marked void ({"resume_after": step}), so the resumed run equals an uninterrupted one."""
    torch, m, engine = loaded
    clock = clock or Budget(None)
    mt = meta(cfg, data_sha256)
    opt, sched = optimizer(torch, m, cfg)
    path, ck = out / "train_log.jsonl", G.TR.latest_checkpoint(out)
    start = G.TR.load_checkpoint(torch, ck, m, opt, sched, mt) if ck else 0
    if G.effective(G.rows(path))[start:]:                                          # iterations after the checkpoint are not part of the resumed policy
        append(path, {"resume_after": start})
    log, longest = G.effective(G.rows(path)), 0.0
    end, saved = "max iterations", start

    def save():
        nonlocal saved
        if log and log[-1]["iteration"] != saved:
            G.TR.save_checkpoint(torch, out, log[-1]["iteration"], m, opt, sched, {**mt, "updates": log[-1]["update"]})
            saved = log[-1]["iteration"]
    while len(log) < max_iterations:
        if log and log[-1]["update"] >= max_updates:
            end = "complete"
            break
        if clock.over(1.2 * longest):
            end = "time budget"
            break
        t0 = time.time()
        row, eps = G.iterate(torch, m, opt, engine, tasks, sysd, log, cfg, dev, grader)
        if row["updated"]:
            sched.step()
        longest = max(longest, time.time() - t0)
        if torch.cuda.is_available():
            row["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        append(out / "rollouts.jsonl", *({**{k: v for k, v in e.items() if k != "records"}, "sampled_ids": [x["ids"] for x in e["records"]]} for e in eps))
        append(path, row)
        log.append(row)
        clock.beat()
        print(json.dumps({k: row.get(k) for k in ("iteration", "update", "updated", "reward_mean", "informative_groups", "loss", "grad_norm", "logprob_gap", "post_update_kl", "unique_rollout_share", "context_limit_rollouts", "rollout_s", "update_s")}
                         | {f"kl_{k}": v for k, v in row.get("kl_probe", {}).items() if k != "strata"}), flush=True)
        stop = G.kl_stop(row, cfg["limits"]) if row["updated"] else None
        if stop:
            save()
            end = stop
            break
        if row["updated"] and row["update"] % cfg["grpo"]["checkpoint_every_updates"] == 0:
            save()
    else:
        if log and log[-1]["update"] >= max_updates:
            end = "complete"
    save()
    append(out / "sessions.jsonl", {"end": end, "iterations": len(log), "updates": log[-1]["update"] if log else 0})
    return end


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("config", type=Path)
    a.add_argument("--tasks", type=Path, required=True, help="JSONL of training tasks (the format of examples/synthetic_tasks.json)")
    a.add_argument("--packs", type=Path, required=True, help="identity packs by CIK")
    a.add_argument("--eligible", type=Path, required=True, help='{"tasks": [{"task_id": ...}]}: the training task list')
    a.add_argument("--exclude-ciks", type=Path, required=True, help="JSON list of evaluation-company CIKs that must never be trained on")
    a.add_argument("--init-adapter", type=Path, required=True, help="SFT checkpoint directory with lora.pt and MANIFEST.json")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--hours", type=float, default=None)
    x = a.parse_args()
    cfg = json.loads(x.config.read_text(encoding="utf-8"))
    ids = {t["task_id"] for t in json.loads(x.eligible.read_text(encoding="utf-8"))["tasks"]}
    tasks = G.training_tasks(G.rows(x.tasks), ids, set(json.loads(x.exclude_ciks.read_text(encoding="utf-8"))))
    g = cfg["grpo"]
    end = train(load(cfg, x.init_adapter), cfg, tasks, G.packs(x.packs), x.out, g["max_updates"], g["max_iterations"], sha(x.tasks), Budget(x.hours))
    print("END:", end)
    return 0 if end in ("complete", "max iterations") else 11


if __name__ == "__main__":
    raise SystemExit(main())
