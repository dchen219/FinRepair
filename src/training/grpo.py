"""Online multi-turn GRPO on the agent's own sampled turns.

A batched sampler records the exact prompt ids and sampled ids of every turn.  Each rollout is graded after the episode ends; the reward is
1 if VERIFIED, else 0 (rewards.outcome), optionally plus weight x grounding (rewards.grounding).  Advantages are normalised within each group of
rollouts of one task.

Training sequences are single turns: (exact prompt ids the model saw, exact ids it sampled).  The chat template drops the empty think block of earlier
turns, so an episode is not one growing token sequence.  Only sampled tokens carry loss; prompts and tool outputs never do.

Objective of one iteration with N rollouts:  (1/N) sum_i A_i (1/T_i) sum_{t in generated tokens of i} log pi(t).  Each batch is used for one step, so the
policy ratio is 1 and the clipped GRPO surrogate has exactly this gradient.  Rollouts are drawn at T = 1 without truncation: the sampled distribution is the
differentiated one.  There is no KL penalty; a KL probe after every step stops the run if the policy moved too far.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import random
import re
import statistics
import threading
import time
from pathlib import Path

import rewards as RW
from agent import navigation as NV, rollout as R2
from agent.backends import ModelTurn, _to_hf_messages, parse_hermes_tool_calls
from agent.filing import restore
from evaluation import identities as ID, verdict as VD
from rewards import grounding as GD

from . import sft as TR

CT = NV


def rows(p) -> list[dict]:
    p = Path(p).expanduser()
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []


def seed_of(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:7], "big")


# ------------------------------------------------------------------ data
def training_tasks(tasks: list[dict], eligible_ids: set[str], evaluation_ciks: set[int]) -> list[dict]:
    """The eligible training tasks, each re-checked: a task of an evaluation company is refused whatever the list says."""
    by, out = {t["task_id"]: t for t in tasks}, []
    for i in sorted(eligible_ids):
        t = by[i]
        if t["cik"] in evaluation_ciks:
            raise ValueError(f"{i}: evaluation company")
        if t.get("split") != "train-candidate":
            raise ValueError(f"{i}: not a training task")
        out.append(t)
    return out


def packs(p) -> dict:
    """Identity packs by company (CIK as a string)."""
    return {k: ID.System(v) for k, v in json.loads(Path(p).expanduser().read_text(encoding="utf-8")).items()}


# ------------------------------------------------------------------ reward and advantage
def grade(t: dict, ep: dict, sysd: dict, cfg: dict | None = None) -> dict:
    """The assessment of an episode under the training grader (identity rules v1); with a grounding weight also the grounding score."""
    docs, msgs, sys_ = restore(t), NV.grader_messages(ep["messages"]), sysd[str(t["cik"])]
    a = VD.assess(t, msgs, ep["submission"], docs, sys_, ep["termination"], rules="v1")
    if cfg and cfg["reward"].get("grounding_weight"):
        a = {**a, "grounding": GD.grounding(t, msgs, ep["submission"], docs, sys_, a["verdict"], ep["termination"])}
    return a


def advantages(rs: list[float], eps: float) -> list[float]:
    m, s = statistics.fmean(rs), statistics.pstdev(rs)
    return [0.0] * len(rs) if s == 0 else [(r - m) / (s + eps) for r in rs]


# ------------------------------------------------------------------ sampler
def warp(logits, s: dict):
    """Temperature, top-k, top-p in the order of transformers.generate."""
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    if s["temperature"] != 1.0:
        logits = TemperatureLogitsWarper(s["temperature"])(None, logits)
    if s["top_k"]:
        logits = TopKLogitsWarper(s["top_k"])(None, logits)
    if s["top_p"] < 1.0:
        logits = TopPLogitsWarper(s["top_p"])(None, logits)
    return logits


def sample_batch(torch, m, reqs: list[dict], max_new: int, eos: set[int], pad: int, dev) -> list[dict]:
    """reqs: {ids, sampling (None = greedy), gen (torch.Generator)}.  Left-padded batch; every row has its own random stream, so a draw does not depend on its neighbours."""
    n, w = len(reqs), max(len(r["ids"]) for r in reqs)
    ids = torch.tensor([[pad] * (w - len(r["ids"])) + r["ids"] for r in reqs], device=dev)
    mask = torch.tensor([[0] * (w - len(r["ids"])) + [1] * len(r["ids"]) for r in reqs], device=dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out, live, cache = [{"ids": [], "logps": [], "finish": "length"} for _ in reqs], [True] * n, None
    m.eval()
    with torch.no_grad():
        for _ in range(max_new):
            o = m(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache, logits = o.past_key_values, o.logits[:, -1].float()
            nxt, lps = [], []
            for i, r in enumerate(reqs):
                row = logits[i:i + 1]
                if r["sampling"] is None:
                    lp = torch.log_softmax(row, -1)
                    k = row.argmax(-1, keepdim=True)
                else:
                    lp = torch.log_softmax(warp(row, r["sampling"]), -1)
                    k = torch.multinomial(lp.exp(), 1, generator=r["gen"])
                nxt.append(k)
                lps.append(lp.gather(-1, k))
            ids = torch.cat(nxt)
            for i, (k, lp) in enumerate(zip(ids[:, 0].tolist(), torch.cat(lps)[:, 0].tolist())):
                if live[i]:
                    out[i]["ids"].append(k)
                    out[i]["logps"].append(lp)
                    if k in eos:
                        live[i], out[i]["finish"] = False, "stop"
            if not any(live):
                break
            mask = torch.cat([mask, mask.new_ones(n, 1)], -1)
            pos = pos[:, -1:] + 1
    return out


class Engine:
    """Runs many episodes of the unchanged runtime at once: each episode has a thread; the calling thread serves all waiting turns as batches (the only one that touches the model)."""

    def __init__(self, torch, m, tok, cfg: dict, dev, eos: set[int], checkpoint: str):
        self.torch, self.m, self.tok, self.cfg, self.dev, self.eos, self.checkpoint = torch, m, tok, cfg, dev, eos, checkpoint
        self.tools = [{"type": "function", "function": t} for t in CT.SPECS]
        self.cv, self.waiting, self.running, self.failed = threading.Condition(), [], 0, None
        self.tok_lock = threading.Lock()

    def encode(self, messages, tools=None) -> list[int]:
        with self.tok_lock:
            s = self.tok.apply_chat_template(_to_hf_messages(messages), tools=self.tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            return self.tok.encode(s, add_special_tokens=False)

    def count(self, messages, tools) -> int:
        return len(self.encode(messages))

    def ask(self, req: dict) -> dict:
        with self.cv:
            self.waiting.append(req)
            self.cv.notify_all()
            while "out" not in req:
                self.cv.wait()
        if isinstance(req["out"], BaseException):
            raise RuntimeError(f"sampler failed: {req['out']}")
        return req["out"]

    def batches(self, reqs: list[dict]) -> list[list[dict]]:
        lim, new, out = self.cfg["limits"]["max_batch_padded_tokens"], self.cfg["harness"]["max_new_tokens"], []
        for r in sorted(reqs, key=lambda r: len(r["ids"])):                      # ascending: the newest row sets the padded width
            if out and (len(out[-1]) + 1) * (len(r["ids"]) + new) <= lim:
                out[-1].append(r)
            else:
                out.append([r])
        return out

    def run(self, jobs: list[dict]) -> list[dict]:
        """jobs: {task, meta, sampling, seed}.  Returns episodes in order, each with 'records' (prompt ids, sampled ids, log-probabilities per turn)."""
        res, errs = [None] * len(jobs), []

        def work(i, j):
            try:
                c = Client(self, j["sampling"], j["seed"])
                g = R2.Guard(c, self.count, self.cfg["harness"]["context_tokens"])
                res[i] = {**R2.rollout(j["task"], g, {**j["meta"], "sampling": j["sampling"], "seed": j["seed"]}, self.cfg["harness"]["max_steps"]), "records": c.records}
            except BaseException as e:  # noqa: BLE001 - reported by the calling thread
                errs.append(e)
            finally:
                with self.cv:
                    self.running -= 1
                    self.cv.notify_all()
        self.running = len(jobs)
        ths = [threading.Thread(target=work, args=(i, j), daemon=True) for i, j in enumerate(jobs)]
        for t in ths:
            t.start()
        while True:
            with self.cv:
                while self.running and len(self.waiting) < self.running:
                    self.cv.wait()
                if not self.running:
                    break
                reqs, self.waiting = self.waiting, []
            for b in self.batches(reqs):
                if self.failed is None:
                    try:
                        outs = sample_batch(self.torch, self.m, b, self.cfg["harness"]["max_new_tokens"], self.eos, self.tok.pad_token_id, self.dev)
                    except BaseException as e:  # noqa: BLE001 - released to the episodes, then raised below
                        self.failed = e
                if self.failed is not None:
                    outs = [self.failed] * len(b)
                with self.cv:
                    for r, o in zip(b, outs):
                        r["out"] = o
                    self.cv.notify_all()
        for t in ths:
            t.join()
        if self.failed is not None:
            raise self.failed
        if errs:
            raise errs[0]
        bad = [e["errors"] for e in res if e["termination"] == "backend_error" and not e["context_limit"]]
        if bad:
            raise RuntimeError(f"technical failure in a rollout: {bad[0]}")         # never turned into a reward
        return res


class Client:
    """The backend of one episode (interface of finrepair.agent.backends); parsing as in TransformersBackend."""
    name, deterministic = "grpo-batched", False

    def __init__(self, engine: Engine, sampling: dict | None, seed: int):
        self.e, self.sampling, self.checkpoint, self.records = engine, sampling, engine.checkpoint, []
        self.gen = engine.torch.Generator(device=engine.dev).manual_seed(seed)

    def generate(self, messages, tools) -> ModelTurn:
        t0, ids = time.perf_counter(), self.e.encode(messages)
        o = self.e.ask({"ids": ids, "sampling": self.sampling, "gen": self.gen})
        self.records.append({"prompt_ids": ids, "ids": o["ids"], "logps": o["logps"]})
        with self.e.tok_lock:
            raw = self.e.tok.decode(o["ids"], skip_special_tokens=True)
        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        visible, calls = parse_hermes_tool_calls(text, f"t{len(self.records)}")
        return ModelTurn(visible, calls, raw, {"prompt_tokens": len(ids), "completion_tokens": len(o["ids"])}, time.perf_counter() - t0, 0.0, o["finish"])


# ------------------------------------------------------------------ policy-gradient update
def example(rec: dict) -> dict:
    """Labels only on the sampled tokens of the turn."""
    return {"input_ids": rec["prompt_ids"] + rec["ids"], "labels": [TR.IGNORE] * len(rec["prompt_ids"]) + rec["ids"]}


def accumulate(torch, m, batch: list[dict], dev) -> dict:
    """batch: {records, advantage} for every rollout of the iteration.  Adds the gradient of minus the objective; rollouts with advantage 0 contribute none and are skipped."""
    n, loss, gaps, toks, seqs, total = len(batch), 0.0, [], 0, 0, 0
    m.train()
    for r in batch:
        t = sum(len(x["ids"]) for x in r["records"])
        if r["advantage"] == 0 or t == 0:
            continue
        for x in r["records"]:
            k = len(x["ids"])
            ce = TR.masked_loss(torch, m, example(x), dev)                          # mean of -log pi over the k sampled tokens
            part = ce * (r["advantage"] * k / (t * n))
            if not torch.isfinite(part):
                raise FloatingPointError("non-finite loss")
            part.backward()
            x["new_ce"] = float(ce.detach())
            loss += float(part.detach())
            gaps.append((abs(x["new_ce"] + sum(x["logps"]) / k), k))
            toks, seqs, total = toks + k, seqs + 1, total + len(x["prompt_ids"]) + k
    return {"loss": loss, "trained_tokens": toks, "trained_sequences": seqs, "processed_tokens": total, "logprob_gap": sum(g * k for g, k in gaps) / toks if toks else None}


def probe_turns(batch: list[dict], per: int, seed: int) -> tuple[list[dict], dict]:
    """Stratified sample of all distinct generated turns (advantage 0 included): early / middle / late in the episode x shorter / longer half by generated tokens.
    A sampled token weighs (tokens in its stratum) / (sampled tokens in its stratum), so weighted statistics estimate those of all distinct turns."""
    pos, seen = {"early": [], "middle": [], "late": []}, set()
    for r in batch:
        n = len(r["records"])
        for i, x in enumerate(r["records"]):
            key = (tuple(x["prompt_ids"]), tuple(x["ids"]))
            if x["ids"] and key not in seen:
                seen.add(key)
                pos["early" if n == 1 or 3 * i < n - 1 else "late" if 3 * i > 2 * (n - 1) else "middle"].append(x)
    rg, out, strata = random.Random(seed), [], {}
    for p, xs in pos.items():
        xs, h = sorted(xs, key=lambda x: len(x["ids"])), (len(xs) + 1) // 2
        for name, part in ((f"{p}_short", xs[:h]), (f"{p}_long", xs[h:])):
            pick = rg.sample(part, min(per, len(part)))
            a, b = sum(len(x["ids"]) for x in part), sum(len(x["ids"]) for x in pick)
            out += [{"record": x, "weight": a / b} for x in pick]
            strata[name] = {"turns": len(pick), "turns_total": len(part), "tokens": b, "tokens_total": a}
    return out, {**{k: sum(s[k] for s in strata.values()) for k in ("turns", "turns_total", "tokens", "tokens_total")}, "strata": strata}


def turn_logprobs(torch, m, rec: dict, dev):
    """Log-probabilities over the whole vocabulary at every sampled token of a turn (the forward of masked_loss)."""
    base, k = m.get_base_model() if hasattr(m, "get_base_model") else m, len(rec["prompt_ids"])
    with torch.no_grad():
        h = base.model(input_ids=torch.tensor([rec["prompt_ids"] + rec["ids"]], device=dev), use_cache=False).last_hidden_state[0, k - 1:-1]
        return torch.log_softmax(base.lm_head(h).float(), -1)


def kl_stats(kls: list[list[float]], weights: list[float]) -> dict:
    """kls: KL(before || after) per token of each sampled turn, in nats.  Weighted mean and upper tail; the maxima are over the sample."""
    if not all(math.isfinite(v) for ks in kls for v in ks):
        raise FloatingPointError("non-finite post-update KL")
    v = sorted((x, w) for ks, w in zip(kls, weights) for x in ks)
    total = sum(w for _, w in v)

    def q(p):
        c = 0.0
        for x, w in v:
            c += w
            if c >= p * total:
                return x
        return v[-1][0]
    return {"mean": sum(x * w for x, w in v) / total, "p95": q(.95), "p99": q(.99), "max_token": v[-1][0], "max_turn_mean": max(statistics.fmean(ks) for ks in kls)}


def kl_stop(row: dict, limits: dict) -> str | None:
    """The stop rule on the representative mean, and a separate one for a single extreme token.  The shortest-turn estimate stops nothing."""
    if not row["kl_probe"]["mean"] <= limits["max_post_update_kl"]:
        return "policy moved too far in one step"
    if not row["kl_probe"]["max_token"] <= limits["max_post_update_token_kl"]:
        return "extreme single-token KL in one step"
    return None


def update(torch, m, opt, batch: list[dict], cfg: dict, dev, iteration: int = 0) -> dict | None:
    """One optimizer step, or None (and no step) if every group had equal rewards."""
    if all(r["advantage"] == 0 for r in batch):
        return None
    lp = [p for _, p in TR.lora_named(m)]
    opt.zero_grad(set_to_none=True)
    s = accumulate(torch, m, batch, dev)
    if s["logprob_gap"] > cfg["limits"]["max_mean_logprob_gap"]:
        raise RuntimeError(f"sampled and recomputed log-probabilities differ by {s['logprob_gap']:.3f} per token: the trained tokens are not the sampled ones")
    if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in lp):
        raise FloatingPointError("missing or non-finite gradient")
    s["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(lp, cfg["grpo"]["grad_clip"]))
    t0 = time.time()
    sample, cover = probe_turns(batch, cfg["kl_probe"]["turns_per_stratum"], seed_of(cfg["grpo"]["seed"], "kl", iteration))
    old, probe_s = [turn_logprobs(torch, m, x["record"], dev).cpu() for x in sample], time.time() - t0
    opt.step()
    opt.zero_grad(set_to_none=True)
    t0, kls = time.time(), []
    for x, a in zip(sample, old):
        a, b = a.to(dev), turn_logprobs(torch, m, x["record"], dev)
        kls.append((a.exp() * (a - b)).sum(-1).clamp(min=0).tolist())
    s["kl_probe"] = {**kl_stats(kls, [x["weight"] for x in sample]), **cover, "probe_s": round(probe_s + time.time() - t0, 1)}
    probe = sorted((x for r in batch if r["advantage"] for x in r["records"] if "new_ce" in x), key=lambda x: len(x["prompt_ids"]))[:4]
    with torch.no_grad():
        d = [(float(TR.masked_loss(torch, m, example(x), dev)) - x["new_ce"], len(x["ids"])) for x in probe]
    s["post_update_kl"] = sum(a * k for a, k in d) / sum(k for _, k in d)           # sampled estimate on the four shortest trained turns; kept for comparison only
    return s


# ------------------------------------------------------------------ scheduler
def choose(ids: list[str], history: dict[str, list[float]], iteration: int, cfg: dict) -> list[str]:
    """First every task once (seeded order), then revisits that favour tasks with mixed outcomes.  Uses training outcomes only; a function of the log, so a resume is exact.
    A fixed schedule (cfg["grpo"]["schedule"], one list of task ids per iteration) overrides this rule for the iterations it covers."""
    g, k = cfg["grpo"], cfg["grpo"]["tasks_per_iteration"]
    if iteration <= len(g.get("schedule") or []):
        return list(g["schedule"][iteration - 1])
    first = list(ids)
    random.Random(g["seed"]).shuffle(first)
    out, w = [i for i in first if i not in history][:k], g["revisit_weights"]
    rg, pool = random.Random(seed_of(g["seed"], iteration)), [i for i in first if i in history and i not in out]
    weight = lambda i: w["mixed"] if len(set(history[i])) > 1 else w["all_pass"] if min(history[i]) > 0 else w["all_fail"]  # noqa: E731
    while len(out) < k and pool:
        x = rg.choices(pool, [weight(i) for i in pool])[0]
        pool.remove(x)
        out.append(x)
    return out


def effective(log: list[dict]) -> list[dict]:
    """Iterations that count: a resume marker drops the iterations after its checkpoint."""
    out = []
    for r in log:
        out = [x for x in out if x["iteration"] <= r["resume_after"]] if "resume_after" in r else [*out, r]
    return out


def history_of(log: list[dict]) -> dict[str, list[float]]:
    """Per task, the outcomes (1 if VERIFIED, else 0) of its last group: the scheduler never sees the grounding score."""
    return {g["task_id"]: [1.0 if v == "VERIFIED" else 0.0 for v in g["verdicts"]] for r in log for g in r["groups"]}


def grounding_stats(groups: list[dict]) -> dict:
    if not groups or "grounding" not in groups[0]:
        return {}
    gs = [x for g in groups for x in g["grounding"]]
    return {"grounding_mean": sum(gs) / len(gs), "outcome_informative_groups": sum(len(set(g["outcomes"])) > 1 for g in groups)}


def measures(eps: list[dict]) -> dict:
    """eps: {termination, context_limit, assessment}."""
    n, a = len(eps), [e["assessment"] for e in eps]
    calls = sum(x["tools"]["calls"] for x in a)
    return {"episodes": n, "verified": sum(x["verdict"] == "VERIFIED" for x in a) / n, "answer_correct": sum(x["outcome"]["state"] == "correct" for x in a) / n,
            "submitted": sum(e["termination"] == "submitted" for e in eps) / n, "context_limit": sum(e["context_limit"] for e in eps) / n, "step_limit": sum(e["termination"] == "max_steps" for e in eps) / n,
            "tool_calls": calls, "tool_errors": sum(len(x["tools"]["errors"]) for x in a), "tool_error_rate": sum(len(x["tools"]["errors"]) for x in a) / max(calls, 1)}


def iterate(torch, m, opt, engine: Engine, tasks: list[dict], sysd: dict, log: list[dict], cfg: dict, dev, grader=None) -> tuple[dict, list[dict]]:
    """One online iteration: choose tasks, roll out the current policy, grade, take one policy-gradient step.  Returns the log row and the episodes.
    grader(task, episode, packs) -> assessment; the default adds the grounding score when the config gives it a weight."""
    grader = grader or functools.partial(grade, cfg=cfg)
    g, it, by = cfg["grpo"], (log[-1]["iteration"] + 1 if log else 1), {t["task_id"]: t for t in tasks}
    t0, ids = time.time(), choose([t["task_id"] for t in tasks], history_of(log), it, cfg)
    s = g["sampling"]
    if (s["temperature"], s["top_p"], s["top_k"]) != (1.0, 1.0, 0):
        raise ValueError("training rollouts must be drawn from the untruncated policy at temperature 1")
    eps = engine.run([{"task": by[i], "sampling": s, "seed": seed_of(g["seed"], it, i, k), "meta": {"arm": "GRPO", "rollout": k, "iteration": it}} for i in ids for k in range(g["rollouts_per_task"])])
    t1, groups = time.time(), []
    for i in ids:
        es = [e for e in eps if e["task_id"] == i]
        for e in es:
            e["assessment"] = grader(by[i], e, sysd)
            e["reward"] = RW.reward(e["assessment"], cfg)
        for e, a in zip(es, advantages([e["reward"] for e in es], g["advantage_eps"])):
            e["advantage"] = a
        groups.append({"task_id": i, "rewards": [e["reward"] for e in es], "verdicts": [e["assessment"]["verdict"] for e in es],
                       "unique_rollouts": len({json.dumps([x["ids"] for x in e["records"]]) for e in es}), "context_limit": sum(e["context_limit"] for e in es),
                       **({"outcomes": [RW.outcome(x["assessment"]["verdict"], cfg) for x in es], "grounding": [round(x["assessment"]["grounding"]["g"], 4) for x in es]} if "grounding" in es[0]["assessment"] else {})})
    u, rs = update(torch, m, opt, eps, cfg, dev, it), [e["reward"] for e in eps]
    row = {"iteration": it, "update": sum(bool(x["updated"]) for x in log) + (u is not None), "updated": u is not None, "groups": groups, "reward_mean": statistics.fmean(rs), "reward_variance": statistics.pvariance(rs),
           "within_group_variance": statistics.fmean(statistics.pvariance(x["rewards"]) for x in groups), "informative_groups": sum(len(set(x["rewards"])) > 1 for x in groups),
           "unique_rollout_share": sum(x["unique_rollouts"] for x in groups) / len(eps), "context_limit_rollouts": sum(x["context_limit"] for x in groups),
           "generated_tokens": sum(e["completion_tokens"] for e in eps), **measures(eps), **grounding_stats(groups), **(u or {}), "rollout_s": round(t1 - t0, 1), "update_s": round(time.time() - t1, 1)}
    return row, eps
