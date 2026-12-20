"""CPU checks of SFT and GRPO: masking, loss, gradient, update, KL probe, scheduler, rollouts through the real tools and grader, the whole loop and exact resume.

A tiny random Qwen3 with LoRA and a toy tokenizer (tests/toy_tokenizer.py) stand in for Qwen3-8B; nothing is downloaded.  Ported from the project's GRPO tests.
"""
import copy
import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
torch.set_num_threads(2)

from evaluation import identities as ID, replay as RP  # noqa: E402
from training import grpo as G, grpo_loop as L, masks as MK, sft as TR  # noqa: E402

IGN = MK.IGNORE
CFG = json.loads((__import__("conftest").ROOT / "configs/grpo_outcome.json").read_text(encoding="utf-8"))
LORA = CFG["lora"]
S1 = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}


def tiny(vocab=512):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(7)
    m = L.wrap(Qwen3ForCausalLM(Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                            tie_word_embeddings=False, max_position_embeddings=32768)), LORA)
    with torch.no_grad():                                                          # a non-zero adapter, so that every LoRA tensor gets a gradient
        for _, p in TR.lora_named(m):
            p.copy_(torch.randn_like(p) * 0.05)
    return m


@pytest.fixture(scope="module")
def data(synthetic):
    tasks = [t for t in synthetic["tasks"] if t["reference"]["navigation_replay"] == "VERIFIED"]
    return tasks, {"1": ID.System(synthetic["packs"]["1"])}


def reqs(lens, sampling=S1, seed=5):
    rg = random.Random(1)
    return [{"ids": [rg.randrange(512) for _ in range(n)], "sampling": sampling, "gen": torch.Generator().manual_seed(seed + i)} for i, n in enumerate(lens)]


def batch(m, advs=(1.5, -0.5, 0.0)):
    q = reqs([9, 23, 14, 30, 11, 17])
    o = G.sample_batch(torch, m, q, 8, {3}, 0, "cpu")
    rec = [{"prompt_ids": a["ids"], "ids": b["ids"], "logps": b["logps"]} for a, b in zip(q, o)]
    return [{"advantage": a, "records": rec[2 * i:2 * i + 2]} for i, a in enumerate(advs)]


def optimizer(m):
    return L.optimizer(torch, m, CFG)


# ------------------------------------------------------------------ SFT: assistant-token masking, loss, resume
def sft_examples(data):
    tasks, sysd = data
    out = []
    for t in tasks[:2]:
        r = RP.verify(t, t["reference"]["raw_outputs"], sysd["1"])
        out += list(MK.turn_examples({"task_id": t["task_id"], "messages": r["messages"], "raw_outputs": t["reference"]["raw_outputs"]}))
    return out


def test_prompt_tokens_never_carry_loss_and_format_only_hides_values(data, tok):
    render, enc, eos = TR.encoder(tok)
    exs = sft_examples(data)
    for r in exs:
        TR.check_example(r)
        full, fmt = TR.encode(r, render, enc, eos, 32768, "full"), TR.encode(r, render, enc, eos, 32768, "format-only")
        p = full["prompt_tokens"]
        assert full["input_ids"] == fmt["input_ids"] and set(full["labels"][:p]) == set(fmt["labels"][:p]) == {IGN}
        assert full["labels"][p:] == full["input_ids"][p:] and 0 < fmt["supervised"] < full["supervised"]
        assert tok.decode([i for i, y in zip(full["input_ids"], full["labels"]) if y != IGN][:-len(eos)]) == r["completion"]
        hidden = tok.decode([i for i, y in zip(fmt["input_ids"][p:], fmt["labels"][p:]) if y == IGN])
        assert '"name"' not in hidden and "<tool_call>" not in hidden          # structure is supervised, argument values are not
    with pytest.raises(MK.DataError):
        TR.encode(exs[0], render, enc, eos, 50, "full")                         # never truncated


def test_examples_of_an_evaluation_company_are_refused(tmp_path, data):
    p = tmp_path / "x.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in sft_examples(data)), encoding="utf-8")
    assert len(TR.load_examples(p, {2})) > 0
    with pytest.raises(MK.DataError, match="evaluation company"):
        TR.load_examples(p, {1})


def test_masked_loss_is_the_cross_entropy_of_supervised_tokens():
    m = tiny()
    ex = {"input_ids": [5, 6, 7, 8, 9], "labels": [IGN, IGN, IGN, 8, 9]}
    logits = m(input_ids=torch.tensor([ex["input_ids"]])).logits[0].float()
    want = -torch.log_softmax(logits, -1)[[2, 3], [8, 9]].mean()
    assert float(TR.masked_loss(torch, m, ex, "cpu")) == pytest.approx(float(want), abs=1e-5)


def test_sft_steps_and_exact_resume(data, tok, tmp_path):
    render, enc, eos = TR.encoder(tok)
    raw = sft_examples(data)[:6]
    exs = [TR.encode(r, render, enc, eos, 32768, "full") for r in raw]
    cfg = {"optimizer": {"lr": 2e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0, "grad_clip": 1.0}, "batch": {"grad_accum": 2}, "epochs": 2, "checkpoint": {"every_steps": 2}}
    meta = {"seed": 11, "arm": "M2", "config_sha256": "c", "data_sha256": TR.data_hash(raw, "full")}

    def go(out, stop=None):
        m = tiny(len(tok))
        r = TR.train(torch, m, exs, cfg, out, meta, stop_after=stop)
        return r, {n: p.detach().clone() for n, p in TR.lora_named(m)}
    r, straight = go(tmp_path / "a")
    assert r["last_step"] == 6 and r["log"][-1]["loss"] < r["log"][0]["loss"] + 1.0 and all(x["grad_norm"] > 0 for x in r["log"])
    go(tmp_path / "b", stop=3)                                                    # interrupted after step 3; last checkpoint at step 2
    r2, resumed = go(tmp_path / "b")
    assert r2["log"][0]["step"] == 3 and all(torch.equal(straight[n], resumed[n]) for n in straight)
    (tmp_path / "b/step_000006/lora.pt").write_bytes(b"x")
    with pytest.raises(MK.DataError, match="manifest"):
        go(tmp_path / "b")


# ------------------------------------------------------------------ GRPO: reward and advantages
def test_reward_is_terminal_verified_only(data):
    tasks, sysd = data
    for t in tasks:
        r = RP.verify(t, t["reference"]["raw_outputs"], sysd["1"])
        ep = {"messages": r["messages"], "submission": r["submission"], "termination": "submitted"}
        assert G.RW.reward(G.grade(t, ep, sysd), CFG) == 1.0
        assert G.RW.reward(G.grade(t, {**ep, "submission": {**r["submission"], "answer": "1"}}, sysd), CFG) == 0.0
        assert G.RW.reward(G.grade(t, {**ep, "submission": None, "termination": "max_steps"}, sysd), CFG) == 0.0
        if t["form"] == "sum" and len(t["parts"]) == 1:                        # grounding is defined for one-part sums: every training task of R2
            g = {**CFG, "reward": {**CFG["reward"], "grounding_weight": 0.5}}
            assert G.RW.reward(G.grade(t, ep, sysd, g), g) == 1.5


def test_advantages():
    a = G.advantages([1, 0, 0, 0], 1e-6)
    assert abs(sum(a)) < 1e-9 and a[0] == pytest.approx(3 ** .5, abs=1e-4) and a[1] == pytest.approx(-(3 ** -.5), abs=1e-4)
    assert G.advantages([1, 1, 1, 1], 1e-6) == G.advantages([0] * 4, 1e-6) == [0.0] * 4


# ------------------------------------------------------------------ sampler
def test_sampled_logprobs_equal_the_training_forward_and_do_not_depend_on_the_batch():
    m = tiny()
    together = G.sample_batch(torch, m, reqs([7, 31, 18]), 12, {3}, 0, "cpu")
    for q, o in zip(reqs([7, 31, 18]), together):
        alone = G.sample_batch(torch, m, [q], 12, {3}, 0, "cpu")[0]
        assert alone["ids"] == o["ids"]
        ce = float(TR.masked_loss(torch, m, G.example({"prompt_ids": q["ids"], "ids": o["ids"]}), "cpu"))
        assert -ce == pytest.approx(sum(o["logps"]) / len(o["ids"]), abs=1e-4)
        assert 3 not in o["ids"][:-1] and (o["finish"] == "stop") == (o["ids"][-1] == 3)


def test_greedy_and_truncated_sampling_match_transformers():
    m, q = tiny(), reqs([12], None)[0]
    ids = torch.tensor([q["ids"]])
    m.eval()
    want = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=10, do_sample=False, eos_token_id=3, pad_token_id=0)[0, 12:].tolist()
    assert G.sample_batch(torch, m, [q], 10, {3}, 0, "cpu")[0]["ids"] == want
    from transformers import LogitsProcessorList, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    x = torch.randn(1, 512)
    assert torch.equal(G.warp(x.clone(), {"temperature": .7, "top_p": .8, "top_k": 20}), LogitsProcessorList([TemperatureLogitsWarper(.7), TopKLogitsWarper(20), TopPLogitsWarper(.8)])(None, x.clone()))


# ------------------------------------------------------------------ masking and gradient
def test_only_sampled_tokens_carry_loss():
    assert G.example({"prompt_ids": [5, 6, 7], "ids": [8, 9]}) == {"input_ids": [5, 6, 7, 8, 9], "labels": [IGN, IGN, IGN, 8, 9]}


def test_gradient_is_the_policy_gradient():
    m = tiny()
    b = batch(m)
    for _, p in TR.lora_named(m):
        p.grad = None
    s = G.accumulate(torch, m, b, "cpu")
    got = {n: p.grad.clone() for n, p in TR.lora_named(m)}
    obj = 0.0
    for r in b:                                                                     # the objective written out directly, with full logits
        t = sum(len(x["ids"]) for x in r["records"])
        for x in r["records"]:
            lp = torch.log_softmax(m(input_ids=torch.tensor([x["prompt_ids"] + x["ids"]])).logits[0].float(), -1)
            k = len(x["prompt_ids"])
            obj = obj + r["advantage"] / (t * len(b)) * sum(lp[k - 1 + j, y] for j, y in enumerate(x["ids"]))
    lora = TR.lora_named(m)
    want = torch.autograd.grad(-obj, [p for _, p in lora])
    for (n, _), w in zip(lora, want):
        assert torch.allclose(got[n], w, atol=1e-6, rtol=1e-3), n
    assert s["loss"] == pytest.approx(float(-obj), abs=1e-5) and s["logprob_gap"] < 1e-4
    assert s["trained_sequences"] == 4                                            # the rollout with advantage 0 is skipped


def test_update_raises_good_rollouts_lowers_bad_ones_and_skips_equal_groups():
    m = tiny()
    opt, _ = optimizer(m)
    b = batch(m)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    assert G.update(torch, m, opt, [{**r, "advantage": 0.0} for r in b], CFG, "cpu") is None
    assert all(torch.equal(p, before[n]) for n, p in m.named_parameters()) and not opt.state
    ce = lambda r: sum(float(TR.masked_loss(torch, m, G.example(x), "cpu")) * len(x["ids"]) for x in r["records"])  # noqa: E731
    c0 = [ce(r) for r in b]
    for _ in range(3):
        for r in b:
            for x in r["records"]:
                x["logps"] = [-float(TR.masked_loss(torch, m, G.example(x), "cpu"))] * len(x["ids"])
        s = G.update(torch, m, opt, b, CFG, "cpu")
    assert ce(b[0]) < c0[0] and ce(b[1]) > c0[1] and s["grad_norm"] > 0
    assert all(torch.equal(p, before[n]) != ("lora_" in n) for n, p in m.named_parameters())     # only LoRA moves, and all of it


def test_update_refuses_tokens_that_were_not_sampled_by_this_policy():
    m = tiny()
    b = batch(m)
    b[0]["records"][0]["logps"] = [x - 9 for x in b[0]["records"][0]["logps"]]
    with pytest.raises(RuntimeError, match="not the sampled ones"):
        G.update(torch, m, optimizer(m)[0], b, CFG, "cpu")


# ------------------------------------------------------------------ KL probe
def test_probe_covers_every_stratum_with_population_weights():
    rec = lambda i, t, n: {"prompt_ids": [i, t], "ids": [1] * n}  # noqa: E731
    b = [{"advantage": 0.0, "records": [rec(i, t, 1 + i + t) for t in range(6)]} for i in range(10)]
    s, c = G.probe_turns(b + b[:3], 3, 1)                                          # repeated rollouts are counted once
    assert c["turns"] == 18 and c["turns_total"] == 60 and all(v["turns"] == 3 for v in c["strata"].values())
    assert sum(x["weight"] * len(x["record"]["ids"]) for x in s) == pytest.approx(c["tokens_total"])
    assert {x["record"]["prompt_ids"][1] for x in s} <= set(range(6)) and s == G.probe_turns(b, 3, 1)[0]


def test_probe_is_the_exact_kl_and_does_not_change_the_step():
    m, plain = tiny(), tiny()
    b = batch(m)
    old = copy.deepcopy(m)
    s = G.update(torch, m, optimizer(m)[0], b, CFG, "cpu", 1)
    opt = optimizer(plain)[0]                                                       # the same step without any probe
    G.accumulate(torch, plain, b, "cpu")
    torch.nn.utils.clip_grad_norm_([p for _, p in TR.lora_named(plain)], CFG["grpo"]["grad_clip"])
    opt.step()
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), plain.parameters()))
    sample, _ = G.probe_turns(b, 3, G.seed_of(CFG["grpo"]["seed"], "kl", 1))
    num = den = top = 0.0
    for x in sample:
        r = x["record"]
        lp = [torch.log_softmax(z(input_ids=torch.tensor([r["prompt_ids"] + r["ids"]])).logits[0, len(r["prompt_ids"]) - 1:-1].float(), -1) for z in (old, m)]
        k = torch.nn.functional.kl_div(lp[1], lp[0], log_target=True, reduction="none").sum(-1)
        num, den, top = num + x["weight"] * float(k.sum()), den + x["weight"] * len(k), max(top, float(k.max()))
    k = s["kl_probe"]
    assert k["mean"] == pytest.approx(num / den, rel=.05, abs=1e-6) and k["max_token"] == pytest.approx(top, rel=.05, abs=1e-6)
    assert 0 < k["mean"] <= k["max_token"] and k["p95"] <= k["p99"] <= k["max_token"]


def test_kl_statistics_and_stop_rules():
    k = G.kl_stats([[0.0] * 98 + [1.0], [4.0]], [1.0, 1.0])
    assert (k["mean"], k["p95"], k["p99"], k["max_token"], k["max_turn_mean"]) == (pytest.approx(.05), 0.0, 1.0, 4.0, 4.0)
    with pytest.raises(FloatingPointError):
        G.kl_stats([[float("nan")]], [1.0])
    lim = CFG["limits"]
    stop = lambda mean, top: G.kl_stop({"post_update_kl": 99.0, "kl_probe": {"mean": mean, "max_token": top}}, lim)  # noqa: E731
    assert stop(.5, 5.0) is None and stop(.51, 1.0) == "policy moved too far in one step" and stop(.1, 5.1) == "extreme single-token KL in one step"


# ------------------------------------------------------------------ rollout integration
class Scripted(G.Engine):
    """The real engine, threads, runtime, tools and grader; only the sampler is replaced by recorded text."""

    def run(self, jobs):
        self.text = {j["seed"]: (list(j["task"]["reference"]["raw_outputs"]) if j["meta"]["rollout"] % 2 == 0 else ["I do not know."] * 2) for j in jobs}
        return super().run(jobs)


def scripted(monkeypatch, tok, cfg=CFG):
    e = Scripted(torch, None, tok, copy.deepcopy(cfg), "cpu", {tok.eos_token_id}, "scripted")
    sizes = e.sizes = []

    def fake(torch_, m_, rs, *a):
        out = []
        for r in rs:
            ids = tok.encode(e.text[r["gen"].initial_seed()].pop(0)) + [tok.eos_token_id]
            out.append({"ids": ids, "logps": [0.0] * len(ids), "finish": "stop"})
        sizes.append(len(rs))
        return out
    monkeypatch.setattr(G, "sample_batch", fake)
    return e


def test_rollouts_through_the_real_tools_and_grader(monkeypatch, tok, data):
    tasks, sysd = data
    e = scripted(monkeypatch, tok)
    jobs = [{"task": t, "sampling": S1, "seed": 100 * i + k, "meta": {"arm": "x", "rollout": k}} for i, t in enumerate(tasks[:3]) for k in range(4)]
    eps = e.run(jobs)
    assert [(x["task_id"], x["rollout"]) for x in eps] == [(j["task"]["task_id"], j["meta"]["rollout"]) for j in jobs]
    assert [G.RW.reward(G.grade(j["task"], x, sysd), CFG) for j, x in zip(jobs, eps)] == [1.0, 0.0, 1.0, 0.0] * 3
    assert max(e.sizes) > 1                                                        # turns of different episodes are batched
    for x in eps:                                                                   # what is trained on is what was shown and said, turn by turn
        asst = [i for i, y in enumerate(x["messages"]) if y["role"] == "assistant"]
        assert len(asst) == len(x["records"])
        for i, r, t in zip(asst, x["records"], x["turns"]):
            assert r["prompt_ids"] == e.encode(x["messages"][:i]) and tok.decode(r["ids"]) == t["raw_output"]


def test_a_technical_failure_stops_and_is_never_a_reward(monkeypatch, tok, data):
    e = scripted(monkeypatch, tok)

    def boom(*a):
        raise MemoryError("out of memory")
    monkeypatch.setattr(G, "sample_batch", boom)
    with pytest.raises(MemoryError):
        e.run([{"task": data[0][0], "sampling": S1, "seed": k, "meta": {"arm": "x", "rollout": k}} for k in range(3)])


def test_context_limit_is_reward_0_not_a_crash(monkeypatch, tok, data):
    cfg = copy.deepcopy(CFG)
    cfg["harness"]["context_tokens"] = 50
    e = scripted(monkeypatch, tok, cfg)
    t = data[0][0]
    ep = e.run([{"task": t, "sampling": S1, "seed": 0, "meta": {"arm": "x", "rollout": 0}}])[0]
    assert ep["context_limit"] and G.RW.reward(G.grade(t, ep, data[1]), CFG) == 0.0


# ------------------------------------------------------------------ scheduler, whole loop, resume
def test_scheduler_covers_every_task_then_prefers_mixed_groups():
    ids, h, seen = [f"t{i}" for i in range(10)], {}, []
    for it in (1, 2, 3):
        c = G.choose(ids, h, it, CFG)
        assert len(set(c)) == 4
        seen += c
        h |= {i: [1, 1, 1, 1] for i in c}
    assert set(seen) == set(ids)
    h |= {"t0": [1, 0, 0, 1]}
    n = [i for it in range(4, 300) for i in G.choose(ids, h, it, CFG)]
    assert n.count("t0") > 1.5 * max(n.count(i) for i in ids[1:]) and G.choose(ids, h, 9, CFG) == G.choose(ids, h, 9, CFG)
    fixed = {**CFG, "grpo": {**CFG["grpo"], "schedule": [["t3", "t1", "t2", "t0"]]}}
    assert G.choose(ids, h, 1, fixed) == ["t3", "t1", "t2", "t0"] and G.choose(ids, h, 2, fixed) == G.choose(ids, h, 2, CFG)


def test_scheduler_history_sees_outcomes_not_grounding():
    log = [{"groups": [{"task_id": "a", "rewards": [1.5, 0.25, 0.0, 0.1], "verdicts": ["VERIFIED", "INVALID", "INVALID", "UNRESOLVED"]}]}]
    assert G.history_of(log) == {"a": [1.0, 0.0, 0.0, 0.0]}


def test_training_tasks_refuse_evaluation_companies(data):
    tasks = data[0]
    assert [t["task_id"] for t in G.training_tasks(tasks, {tasks[0]["task_id"]}, {2})] == [tasks[0]["task_id"]]
    with pytest.raises(ValueError, match="evaluation company"):
        G.training_tasks(tasks, {tasks[0]["task_id"]}, {1})


def test_whole_loop_and_exact_resume(tok, data, tmp_path):
    """Real sampling from a tiny model.  Random text never solves a task, so this test grades with a stand-in; the real grader is tested above."""
    cfg = copy.deepcopy(CFG)
    cfg["harness"] |= {"max_new_tokens": 4, "max_steps": 3}
    cfg["grpo"] |= {"tasks_per_iteration": 2, "rollouts_per_task": 2, "checkpoint_every_updates": 1}
    tasks, sysd = data[0][:3], data[1]

    def grader(t, e, s):
        return {**G.grade(t, e, s), "verdict": "VERIFIED" if e["rollout"] == 0 else "INVALID"}

    def go(out, updates, c=cfg):
        m = tiny(len(tok))
        end = L.train((torch, m, G.Engine(torch, m, tok, c, "cpu", {tok.eos_token_id}, "tiny")), c, tasks, sysd, out, updates, 9, "d", dev="cpu", grader=grader)
        return end, {n: p.detach().clone() for n, p in TR.lora_named(m)}
    end, straight = go(tmp_path / "a", 2)
    assert end == "complete"
    go(tmp_path / "b", 1)
    with open(tmp_path / "b/train_log.jsonl", "a") as f:                            # a crash after an iteration that was logged but not checkpointed
        f.write(json.dumps({"iteration": 2, "update": 2, "updated": True, "groups": []}) + "\n")
    end, resumed = go(tmp_path / "b", 2)
    assert end == "complete" and all(torch.equal(straight[n], resumed[n]) for n in straight)
    log = G.effective(G.rows(tmp_path / "b/train_log.jsonl"))
    assert [(r["iteration"], r["update"], r["updated"], r["informative_groups"]) for r in log] == [(1, 1, True, 2), (2, 2, True, 2)]
    assert log[0]["kl_probe"]["turns"] > 0 and log[0]["within_group_variance"] == pytest.approx(0.25) and len(G.rows(tmp_path / "a/rollouts.jsonl")) == 8
    hot = copy.deepcopy(cfg)
    hot["limits"]["max_post_update_token_kl"] = -1.0
    assert go(tmp_path / "c", 2, hot)[0] == "extreme single-token KL in one step" and TR.latest_checkpoint(tmp_path / "c").name == "step_000001"
