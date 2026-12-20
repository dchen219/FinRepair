# Training

All models are LoRA adapters on Qwen3-8B (revision `b968826d`), loaded as a 4-bit NF4 base with bfloat16 compute.
Thinking mode is off. LoRA uses r = 8, alpha = 16 and dropout 0 on all seven attention and MLP projections (about 21.8 M trainable parameters).

```
M0  base Qwen3-8B
 └── M2s11  clean tool-use SFT (seed 11)            src/training/sft.py, configs/sft.json
      ├── R1  outcome-only GRPO                     src/training/grpo.py, configs/grpo_outcome.json
      └── R2  outcome + grounding GRPO              configs/grpo_grounding.json
```

## Stage 1: LoRA SFT with assistant-token masking

- **Examples are turns.** Each example is one executed assistant turn: the prompt is the whole conversation before it
  (system, user, earlier calls and tool outputs) rendered with the chat template, and the completion is the exact
  `<tool_call>` text. See `training.masks.turn_examples`.
- **Masking.** `masks.tokenize` sets every prompt token to `-100`. In `full` mode every completion token carries loss.
  In `format-only` mode (the M1 control) only the call's structure carries loss: the wrapper, tool name, JSON keys and
  punctuation. Argument values do not, and a token that mixes structure and value carries none either. Nothing is truncated:
  an over-long example stops the run.
- **Loss.** For each example, the mean cross entropy over its supervised tokens. For each step, the mean over 4 examples
  (micro-batch 1, gradient accumulation 4). `sft.masked_loss` runs the LM head only at supervised positions, so the
  151,936-way logits are never materialised for prompt tokens.
- **Optimisation.** AdamW, lr 2e-4, constant schedule, gradient clipping at 1.0, 3 epochs. That is 831 optimizer steps on
  the 1,107 M2 examples (53,748 supervised tokens per epoch out of 4,312,899). The last step is kept, with no evaluation-based selection.
- **Reproducibility.** Each seed has its own permutation per epoch. Checkpoints are written to a temporary directory with a
  sha256 manifest and then renamed atomically, and they hold the LoRA tensors, optimizer, scheduler and RNG states. A resume
  verifies the manifest, the config hash and the data hash, and continues bitwise. The reported M2s11 adapter was trained
  with deterministic kernels (memory-efficient SDPA only, `torch.use_deterministic_algorithms(True)`). That harness is not
  included, but its training step is the one in `sft.train`.

## Stage 2: online multi-turn GRPO

GRPO starts from the final M2s11 checkpoint (step 831). Each iteration:

1. **Choose 4 tasks.** First every task is visited once in a seeded order. After that, revisits are drawn with weights
   mixed : all-fail : all-pass = 1 : 0.5 : 0.1, so tasks where the policy sometimes succeeds come up more often. The
   scheduler is a function of the training log only, which makes resume exact.
2. **Roll out 4 episodes per task** with the current policy, using the real runtime, navigation tools and context guard.
   Sampling is at temperature 1 with no top-p/top-k truncation, so the sampled distribution is the one being differentiated.
   `grpo.Engine` runs all 16 episodes in threads and serves their pending turns as padded batches. For each turn it records
   the exact prompt ids, the sampled ids and their log-probabilities.
3. **Grade each episode after it ends** and compute the reward (`src/rewards`):
   - R1: `1` if VERIFIED, else `0`. Wrong answers, UNRESOLVED, no submission, the step limit and ContextLimit all give 0.
     A technical failure stops the run instead of becoming a reward.
   - R2: `outcome + 0.5 · g`, where `g` is the evidence-grounding score: `g = m / (n + k − m + e)` if at least two operands
     are grounded, else 0. Here `n` is the numbers used, `k` the accepted operands, `m` the matched operands (right sign, shown
     in a table before the calculation, row cited) and `e` the extra citations. A VERIFIED episode has `g = 1`.
4. **Group-normalised advantage:** `A_i = (r_i − mean(r)) / (pstd(r) + 1e-6)`. A group where every reward is equal has
   advantage 0 and contributes no gradient.
5. **One policy-gradient step:**

   ```
   L = −(1/N) Σ_i A_i · (1/T_i) Σ_{t ∈ sampled tokens of episode i} log π(t | exact prompt of its turn)
   ```

   Each batch is used for exactly one step, so the policy ratio is 1 and the clipped GRPO surrogate has this same gradient.
   No KL penalty is used. AdamW with lr 5e-5 and gradient clipping at 1.0 updates only the LoRA parameters. Training
   sequences are single turns, (prompt ids, sampled ids), because the chat template drops earlier turns' empty think
   blocks: an episode is not one growing sequence.
6. **Safety checks.** Before the step, the recomputed log-probabilities must match the sampled ones (mean gap < 0.1). After
   the step, a KL probe on stratified sampled turns stops the run if mean KL > 0.5 or any single-token KL > 5.0.

Both runs did 30 optimizer updates, R1 in 32 iterations and R2 in 31; an iteration with no informative group has no update.
R2 replayed R1's task schedule, so the two differ only in the reward. Each run used one training seed.

## Verification of the curated code

The CPU tests use a tiny random Qwen3 with LoRA and a toy tokenizer (`tests/test_training.py`). They check:

- the masked SFT loss against a direct cross entropy;
- the GRPO gradient against autograd on the objective written out with full logits;
- that the sampler's log-probabilities equal the training forward pass and do not depend on batching;
- that greedy and truncated sampling match `transformers`;
- that an update raises good rollouts, lowers bad ones and moves only LoRA;
- the KL probe against an exact KL;
- rollouts through the real tools and grader;
- the whole loop with an interrupted and resumed run that ends bitwise equal to an uninterrupted one.

The GPU path (`grpo_loop.load`: 4-bit base, adapter loading) was **not re-run** after this code was curated.

## Not done

No other RL objective was run in these experiments. DAPO-style and Dr.GRPO-style variants were not implemented or
evaluated, and no results are claimed for them. An evidence-reuse read cache was checked only for producing identical tool
output; it cannot change what the model sees, so no effect is claimed and it is not included.
