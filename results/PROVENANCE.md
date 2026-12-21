# Provenance of the result tables

Every quantitative figure in `figures/` is drawn by `figures/make_figures.py` from the CSV files in this folder, and
from nothing else. The files hold aggregates only: no task id, company, filing, document, trajectory, prompt, weight,
path or host. All results are **exploratory** (see [docs/evaluation.md](../docs/evaluation.md)).

How the files were made:

- `benchmark_summary.csv` and `paired_differences.csv` were written by hand from the private results summary and
  checked against `evaluation/compare.py` (v0.1.0).
- Every other file was written by `scripts/export_results.py` from the private research archive, which is not
  published. The script recomputes each number it can from a second record and stops on any disagreement. Its checks
  are recorded in `export_checks.json`.

Status of each column:
- **recorded**: logged by the training or evaluation run.
- **derived**: computed exactly from recorded values by the export script. Nothing is interpolated, smoothed or imputed.
- **config**: taken from `configs/`.

## Models and seeds

| Id | Model | Training seed | Selection |
|---|---|---|---|
| M0 | base Qwen3-8B, 4-bit | - | - |
| M2s11 | clean tool-use SFT (LoRA) | 11 (one seed) | last step (831), no evaluation-based selection |
| R1 | outcome-only GRPO from M2s11 | 11 (one seed) | last iteration (32; 30 updates) |
| R2 | outcome + grounding GRPO from M2s11 | 11 (one seed) | last iteration (31; 30 updates) |

## Files

### `sft_training_log.csv`: SFT of M2s11, one row per optimizer step (831 rows)

| Column | Status | Definition |
|---|---|---|
| `step` | recorded | global optimizer step, 1-831 |
| `epoch` | derived | ceil(step / 277); 277 steps per epoch (1,107 examples, 4 per step) |
| `session` | recorded | training session (the run was resumed twice; 1-3) |
| `examples` | recorded | turn examples in the step (4; 3 in the last step of each epoch where 1,107 is not a multiple of 4) |
| `loss` | recorded | mean over the step's examples of each example's mean cross entropy on its supervised (assistant) tokens |
| `grad_norm` | recorded | total gradient norm **before** clipping at 1.0 |
| `supervised_tokens`, `tokens` | recorded | supervised tokens and all tokens in the step |

The log held 10 more rows. These were resume replays, in which a resumed session re-ran an existing step to check
bitwise equality. All 10 matched, so they were dropped. **Not recorded:** validation loss (SFT had no held-out loss and
selected the last step) and the per-step learning rate. The learning rate was a constant 2e-4 with no warmup (config),
and the figure draws it from `configs/sft.json`.

### `grpo_training_log.csv`: GRPO runs R1 and R2, one row per iteration (32 + 31 rows)

Each iteration has 4 training tasks × 4 rollouts = 16 rollouts at temperature 1. R2 used R1's task set in every one of
its 31 iterations (checked). These are **training-task** statistics graded with the training rule set `v1`. They are
not evaluation results and are not comparable with E2.

| Column | Status | Definition |
|---|---|---|
| `iteration`, `update`, `updated` | recorded | iteration (the x-axis of the GRPO figures), cumulative update count, whether a step was taken (an iteration with no informative group takes none: R1 iterations 28-29, R2 iteration 23) |
| `reward_mean`, `reward_variance` | recorded | mean and population variance of the 16 rewards. R1 reward ∈ {0, 1}; R2 reward = outcome + 0.5·g ∈ [0, 1.5]. **The two scales differ; do not compare the levels.** |
| `within_group_variance` | recorded | mean over the 4 groups of the population variance of the group's 4 rewards |
| `within_group_std_mean` | derived | mean over the 4 groups of the population std of the group's 4 rewards (from the logged per-rollout rewards) |
| `informative_groups` | recorded | groups whose 4 rewards are not all equal |
| `outcome_informative_groups` | recorded (R2) / derived (R1) | groups whose 4 outcomes are not all equal; equals `informative_groups` for R1 |
| `outcome_mean` | derived | mean outcome reward (share VERIFIED under rule set v1); the same definition in both runs |
| `grounding_mean`, `grounding_term` | recorded / derived | R2 only: mean grounding score g, and 0.5 × that |
| `verified`, `answer_correct`, `submitted`, `context_limit`, `step_limit` | recorded | shares of the 16 rollouts |
| `tool_calls_per_episode`, `generated_tokens_per_episode` | derived | logged per-iteration totals / 16 |
| `tool_error_rate`, `unique_rollout_share` | recorded | tool errors per tool call; distinct rollouts / 16 |
| `policy_loss` | recorded | the one-step policy-gradient objective −(1/N) Σ A·mean log π. Advantages are group-normalised, so its level does not measure progress. |
| `grad_norm` | recorded | gradient norm before clipping at 1.0 |
| `logprob_gap` | recorded | mean gap between recomputed and sampled log-probs before the step (stop rule 0.1) |
| `kl_probe_mean`, `kl_probe_p99`, `kl_probe_max_token` | recorded | post-update KL probe on stratified sampled turns (stop rules: mean > 0.5, any token > 5.0) |
| `post_update_kl`, `trained_sequences`, `trained_tokens` | recorded | other update statistics |

Checks: `reward_mean` equals the mean of the logged per-rollout rewards in every iteration. For R2, every rollout's
reward equals its outcome + 0.5·g, and every VERIFIED rollout has g = 1.

### `grpo_reward_by_verdict.csv`: training rollouts by verdict and reward (counts)

`rollouts` counts the training rollouts of each run with a given training verdict (rule set v1), reward and, for R2,
grounding score g (rounded to 4 decimals). Denominators: 512 rollouts for R1 and 496 for R2.

### `e2_outcome_breakdown.csv`: E2 episodes by termination and verdict (counts; 132 per model)

`termination` is `submitted`, `max_steps`, `no_tool_call` or `context_limit`. A ContextLimit episode is recorded with
termination `backend_error` and a context-limit flag. All 59 `backend_error` episodes in E2 carry the flag, so here they
are labelled `context_limit`. **Exclusivity check:** no episode is both ContextLimit and submitted (0 of 528). This
makes the stacked chart `episode_outcomes.png` a partition. Verdicts follow `evaluation/verdict.py`: no submission
gives INVALID, a technical failure (including ContextLimit) gives UNRESOLVED.

### `e2_episode_measures.csv`: per-model E2 measures (count / denominator)

| `source` value | Measures |
|---|---|
| recomputed from episode verdicts | `verified`, `answer_correct`, `frozen_end_to_end` (reference-route grader), `submitted`, `context_limit`, `max_steps`, `no_tool_call`, `verified_given_submitted` (denominator = submitted episodes) |
| stored E2 failure diagnostics | `invalid_operands`, `invalid_operands_given_submitted`, `episode_with_repeated_identical_call`, `n_repeated_calls` (a count of calls, not episodes), `reference_table_not_read`, `some_reference_lines_missing`, `answer_is_another_withheld_total` |

Where both sources exist, the recomputed and stored counts agree exactly. The failure codes and their kinds are defined
in `evaluation/failures.py`. A *suspected* code fits the record but is not a proven fault. `invalid_operands` is a stored
measure and not a `failures.py` code.

### `e2_task_group_results.csv`: E2 by task group (counts)

Task groups G1 / G2 / G3 are defined in [docs/data_pipeline.md](../docs/data_pipeline.md). E2 has 17 / 24 / 3 tasks in
them, so 51 / 72 / 9 episodes per model. The group sizes are small and the figures show no intervals.

### `e2_paired_transitions.csv`: paired E2 episodes (counts)

For each model pair, the 132 episodes are matched by task and rollout (the same seed). `episodes` counts the pairs
with a given (submitted, VERIFIED) state under model a and under model b. The table reproduces the matched-episode
decomposition of the original analysis: M2s11 → R1, 80 both submitted (42 → 53 VERIFIED), 40 only R1, 3 only M2s11, 9 neither.

## Smoothing

Raw values are always drawn. Smoothed lines are trailing means drawn on top: 25 steps for SFT and 5 iterations for
GRPO. They start once the window is full and never extrapolate. In GRPO panels that have no value in iterations without
an update, the window runs over the iterations that have a value.

## Not available (not exported, not reconstructed)

| Requested | Status |
|---|---|
| SFT validation loss | never computed |
| Per-step SFT learning rate | not logged; constant 2e-4 by configuration |
| Intermediate-checkpoint evaluations (VERIFIED, end-to-end, submission, ContextLimit against training step) | **none exist.** SFT and both GRPO runs selected their last step, and only the final M0, M2s11, R1 and R2 were evaluated on E2. No checkpoint curve is drawn and none is interpolated. |
| E2 per-episode tool-call counts, repeated-call distributions, prompt-token (context) usage | not in the archived E2 records, which hold verdicts and terminations only; only the aggregate counts above exist |
| Per-rollout tool-call counts and prompt lengths in GRPO | not logged; only per-iteration totals |
| Task-category labels beyond G1 / G2 / G3 | none defined |
| Training-seed variation for M2s11, R1, R2 | one seed each |
