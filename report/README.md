# FinRepair results report (Research Preview v0.1.0)

All results here are **exploratory**. Each trained model has one training seed. Every evaluation number comes from E2,
an exposed development set. No E3 evaluation and no further RL training has been done for this release (section 9).

Sources: every quantitative figure is drawn by [figures/make_figures.py](../figures/make_figures.py) from the aggregate
tables in [results/](../results/). [results/PROVENANCE.md](../results/PROVENANCE.md) gives each column's definition,
denominator and source, the smoothing settings, and a list of what was never recorded. The diagrams draw only
components implemented in `src/` and `evaluation/`.

## Contents

1. [Research objective](#1-research-objective)
2. [Agent architecture](#2-agent-architecture)
3. [Training methodology](#3-training-methodology)
4. [Training dynamics](#4-training-dynamics)
5. [Evaluation protocol](#5-evaluation-protocol)
6. [E2 benchmark results](#6-e2-benchmark-results)
7. [Failure and reliability analysis](#7-failure-and-reliability-analysis)
8. [Reward mechanism analysis](#8-reward-mechanism-analysis)
9. [Limitations and planned E3 evaluation](#9-limitations-and-planned-e3-evaluation)

## 1. Research objective

Can a verifiable reward teach an 8B model to do multi-step financial work that can be checked? The agent must find the
right tables in a company filing, read them, calculate, and cite the exact rows it used. The reward comes from a
deterministic verifier, not from a model judge. The verifier proves the agent's calculation from the filing's own
accounting identities, and it accepts any valid route, not only the reference one.

The release asks three questions:

- Does LoRA SFT on executed tool-use turns teach the tool contract?
- Does online multi-turn GRPO with a binary outcome reward improve on SFT?
- Does adding an evidence-grounding reward, which gives partial credit for well-grounded work, help further?

## 2. Agent architecture

![Agent architecture](../figures/diagram_agent_architecture.png)

The agent makes exactly one tool call per turn, with at most 10 turns. Each call and its result are appended to the
conversation. A context guard ends the episode as **ContextLimit** if the prompt would exceed 10,000 tokens. Such an
episode never submits and counts as not VERIFIED.

![Tool workflow](../figures/diagram_tool_workflow.png)

The tools follow a navigation contract. `search_document` finds rows with BM25 and grants access to the tables of its
hits. `read_table` reads only a table that a search granted. `calculate` evaluates arithmetic with a restricted AST
evaluator. `submit_answer` ends the episode with the answer and its evidence row ids. No tool reports whether an answer
is correct; correctness is checked only after the episode. Details: [docs/architecture.md](../docs/architecture.md).

## 3. Training methodology

![Training pipeline](../figures/diagram_training_pipeline.png)

| Stage | Data | Optimisation | Result |
|---|---|---|---|
| SFT (`sft.py`, `masks.py`) | 1,107 executed assistant turns from 215 tasks, 21 companies | LoRA r 8; AdamW 2e-4 constant; 3 epochs = 831 steps; loss only on assistant tokens | M2s11 (seed 11, last step) |
| GRPO R1 (`grpo.py`) | 68 training tasks, 19 companies; 4 tasks × 4 rollouts per iteration | one policy-gradient step per iteration, AdamW 5e-5, no KL penalty; reward = 1 if VERIFIED | 32 iterations, 30 updates |
| GRPO R2 | same tasks, the same task set in each iteration as R1 (checked) | as R1; reward = outcome + 0.5·g | 31 iterations, 30 updates |

No company of the evaluation sets is in SFT or GRPO training. Details: [docs/training.md](../docs/training.md).

## 4. Training dynamics

All curves use the global step (SFT) or iteration (GRPO) as the x-axis. Raw values are always shown. Smoothed lines
are trailing means, 25 SFT steps or 5 GRPO iterations, and are labelled in each legend.

### 4.1 SFT

![SFT training dynamics](../figures/train_sft_dynamics.png)

- Training loss fell from a mean of 0.185 over the first 25 steps to 0.015 over the last 25. The per-epoch means were
  0.058, 0.023 and 0.015. The raw per-step loss is noisy because each step has only 4 turn examples.
- Pre-clip gradient norms had a median of 0.24. 37 of the 831 steps exceeded the clip threshold of 1.0 (20 in epoch 1, 8 in epoch 2, 9 in epoch 3).
- **No validation loss was recorded.** SFT kept the last step and did no evaluation-based selection, so the curve shows
  fit to the training turns, not generalisation. The learning rate was a constant 2e-4 by configuration; it was not logged.

### 4.2 GRPO: reward

![GRPO mean rollout reward](../figures/train_grpo_reward.png)

R1 and R2 rewards have different definitions and ranges, so they are drawn on separate axes and **their levels must
not be compared**. On training tasks, R1's mean reward (the share VERIFIED) rose from 0.45 over the first 5 iterations
to 0.75 over the last 5. R2's rose from 0.96 to 1.17. These are training-task rewards: they measure the quantity being
optimised, on the tasks being trained on, with 16 rollouts per point. They are not evaluation evidence.

![Reward decomposition](../figures/train_grpo_reward_components.png)

The outcome term has the same definition in both runs. R2's grounding term splits into two parts:
- a fixed 0.5 bonus on VERIFIED rollouts, since g = 1 for every one of them;
- partial credit on non-VERIFIED rollouts (aqua in the figure).

Only that partial credit is reward that an outcome-only reward would not give. It averaged 0.119 per rollout, 11.6% of
R2's total training reward.

### 4.3 GRPO: optimisation and learning signal

![GRPO optimisation diagnostics](../figures/train_grpo_optimisation.png)

- The policy loss is the one-step objective with group-normalised advantages. It stays near zero by construction, and
  **its level and trend are not evidence of better downstream accuracy.**
- The post-update KL probe peaked at a mean of 0.0034 (R1) and 0.0063 (R2), far below the 0.5 stop rule. The largest
  single-token KL was 1.27 (R1) and 2.44 (R2), below the 5.0 rule. Pre-clip gradient norms stayed under 0.25, so
  clipping never acted. The log-prob consistency gap stayed under 0.0014 (stop rule 0.1).
- Dotted lines mark the iterations without an update: R1 28-29 and R2 23. In each of these, all 4 groups had equal rewards.

![GRPO learning signal](../figures/train_grpo_group_signal.png)

The mean within-group reward standard deviation fell in R1 from 0.26 (first 5 iterations) to 0.09 (last 5). As rollouts
of a task agree more often, fewer groups carry gradient. Std values are on each run's own reward scale.

### 4.4 GRPO: rollout behaviour on training tasks

![Training-rollout behaviour](../figures/train_grpo_rollouts.png)

- Tool calls per rollout stayed about 5. Generated tokens per rollout stayed about 270-285, with R2 slightly lower in
  its last iterations (267 vs 284 for R1 over the last 5).
- On training tasks, ContextLimit was already rare at the start (8.7% of R1 rollouts in the first 5 iterations) and
  absent in the last 5. Submissions were 91% at the start and 99% at the end.
- Per-rollout tool-call counts and prompt lengths were not logged, so no distributions are shown.
- Training rollouts use other tasks, temperature 1 and the v1 grader, so their rates are not comparable with E2.

**No checkpoint evaluation curves.** No intermediate checkpoint of any run was evaluated. SFT and both GRPO runs selected
their last step, and only the final models were run on E2. No accuracy-against-step curve exists, and none is
interpolated.

## 5. Evaluation protocol

![Evaluation pipeline](../figures/diagram_evaluation_pipeline.png)

| | |
|---|---|
| Set | E2: 44 tasks from 8 held-out companies (none in training) × 3 rollouts = **132 episodes per model** |
| Decoding | rollout 0 greedy; rollouts 1-2 sampled (temperature 0.7, top-p 0.8, top-k 20); one fixed seed per (task, rollout) |
| Harness | the same for all four models: navigation contract, 10 turns, 512 new tokens per turn, 10,000-token context guard, thinking off |
| Primary metric | **VERIFIED** (`verdict.assess`, rules v2.1): correct answer, calculation proven by the identity grader, exact evidence citations. Every episode is in the denominator. |
| Statistics | paired differences over episodes matched by task and rollout seed; 95% percentile task-cluster bootstrap, 10,000 resamples (`evaluation/compare.py`) |

VERIFIED is a sound but conservative lower bound. On validation sets the identity grader accepted 0 of 10,131 wrong
trajectories, but it rejected 19 of 49 valid non-reference routes on one set. Details:
[docs/evaluation.md](../docs/evaluation.md).

## 6. E2 benchmark results

### 6.1 Headline

![VERIFIED rate by model](../figures/verified_by_model.png)

| Model | VERIFIED | ContextLimit | Submitted |
|---|---|---|---|
| Base Qwen3-8B | 6.82% (9/132) | 15.2% | 62.1% |
| Clean Tool-Use SFT (LoRA) | 34.09% (45/132) | 25.0% | 62.9% |
| Outcome-only GRPO | **48.48%** (64/132) | **2.3%** | 90.9% |
| Outcome + Grounding GRPO | 45.45% (60/132) | 2.3% | 93.2% |

![Three success criteria](../figures/e2_success_criteria.png)

The ordering of the models is the same under three criteria:
- **VERIFIED**, which accepts any route the identities prove;
- **answer correct**, which checks the value only;
- **reference-route end-to-end**, which accepts only the accepted route.

Under the reference-route criterion, R1 and R2 are nearly tied: 45 vs 46 of 132.

### 6.2 Paired differences

![Paired differences with 95% bootstrap intervals](../figures/paired_differences.png)

| Comparison | Metric | Difference (pp) | 95% CI |
|---|---|---|---|
| SFT − Base | VERIFIED | +27.27 | [+15.15, +40.91] |
| Outcome-only GRPO − SFT | VERIFIED | **+14.39** | [+1.52, +27.27] |
| Outcome + Grounding GRPO − SFT | VERIFIED | +11.36 | [−1.52, +24.24] |
| Outcome + Grounding − Outcome-only | VERIFIED | −3.03 | [−12.12, +5.30] |
| Outcome-only GRPO − SFT | ContextLimit | **−22.73** | [−34.85, −11.36] |

The SFT − Base interval is the one `evaluation/compare.py` gives. The original analysis reported [+14.39, +40.15] from
an earlier closeout computation; the other rows reproduce exactly.

![Episode-level transitions](../figures/e2_paired_transitions.png)

Each net difference is a balance of gains and losses. SFT → R1 gained 28 episodes and lost 9 (net +19). R1 → R2 gained
8 and lost 12 (net −4).

### 6.3 Submission probability and accuracy conditional on submission

![Episode outcomes by model](../figures/episode_outcomes.png)

Before drawing this chart we checked that its parts do not overlap. In the episode records, no episode is both
ContextLimit and submitted (0 of 528), so the four parts partition the 132 episodes.

![Submission rate and accuracy among submitted episodes](../figures/submission_vs_accuracy.png)

VERIFIED = P(submit) × P(VERIFIED | submitted). The two factors answer different questions:

- **P(submit)** asks whether the agent finishes within its turn and context budget. From SFT to R1 it rose from 62.9% to
  90.9% (+28.0 pp, CI [+15.2, +40.9]).
- **P(VERIFIED | submitted)** asks how good the submitted work is. It stayed flat: 54.2% for SFT, 53.3% for R1 (−0.9 pp,
  CI [−17.7, +16.1]).

The second comparison is **descriptive, not causal**. The two models submit different sets of episodes, and the extra
episodes R1 completes may be harder ones that SFT abandoned. A flat conditional accuracy therefore does not show that
the quality of the work was unchanged.

![Submission decomposition](../figures/e2_submission_decomposition.png)

The matched-episode split makes this concrete for SFT → R1:
- **Both submitted (80 episodes):** R1 was VERIFIED 11 more times (42 → 53; post hoc +13.8 pp, CI [−2.7, +30.0]).
- **Only R1 submitted (40 episodes):** 11 were VERIFIED. That is only 28%, which pulls R1's conditional average down.
- **Only SFT submitted (3 episodes):** all 3 were VERIFIED under SFT, and R1 lost them.

The data show better completion. They neither establish nor rule out better quality of submitted work.

## 7. Failure and reliability analysis

![Failure taxonomy](../figures/e2_failure_taxonomy.png)

- **Completion failures fell most.** ContextLimit fell from 25.0% (SFT) to 2.3% (both GRPO runs), and step-limit
  episodes from 12.1% to 6.8% (R1) and 4.5% (R2).
- **Repeated identical tool calls fell.** Episodes with a repeated call fell from 33.3% (SFT) to 17.4% (R1) and 12.9%
  (R2). The total number of repeated calls fell from 147 to 61 and 46.
- **Wrong-operand episodes rose, because more episodes submitted.** Invalid financial operands affected 27.3% of SFT
  episodes, against 42.4% (R1) and 47.0% (R2). Among submissions the rates were 43%, 47% and 50%.
- **Grounding-related codes did not improve under R2.** "Some reference lines missing" affected 36 R1 episodes and 48
  R2 episodes. "Answer is another withheld total" affected 0 and 9.

How E2 verdicts treat episodes that do not finish (`evaluation/verdict.py`):
- An episode with no submission (step limit, no tool call) is **INVALID**.
- A technical failure, which includes every ContextLimit, is **UNRESOLVED**. It is never counted as a wrong answer.
- Among submitted episodes, UNRESOLVED was rare: 1 for M0, 1 for R2, 0 for SFT and R1 (`results/e2_outcome_breakdown.csv`).

![E2 by task group](../figures/e2_task_groups.png)

Results by task group are descriptive only, because the groups hold 17, 24 and 3 tasks.
- **G1** (the component is printed in another table): SFT hit the context guard in 27 of 51 episodes, which is 27 of
  its 33 ContextLimit episodes.
- R1 had no G1 ContextLimit episodes, and its G1 VERIFIED rate was 33% against SFT's 14%.
- **G2** (expand a subtotal): VERIFIED rose from 49% (SFT) to 61% (R1) and 63% (R2).

These patterns fit the finishing story. With one seed and so few tasks per group, they are not a tested effect.

**Not available.** The archived E2 records hold verdicts and terminations only. Per-episode tool-call counts,
repeated-call distributions and context-token usage were not exported, so they are not shown or reconstructed. The
aggregates above are all that exist.

## 8. Reward mechanism analysis

![Reward mechanisms](../figures/diagram_reward_mechanisms.png)

![Reward against verdict on training rollouts](../figures/train_grpo_reward_vs_verdict.png)

- **R1's reward is the verdict.** Every one of R1's 512 training rollouts got reward 1 if and only if it was VERIFIED
  under the training grader.
- **R2's grounding score pays for unverified work.** 171 of 187 INVALID training rollouts got g > 0, with mean g 0.61.
  83 of them scored g ≥ 0.75. Every VERIFIED rollout scored g = 1.
- **Small grounding differences carry full weight.** In 20 of R2's 124 groups, the 4 outcomes were equal but the
  grounding scores differed. Those groups were informative only because of g. Advantages are divided by the group's
  reward std, so even a tiny difference in g becomes a full-size advantage. In iteration 20, for example, the only
  informative group had equal outcomes and a reward std of 0.008, and it alone drove the update.
- **On E2, R2 shows no benefit over R1:** −3.03 pp VERIFIED, CI [−12.12, +5.30]. The grounding-related failure codes
  moved slightly the wrong way.

The mechanism above is consistent with that result, but it is not shown to cause it. One training seed per run cannot
separate a reward effect from seed variation.

The training-time grounding score rose (`train_grpo_reward_components.png`), but it is not evidence of a benefit. It
was measured on training tasks, it is the quantity being optimised, and it equals 1 for every VERIFIED rollout. Raw
reward magnitudes of R1 and R2 are not compared anywhere in this report.

## 9. Limitations and planned E3 evaluation

- **Exploratory, not confirmatory.**
  - E2 is an exposed development set.
  - Each trained model has one seed. The intervals cover task sampling, not training-seed variation, and they are not
    adjusted for multiple comparisons.
  - Tasks from one company are correlated. `compare.py` also reports a company-cluster interval.
- **Lower-bound metric.** VERIFIED rejects some valid alternative routes (about 39% of them on one validation set),
  so models that find such routes are under-credited.
- **Missing records.** The following were never recorded:
  - SFT validation loss and a per-step learning rate;
  - intermediate-checkpoint evaluations;
  - per-episode tool-call counts and context usage on E2;
  - per-rollout statistics during GRPO.

  Nothing was synthesised in their place (see [results/PROVENANCE.md](../results/PROVENANCE.md)).
- **Not reproducible from this repository alone.** The episodes, data and adapters are private. The CPU tests check the
  code, not these numbers, and the GPU path was not re-run after curation.
- **A separate confirmatory result exists only for SFT.** On E1 (3 SFT seeds, an adjudicated success metric that is not
  comparable with VERIFIED), success rose from 13.7% to 50.6%: +38.5 pp, 95% CI [+25.9, +50.2], Holm-adjusted p = 2.2e-07.
  No confirmatory evaluation of the GRPO models was run.
- **E3 is planned and has not been run.** E3 is a future evaluation that will take place in the private research
  environment, together with any further RL training. This report contains no E3 result. Until E3 exists, the GRPO
  numbers above remain exploratory E2 results.
