# Evaluation

## The metric: VERIFIED

An episode is **VERIFIED** when all of the following hold:

1. the submitted answer equals the target value, in the stated scale and format;
2. a calculation in the transcript gives exactly that answer;
3. the identity grader proves that the calculation's operands combine, through the filing's own accounting identities, to
   the target concept for the target period(s);
4. every operand was shown in a table cell before the calculation;
5. the cited evidence rows are exactly the rows of the numbers used.

The identity grader (`evaluation/grade.py`) accepts **any** route the identities prove, not only the reference route. It
reduces both the target and the operands over the filing's identity system with exact rational arithmetic.

Other verdicts are INVALID (the work is shown to be wrong) and UNRESOLVED (no submission, or the route cannot be
established). A ContextLimit episode, where the prompt exceeded 10,000 tokens, counts as not VERIFIED. Every episode is in the denominator.

### Rule sets

| `rules=` | Used for | Difference |
|---|---|---|
| `v1` | the GRPO training reward | operands must be dated in a target period |
| `v2.1` | the reported results (`t2-grader-vnext-2.1`) | a balance concept (cash and similar, listed in `grade.BALANCES`) may also be dated at the opening or closing boundary of a target duration. This admits roll-forward routes. The identity packs used for scoring also include roll-forward rows. |

### Known limitation: a sound lower bound

On validation sets, the grader accepted **0 of 10,131 wrong trajectories**. It also rejected **19 of 49 valid
non-reference routes** on one set, accepting about 61%. VERIFIED is therefore a lower bound on correct, well-evidenced
work: a model that finds valid alternative routes is under-credited. The reference grader (`frozen_end_to_end`, also
reported by `verdict.assess`) is stricter still, because it only accepts the reference route.

## The E2 development set

| | |
|---|---|
| tasks | 44, from 8 companies, none of them used in training |
| rollouts | 3 per task: rollout 0 greedy; rollouts 1 and 2 sampled with temperature 0.7, top-p 0.8, top-k 20 |
| episodes | 132 per model |
| harness | the navigation contract, one tool call per turn, max 10 steps, 512 new tokens per turn, a 10,000-token context guard, thinking off |
| scoring | `verdict.assess(..., rules="v2.1")` |

**E2 is an exposed development set**, and the SFT model and both GRPO models each have one training seed. All E2 numbers are **exploratory**.

## Results (exploratory, E2, VERIFIED)

| Model | VERIFIED | ContextLimit | Submitted |
|---|---|---|---|
| Base Qwen3-8B | 6.82% (9/132) | 15.2% | 62.1% |
| Clean Tool-Use SFT | 34.09% (45/132) | 25.0% | 62.9% |
| Outcome-only GRPO | **48.48%** (64/132) | **2.3%** | 90.9% |
| Outcome + Grounding GRPO | 45.45% (60/132) | 2.3% | 93.2% |

Paired differences (percentage points), with 95% percentile intervals from a task-cluster bootstrap (10,000 resamples):

| Comparison | VERIFIED | 95% CI |
|---|---|---|
| Outcome-only GRPO − SFT | +14.39 | [+1.52, +27.27] |
| Outcome + Grounding GRPO − SFT | +11.36 | [−1.52, +24.24] |
| Outcome + Grounding − Outcome-only | −3.03 | [−12.12, +5.30] |
| ContextLimit, Outcome-only GRPO − SFT | −22.73 | [−34.85, −11.36] |

For the base → SFT difference (+27.27 pp), the original analysis reported [+14.39, +40.15] from an earlier closeout
computation. `evaluation/compare.py` gives [+15.15, +40.91] on the same episodes; the other rows above reproduce exactly.

How to read these numbers:

- **Most of the GRPO gain is from finishing.** Submissions rose from 83 to 120 of 132 and ContextLimit failures fell from 33
  to 3. Accuracy among submitted episodes barely moved: 54.2% for SFT, 53.3% for outcome-only GRPO (difference −0.9 pp,
  CI [−17.7, +16.1]). This comparison is descriptive, because the submitted sets differ between models.
- **The grounding reward did not help on E2.** It was −3.03 pp against outcome-only, with an interval that includes zero.
- Intervals cover uncertainty over tasks, not over training seeds. Tasks from one company are correlated, and
  `compare.py` also reports a company-cluster interval.

## Confirmatory result (SFT only)

Separately from E2, a confirmatory evaluation set from held-out companies (E1) compared full-turn SFT with the base model over 3 SFT seeds.
It used an adjudicated success metric, which is not VERIFIED, so it is not comparable with the table above. Success went
from 13.7% to 50.6%: +38.5 pp, 95% CI [+25.9, +50.2], Holm-adjusted p = 2.2e-07. No confirmatory evaluation of the GRPO models was run.

## E3 (future, not in this release)

E3 is a planned future evaluation. It has not been run, and this repository reports no E3 numbers. E3 evaluations and any
further RL training will be done in the original private research environment, not here. Until E3 results exist, the
GRPO numbers above remain exploratory E2 results.

## Reproducibility limits of this release

- The CPU tests check the released code: tools, graders, rewards, statistics, and the SFT/GRPO update and resume logic on
  a tiny random model. They do not reproduce the reported numbers, which need the private data and the trained adapters.
- The GPU path (4-bit Qwen3-8B loading, adapter loading, full-size runs) was **not re-run** after curation.
- The original strict deterministic SFT harness and the batched evaluation engine are not included, so bitwise
  reproduction of the original runs is not possible from this repository alone.

## Reproducing the statistics

`evaluation/compare.py` takes two CSV files of per-episode rows (`task_id, rollout, cik` plus 0/1 metric columns) and
prints the paired difference with task- and company-cluster intervals. The E2 episode files are not published, because
the task ids identify companies and filings.
