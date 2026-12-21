# Figures

The figures are explained in the [results report](../report/README.md). All are exploratory and use E2 results, or
training logs of single-seed runs.

Every quantitative figure is drawn from the aggregate tables in [results/](../results/). The definitions, denominators
and smoothing of every plotted column are in [results/PROVENANCE.md](../results/PROVENANCE.md).

To redraw them:

```bash
pip install matplotlib
python figures/make_figures.py        # also draws the diagrams (figures/diagrams.py)
```

## E2 results (v0.1.0)

| File | Shows |
|---|---|
| `verified_by_model.png` | VERIFIED rate of each model |
| `episode_outcomes.png` | How each of the 132 episodes ended: VERIFIED, submitted but not VERIFIED, ContextLimit, or step limit / no tool call (checked to be exclusive) |
| `submission_vs_accuracy.png` | Submission rate and VERIFIED among submitted episodes |
| `paired_differences.png` | Paired differences with 95% task-cluster bootstrap intervals |

## Training dynamics

| File | Shows | Source |
|---|---|---|
| `train_sft_dynamics.png` | SFT loss, pre-clip gradient norm and learning rate (configured) against the global step, with epoch markers | `sft_training_log.csv`, `configs/sft.json` |
| `train_grpo_reward.png` | Mean rollout reward per iteration, R1 and R2 on separate scales | `grpo_training_log.csv` |
| `train_grpo_reward_components.png` | Reward decomposition: outcome, 0.5·g on VERIFIED rollouts, partial credit on others | `grpo_training_log.csv` |
| `train_grpo_optimisation.png` | Policy loss, post-update KL probe, gradient norm | `grpo_training_log.csv` |
| `train_grpo_group_signal.png` | Within-group reward std; groups with outcome variation | `grpo_training_log.csv` |
| `train_grpo_rollouts.png` | Generated tokens, tool calls, submission and ContextLimit rates on training rollouts | `grpo_training_log.csv` |
| `train_grpo_reward_vs_verdict.png` | Reward and grounding score against the training verdict | `grpo_reward_by_verdict.csv` |

No checkpoint-evaluation curve is drawn: no intermediate checkpoint was ever evaluated.

## E2 diagnostics

| File | Shows | Source |
|---|---|---|
| `e2_success_criteria.png` | VERIFIED, answer correct, and end-to-end on the reference route | `e2_episode_measures.csv` |
| `e2_failure_taxonomy.png` | Share of episodes with each failure code | `e2_episode_measures.csv` |
| `e2_task_groups.png` | VERIFIED and ContextLimit by task group G1 / G2 / G3 | `e2_task_group_results.csv` |
| `e2_paired_transitions.png` | Episode-level VERIFIED transition matrices between models | `e2_paired_transitions.csv` |
| `e2_submission_decomposition.png` | Paired VERIFIED differences split by which model submitted | `e2_paired_transitions.csv` |

## Diagrams

| File | Shows |
|---|---|
| `diagram_agent_architecture.png` | The multi-turn agent runtime, context guard, tools and terminations |
| `diagram_tool_workflow.png` | search → read → calculate → submit, and what the graders check afterwards |
| `diagram_training_pipeline.png` | M0 → SFT → M2s11 → R1 / R2, and one GRPO iteration |
| `diagram_reward_mechanisms.png` | Outcome reward and evidence-grounding score |
| `diagram_evaluation_pipeline.png` | Graders, verdicts, failure codes, replay and paired comparison |
