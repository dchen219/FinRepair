# FinRepair-Financial Tool-use Agent Post-training

**Verifiable-reward RL for a multi-turn financial tool-use agent.** Qwen3-8B learns to navigate a company filing, read
tables, calculate and cite evidence. It is trained with LoRA SFT and then with online multi-turn GRPO, whose reward comes
from a deterministic verifier that proves the agent's calculation from the filing's own accounting identities.

This repository holds the agent runtime, tools, reward functions, SFT and GRPO trainers, and the deterministic evaluation
code of the project, with CPU tests. It does not include model weights or the private training and evaluation data (see [What is not included](#what-is-not-included)).

**Release: Research Preview v0.1.0** ([CHANGELOG](CHANGELOG.md)). This repository is for dissemination. It is a curated
snapshot, not the place where research continues: future E3 evaluations and further RL training happen in the
original private research environment.

## Results (exploratory, development set)

E2 development set: 44 held-out-company tasks × 3 rollouts = 132 episodes per model. All rows use the same metric,
**VERIFIED** (correct answer + calculation proven by the identity grader + exact evidence citations).

| Model | VERIFIED | ContextLimit |
|---|---|---|
| Base Qwen3-8B | 6.82% | 15.2% |
| Clean Tool-Use SFT (LoRA) | 34.09% | 25.0% |
| Outcome-only GRPO | **48.48%** | **2.3%** |
| Outcome + Grounding GRPO | 45.45% | 2.3% |

![How each E2 episode ended, by model](figures/episode_outcomes.png)

- Outcome-only GRPO over SFT: **+14.39 pp**, 95% task-cluster bootstrap CI [+1.52, +27.27].
- **ContextLimit failures fell from 25.0% (SFT) to 2.3% (outcome-only GRPO).** Most of the gain comes from the agent
  finishing within its context budget: accuracy among submitted episodes stayed flat (54.2% vs 53.3%).
- Adding the grounding reward did not help: −3.03 pp against outcome-only, CI [−12.12, +5.30].

These are **exploratory** results. E2 is an exposed development set, each model has a single training seed, and VERIFIED
is a conservative lower bound (the grader accepted 0 of 10,131 wrong trajectories but rejects some valid alternative
routes). Details and caveats: [docs/evaluation.md](docs/evaluation.md). Per-model counts: [results/benchmark_summary.csv](results/benchmark_summary.csv).
The **[results report](report/README.md)** has the architecture diagrams, training dynamics, E2 diagnostics and reward
analysis. Figures are in [figures/](figures/); their source tables and provenance are in [results/](results/PROVENANCE.md).

No E3 result is reported here. E3 is a planned future evaluation that will be run in the private research environment.
The E2 numbers above should not be read as E3 or as confirmatory results.

## What is in here

| Component | Where | Highlights |
|---|---|---|
| Multi-turn agent runtime | `src/agent/` | one tool call per turn, Hermes `<tool_call>` parsing, a token-budget context guard, transformers/HTTP/scripted backends |
| Financial tools | `src/agent/tools/`, `src/agent/navigation.py` | BM25 document search, a table reader gated by search-granted ids, an AST-restricted exact calculator, answer submission with evidence ids |
| Assistant-token masking | `src/training/masks.py` | turn-level examples; prompt tokens never carry loss; a `format-only` control that supervises call structure but not argument values |
| LoRA SFT | `src/training/sft.py` | loss computed only at supervised positions, atomic sha256-manifest checkpoints, bitwise exact resume |
| Online multi-turn GRPO | `src/training/grpo.py`, `grpo_loop.py` | threaded batched rollout engine, exact per-turn token records, group-normalised advantages, one-step policy gradient, log-prob consistency check, post-update KL probe with stop rules, outcome-aware task scheduler |
| Rewards | `src/rewards/` | terminal outcome reward; evidence-grounding score `g = m / (n + k − m + e)` |
| Deterministic grading | `evaluation/` | identity grader (exact rational linear algebra over accounting identities), reference grader, verdicts, trajectory replay, paired bootstrap |

Architecture: [docs/architecture.md](docs/architecture.md) · Data: [docs/data_pipeline.md](docs/data_pipeline.md) ·
Training: [docs/training.md](docs/training.md) · Evaluation: [docs/evaluation.md](docs/evaluation.md)

## Quick start (CPU, no weights, no data)

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12
pip install -r requirements.txt                        # a CPU build of torch is enough for the tests
python -m pytest tests -q                              # about 1 minute
python examples/run_episode.py 0                       # replay a scripted episode and grade it
```

`examples/synthetic_tasks.json` is a fictional filing ("Test Co") with six tasks and its identity pack. Its reference
trajectories come from a scripted policy and are **not model output**. They show the tool contract, the transcript
format, and how verdicts and rewards are computed.

The tests cover the tools and navigation contract, grader counterexamples (valid alternative routes must pass, and 28 kinds
of wrong work must fail), both rewards, trajectory replay, the paired bootstrap, and the SFT and GRPO trainers. The
trainers are tested with a tiny random Qwen3 and a toy tokenizer: the GRPO gradient is checked against autograd, and an
interrupted run must resume to bitwise-identical adapter weights.

## Training on your own data

The trainers need data in the formats shown in `examples/synthetic_tasks.json` and described in
[docs/data_pipeline.md](docs/data_pipeline.md): task records, identity packs and, for SFT, turn examples. Configurations
of the reported runs are in `configs/`.

```bash
cd src
python -m training.grpo_loop ../configs/grpo_outcome.json --tasks TASKS.jsonl --packs PACKS.json \
    --eligible TRAIN_IDS.json --exclude-ciks EVAL_CIKS.json --init-adapter SFT_CHECKPOINT_DIR --out runs/r1
```

This needs a GPU, Qwen3-8B (4-bit), an SFT adapter and your data. The GPU path was not re-run after the code was curated for release.

## What is not included

- **Model weights**: no base checkpoint, LoRA adapters or training checkpoints.
- **Data**: task records, filing renderings, identity packs, company lists and evaluation episodes are not published.
- **Builders**: the XBRL package parser, task builder, renderer, identity-pack builder and mining/repair pipelines that produced the data.
- **Original harness parts**: the strict deterministic-kernel SFT harness, the batched evaluation engine, and run-specific authorization and GPU bookkeeping.
  The released code keeps the algorithms and drops these.

## License

No license has been chosen yet, so the default is that all rights are reserved. The code in this repository was written
for this project; no third-party source files are included. Dependencies keep their own licenses.
