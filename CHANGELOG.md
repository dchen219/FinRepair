# Changelog

## v0.1.0 — Research Preview

First public snapshot of FinRepair, curated from the private research archive for dissemination.

- Agent runtime, financial tools and the navigation contract (`src/agent/`).
- LoRA SFT with assistant-token masks, and online multi-turn GRPO with its training loop (`src/training/`).
- Outcome and evidence-grounding rewards (`src/rewards/`).
- Deterministic identity grader (rule sets `v1` and `v2.1`), reference grader, verdicts, replay and paired bootstrap (`evaluation/`).
- Configurations of the reported runs, a fictional example filing, and CPU tests (196).
- Exploratory E2 results (`results/benchmark_summary.csv`, `docs/evaluation.md`).

Known limitations:

- No model weights, adapters, checkpoints or private data.
- GPU training and model-loading path not re-run after curation.
- E2 results are exploratory (exposed development set, one training seed per model). No E3 results; E3 and further RL
  training continue in the private research environment.
- No license chosen yet (all rights reserved).
