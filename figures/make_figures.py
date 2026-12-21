"""Draw every figure of the README and report/ from the aggregate tables in results/.

    pip install matplotlib        # only needed for this script
    python figures/make_figures.py

Every number in a quantitative figure comes from a CSV file in results/ (see results/PROVENANCE.md); nothing is
simulated, interpolated or filled in. The diagrams (figures/diagrams.py) draw only components implemented in src/ and
evaluation/. Smoothing, where shown, is a trailing mean drawn on top of the raw values, with its window in the legend.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

# Palette: categorical slots in fixed order, text inks and a recessive grid (light surface only: static images).
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RUN_COLOR = {"R1": BLUE, "R2": ORANGE}            # GRPO runs keep these colors in every training figure
RUN_NAME = {"R1": "R1 outcome-only", "R2": "R2 outcome + grounding"}
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

MODELS = ["M0", "M2s11", "R1", "R2"]
SHORT = {"M0": "Base Qwen3-8B", "M2s11": "SFT (LoRA)", "R1": "Outcome-only GRPO", "R2": "Outcome + Grounding GRPO"}
TRAINING_TO_ID = {"Base Qwen3-8B": "M0", "Clean Tool-Use SFT (LoRA)": "M2s11", "Outcome-only GRPO": "R1", "Outcome + Grounding GRPO": "R2"}

SFT_SMOOTH = 25          # steps, trailing mean
GRPO_SMOOTH = 5          # iterations, trailing mean over the iterations that have the value
SFT_STEPS_PER_EPOCH = 277
SFT_LR, SFT_CLIP, GRPO_CLIP, KL_STOP = 2e-4, 1.0, 1.0, 0.5     # configs/sft.json, configs/grpo_*.json

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "legend.frameon": False,
    "legend.fontsize": 9,
})


# ---------------------------------------------------------------- helpers

def read_csv(name: str) -> list[dict[str, str]]:
    with open(RESULTS / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x: str) -> float | None:
    return None if x == "" else float(x)


def clean(ax, grid_axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def style_axes(ax, xmax: float, xlabel: str) -> None:
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=TEXT)
    ax.tick_params(axis="x", length=0)


def hbar(ax, y: float, x0: float, width: float, color: str, height: float = 0.5) -> None:
    """A thin horizontal bar anchored at x0."""
    if width > 0:
        ax.barh(y, width, left=x0, height=height, color=color, linewidth=0)


def trailing_mean(xs: list[float], ys: list[float], w: int) -> tuple[list[float], list[float]]:
    """Mean of the last w observed values; starts once w values exist, so no point is extrapolated."""
    out_x, out_y = [], []
    for i in range(w - 1, len(ys)):
        out_x.append(xs[i])
        out_y.append(sum(ys[i - w + 1:i + 1]) / w)
    return out_x, out_y


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def note(fig, text: str, y: float = -0.02) -> None:
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8.5, color=TEXT_2, wrap=True)


# ---------------------------------------------------------------- E2 headline figures (v0.1.0)

def benchmark() -> list[dict[str, str]]:
    rows = read_csv("benchmark_summary.csv")
    return sorted(rows, key=lambda m: MODELS.index(TRAINING_TO_ID[m["training"]]))


def fig_verified(models: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    style_axes(ax, 60, "VERIFIED episodes (%)")
    ys = list(range(len(models)))[::-1]
    for y, m in zip(ys, models):
        pct = float(m["verified_pct"])
        hbar(ax, y, 0, pct, BLUE)
        ax.text(pct + 0.8, y, f"{pct:.1f}%  ({m['verified']}/{m['episodes']})", va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(ys, [SHORT[TRAINING_TO_ID[m["training"]]] for m in models])
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_title("VERIFIED rate on the E2 development set (132 episodes per model)", fontsize=11, pad=10)
    save(fig, "verified_by_model.png")


def fig_outcomes() -> None:
    """Each episode falls in exactly one part. ContextLimit and submission are checked to be exclusive per episode."""
    rows = read_csv("e2_outcome_breakdown.csv")
    parts = [
        ("VERIFIED", BLUE, "#ffffff"),
        ("Submitted, not VERIFIED", ORANGE, TEXT),
        ("ContextLimit (never submitted)", AQUA, TEXT),
        ("Step limit or no tool call", YELLOW, TEXT),
    ]

    def part(r):
        if r["termination"] == "submitted":
            return 0 if r["verdict"] == "VERIFIED" else 1
        return 2 if r["termination"] == "context_limit" else 3

    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    style_axes(ax, 100, "Share of 132 episodes (%)")
    ys = list(range(len(MODELS)))[::-1]
    for y, m in zip(ys, MODELS):
        counts = [0, 0, 0, 0]
        for r in rows:
            if r["model"] == m:
                counts[part(r)] += int(r["episodes"])
        n = sum(counts)
        assert n == 132, (m, n)
        x = 0.0
        for (name, color, ink), k in zip(parts, counts):
            w = 100 * k / n
            ax.barh(y, w, left=x, height=0.55, color=color, edgecolor=SURFACE, linewidth=1.5)
            if w >= 6:
                ax.text(x + 1.0, y, f"{w:.0f}%", va="center", ha="left", fontsize=9, color=ink)
            x += w
    ax.set_yticks(ys, [SHORT[m] for m in MODELS])
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in parts]
    ax.legend(handles, [p[0] for p in parts], ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9,
              handlelength=1.0, columnspacing=1.2)
    ax.set_title("How each episode ended (E2)", fontsize=11, pad=28)
    save(fig, "episode_outcomes.png")


def fig_finishing(models: list[dict[str, str]]) -> None:
    """Small multiples: submission rate and VERIFIED among submitted episodes, on the same 0-100% scale."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.8), sharey=True)
    ys = list(range(len(models)))[::-1]
    panels = [
        ("Submitted an answer", lambda m: (int(m["submitted"]), int(m["episodes"]))),
        ("VERIFIED among submitted", lambda m: (int(m["verified"]), int(m["submitted"]))),
    ]
    for ax, (title, frac) in zip(axes, panels):
        style_axes(ax, 115, "%")
        ax.set_xticks([0, 25, 50, 75, 100])
        for y, m in zip(ys, models):
            k, n = frac(m)
            pct = 100 * k / n
            hbar(ax, y, 0, pct, BLUE)
            ax.text(pct + 1.5, y, f"{pct:.1f}%", va="center", fontsize=9, color=TEXT)
        ax.set_title(title)
        ax.set_ylim(-0.6, len(models) - 0.4)
    axes[0].set_yticks(ys, [SHORT[TRAINING_TO_ID[m["training"]]] for m in models])
    fig.suptitle("GRPO mostly gained by finishing: submissions rose, accuracy among them did not (E2)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "submission_vs_accuracy.png")


def fig_paired(rows: list[dict[str, str]]) -> None:
    labels = {
        ("M2s11", "M0", "VERIFIED"): "SFT − Base",
        ("R1", "M2s11", "VERIFIED"): "Outcome-only GRPO − SFT",
        ("R2", "M2s11", "VERIFIED"): "Outcome + Grounding GRPO − SFT",
        ("R2", "R1", "VERIFIED"): "Outcome + Grounding − Outcome-only",
        ("R1", "M2s11", "ContextLimit"): "Outcome-only GRPO − SFT",
    }
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    n = len(rows)
    ys = list(range(n))[::-1]
    # Leave a gap before the ContextLimit row: it is a different metric.
    ys = [y + (0.6 if r["metric"] == "VERIFIED" else 0) for y, r in zip(ys, rows)]
    for y, r in zip(ys, rows):
        d, lo, hi = float(r["diff_pp"]), float(r["ci_low_pp"]), float(r["ci_high_pp"])
        ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot([d], [y], "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(hi + 1.2, y, f"{d:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=9, color=TEXT,
                zorder=3, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
    ax.axvline(0, color=TEXT_2, linewidth=1, zorder=1)
    ax.set_yticks(ys, [labels[(r["model_a"], r["model_b"], r["metric"])] for r in rows])
    ax.tick_params(axis="y", colors=TEXT)
    ax.set_xlim(-40, 62)
    ax.set_xlabel("Paired difference (percentage points), 95% task-cluster bootstrap CI")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    v_rows = [y for y, r in zip(ys, rows) if r["metric"] == "VERIFIED"]
    c_rows = [y for y, r in zip(ys, rows) if r["metric"] != "VERIFIED"]
    ax.text(-39.5, max(v_rows) + 0.55, "VERIFIED", fontsize=9, color=TEXT_2, fontweight="bold")
    ax.text(-39.5, max(c_rows) + 0.55, "ContextLimit (lower is better)", fontsize=9, color=TEXT_2, fontweight="bold")
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.9)
    ax.set_title("Paired differences on E2 (10,000 resamples)", fontsize=11, pad=10)
    save(fig, "paired_differences.png")


# ---------------------------------------------------------------- training dynamics: SFT

def epoch_marks(ax, top_label: bool) -> None:
    for e in (1, 2):
        ax.axvline(e * SFT_STEPS_PER_EPOCH + 0.5, color=TEXT_2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    if top_label:
        for e in (1, 2, 3):
            ax.text((e - 0.5) * SFT_STEPS_PER_EPOCH, 1.01, f"epoch {e}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8.5, color=TEXT_2)


def fig_sft() -> None:
    rows = read_csv("sft_training_log.csv")
    steps = [int(r["step"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    gn = [float(r["grad_norm"]) for r in rows]
    assert len(steps) == 831 and steps == list(range(1, 832))

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.0), sharex=True, gridspec_kw={"height_ratios": [3, 2.2, 0.9]})
    ax = axes[0]
    ax.plot(steps, loss, color=BLUE, alpha=0.3, linewidth=0.8, label="raw (one optimizer step = 4 turn examples)")
    sx, sy = trailing_mean(steps, loss, SFT_SMOOTH)
    ax.plot(sx, sy, color=BLUE, linewidth=2, label=f"trailing mean, {SFT_SMOOTH} steps")
    ax.set_yscale("log")
    ax.set_ylabel("training loss (log scale)")
    ax.set_title("Training loss: mean cross entropy over supervised assistant tokens", pad=16)
    ax.legend(loc="upper right")
    ax.text(0.99, 0.04, "Validation loss: not recorded (last-step selection, no held-out loss during SFT)",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=TEXT_2)
    clean(ax)
    epoch_marks(ax, True)

    ax = axes[1]
    ax.plot(steps, gn, color=BLUE, alpha=0.3, linewidth=0.8, label="raw")
    sx, sy = trailing_mean(steps, gn, SFT_SMOOTH)
    ax.plot(sx, sy, color=BLUE, linewidth=2, label=f"trailing mean, {SFT_SMOOTH} steps")
    ax.axhline(SFT_CLIP, color=TEXT_2, linewidth=1)
    ax.text(steps[-1], SFT_CLIP, " clip at 1.0", va="center", ha="left", fontsize=8.5, color=TEXT_2)
    ax.set_ylabel("gradient norm")
    ax.set_title("Gradient norm before clipping")
    ax.legend(loc="upper right")
    clean(ax)
    epoch_marks(ax, False)

    ax = axes[2]
    ax.plot([1, steps[-1]], [SFT_LR, SFT_LR], color=TEXT_2, linewidth=2)
    ax.set_ylim(0, 3e-4)
    ax.set_yticks([0, 2e-4], ["0", "2e-4"])
    ax.set_ylabel("lr")
    ax.set_title("Learning rate: constant 2e-4, no warmup (from configs/sft.json; not logged per step)")
    clean(ax)
    epoch_marks(ax, False)
    ax.set_xlim(0, steps[-1] + 5)
    ax.set_xlabel("global optimizer step (277 steps per epoch, 831 in total)")
    fig.suptitle("SFT of M2s11 (seed 11): training dynamics", x=0.01, ha="left", fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "train_sft_dynamics.png")


# ---------------------------------------------------------------- training dynamics: GRPO

def grpo_rows() -> dict[str, list[dict[str, str]]]:
    rows = read_csv("grpo_training_log.csv")
    return {run: [r for r in rows if r["run"] == run] for run in ("R1", "R2")}


def series(rows, key):
    pts = [(int(r["iteration"]), num(r[key])) for r in rows]
    pts = [(x, y) for x, y in pts if y is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def plot_series(ax, rows, key, color, label, smooth=True, marker="o"):
    xs, ys = series(rows, key)
    ax.plot(xs, ys, color=color, alpha=0.35, linewidth=1, marker=marker, markersize=3.5,
            label=f"{label}: raw" if smooth else label)
    if smooth and len(ys) >= GRPO_SMOOTH:
        sx, sy = trailing_mean(xs, ys, GRPO_SMOOTH)
        ax.plot(sx, sy, color=color, linewidth=2, label=f"{label}: trailing mean, {GRPO_SMOOTH} iterations")


def skipped(ax, rows, color):
    for r in rows:
        if r["updated"] == "0":
            ax.axvline(int(r["iteration"]), color=color, linewidth=0.8, linestyle=(0, (2, 2)), alpha=0.7, zorder=1)


def grpo_axes(ax, ylabel):
    clean(ax)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 33)


def fig_grpo_reward(g) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    spec = {"R1": ("reward = outcome  ∈ {0, 1}", (0, 1.05)), "R2": ("reward = outcome + 0.5·g  ∈ [0, 1.5]", (0, 1.58))}
    for ax, run in zip(axes, ("R1", "R2")):
        plot_series(ax, g[run], "reward_mean", RUN_COLOR[run], "mean reward")
        grpo_axes(ax, "mean reward over 16 rollouts")
        ax.set_ylim(*spec[run][1])
        ax.set_title(f"{RUN_NAME[run]}: {spec[run][0]}")
        ax.set_xlabel("GRPO iteration (4 training tasks × 4 rollouts)")
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("GRPO mean rollout reward on training tasks (separate scales: the two reward definitions differ)",
                 x=0.01, ha="left", fontsize=11.5)
    note(fig, "Training-task rewards measure the optimised quantity on the tasks being trained on; they are not an evaluation result. "
              "Both runs saw the same task sets in iterations 1–31.")
    fig.tight_layout()
    save(fig, "train_grpo_reward.png")


def fig_grpo_components(g) -> None:
    """R2's grounding term 0.5 * mean g splits exactly into 0.5 * (share VERIFIED), because g = 1 on every VERIFIED
    rollout, plus the partial credit on non-VERIFIED rollouts. The checks below hold for every logged iteration."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    parts = [("outcome: share VERIFIED (training grader)", BLUE), ("0.5 · g on VERIFIED rollouts (= 0.5 × share VERIFIED)", YELLOW),
             ("0.5 · g on non-VERIFIED rollouts (partial credit)", AQUA)]
    for ax, run in zip(axes, ("R1", "R2")):
        rows = g[run]
        xs = [int(r["iteration"]) for r in rows]
        out = [float(r["outcome_mean"]) for r in rows]
        if run == "R2":
            gt = [float(r["grounding_term"]) for r in rows]
            bonus = [0.5 * o for o in out]
            partial = [t - b for t, b in zip(gt, bonus)]
            assert all(p >= -1e-6 for p in partial)
            for r, o, t in zip(rows, out, gt):
                assert abs(o + t - float(r["reward_mean"])) < 1e-5
        else:
            bonus = partial = [0.0] * len(xs)
            for r, o in zip(rows, out):
                assert abs(o - float(r["reward_mean"])) < 1e-9
        bottom = [0.0] * len(xs)
        for (label, color), vals in zip(parts, (out, bonus, partial)):
            if any(vals):
                ax.bar(xs, vals, bottom=bottom, width=0.86, color=color, edgecolor=SURFACE, linewidth=0.6, label=label)
                bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_title(f"{RUN_NAME[run]}" + ("  (reward = outcome)" if run == "R1" else "  (reward = outcome + 0.5·g)"))
        grpo_axes(ax, "mean per rollout")
        ax.set_ylim(0, 1.5)
        ax.set_xlabel("GRPO iteration")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts]
    fig.legend(handles, [p[0] for p in parts], ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.93), fontsize=8.5,
               handlelength=1.0, columnspacing=1.4)
    fig.suptitle("Reward decomposition on training rollouts (bar height = logged mean reward)", x=0.01, ha="left", fontsize=11.5)
    note(fig, "The outcome term has the same definition in both runs. Only the aqua part, partial credit for grounded but not VERIFIED work, "
              "is reward that R2 gives and an outcome-only reward would not; the yellow part rescales the outcome.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "train_grpo_reward_components.png")


def fig_grpo_optim(g) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.6), sharex=True)
    for run in ("R1", "R2"):
        plot_series(axes[0], g[run], "policy_loss", RUN_COLOR[run], run)
        plot_series(axes[1], g[run], "kl_probe_mean", RUN_COLOR[run], run)
        plot_series(axes[2], g[run], "grad_norm", RUN_COLOR[run], run)
        for ax in axes:
            skipped(ax, g[run], RUN_COLOR[run])
    axes[0].axhline(0, color=TEXT_2, linewidth=0.8)
    grpo_axes(axes[0], "policy loss")
    axes[0].set_title("Policy-gradient loss  −(1/N) Σ A·mean log π   (advantages are group-normalised, so its level is not a progress measure)")
    grpo_axes(axes[1], "mean token KL (log)")
    axes[1].set_yscale("log")
    axes[1].set_title(f"Post-update KL probe on stratified sampled turns (stop rule: mean > {KL_STOP}; never reached)")
    grpo_axes(axes[2], "gradient norm")
    axes[2].axhline(GRPO_CLIP, color=TEXT_2, linewidth=1)
    axes[2].text(32.6, GRPO_CLIP, "clip 1.0", va="center", ha="right", fontsize=8.5, color=TEXT_2,
                 bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
    axes[2].set_title("Gradient norm before clipping")
    axes[2].set_xlabel("GRPO iteration (dotted lines: iteration with no informative group, so no update and no point)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2, fontsize=8, borderaxespad=0.3)
    fig.suptitle("GRPO optimisation diagnostics (one update per iteration, no KL penalty)", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "train_grpo_optimisation.png")


def fig_grpo_groups(g) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, run in zip(axes[:2], ("R1", "R2")):
        plot_series(ax, g[run], "within_group_std_mean", RUN_COLOR[run], "mean within-group std")
        grpo_axes(ax, "reward std within a group")
        ax.set_title(f"{RUN_NAME[run]}")
        ax.set_ylim(0, 0.75)
        ax.set_xlabel("GRPO iteration")
        ax.legend(loc="upper right", fontsize=8)
    ax = axes[2]
    for run in ("R1", "R2"):
        xs, ys = series(g[run], "outcome_informative_groups")
        ax.plot(xs, ys, color=RUN_COLOR[run], marker="o", markersize=3.5, linewidth=1.2, label=run)
    grpo_axes(ax, "groups (of 4)")
    ax.set_ylim(-0.2, 4.2)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_title("Groups whose 4 rollouts differ in outcome")
    ax.set_xlabel("GRPO iteration")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.suptitle("Learning signal: within-group reward spread (population std of the 4 rewards, averaged over the 4 groups)",
                 x=0.01, ha="left", fontsize=11.5)
    note(fig, "Std is on each run's own reward scale (R2 rewards span [0, 1.5]), so the first two panels are not comparable in level. "
              "A group with equal rewards has zero advantage and adds no gradient.")
    fig.tight_layout()
    save(fig, "train_grpo_group_signal.png")


def fig_grpo_rollouts(g) -> None:
    panels = [("generated_tokens_per_episode", "generated tokens per rollout", "Completion length (all turns of a rollout)", None),
              ("tool_calls_per_episode", "tool calls per rollout", "Tool calls (max 10 steps)", (0, 10.5)),
              ("submitted", "share of rollouts", "Submitted an answer", (0, 1.05)),
              ("context_limit", "share of rollouts", "Hit the 10,000-token context guard", (0, 1.05))]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex=True)
    for ax, (key, yl, title, lim) in zip(axes.flat, panels):
        for run in ("R1", "R2"):
            plot_series(ax, g[run], key, RUN_COLOR[run], run)
        grpo_axes(ax, yl)
        ax.set_title(title)
        if lim:
            ax.set_ylim(*lim)
    axes[1][0].set_xlabel("GRPO iteration")
    axes[1][1].set_xlabel("GRPO iteration")
    axes[0][0].set_ylim(bottom=0)
    axes[0][0].legend(loc="lower left", ncol=2, fontsize=7.8)
    fig.suptitle("Training-rollout behaviour (16 rollouts per point, temperature 1, training tasks)", x=0.01, ha="left", fontsize=11.5)
    note(fig, "Per-iteration means on training tasks; not E2 results. Per-rollout tool-call counts and prompt lengths were not logged, "
              "only these per-iteration totals.")
    fig.tight_layout()
    save(fig, "train_grpo_rollouts.png")


def fig_reward_vs_verdict() -> None:
    rows = read_csv("grpo_reward_by_verdict.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axes[0]
    verdicts = ["VERIFIED", "INVALID", "UNRESOLVED"]
    r1 = {v: {0.0: 0, 1.0: 0} for v in verdicts}
    for r in rows:
        if r["run"] == "R1":
            r1[r["training_verdict"]][float(r["reward"])] += int(r["rollouts"])
    ys = list(range(3))[::-1]
    tot = sum(sum(d.values()) for d in r1.values())
    for y, v in zip(ys, verdicts):
        a, b = r1[v][1.0], r1[v][0.0]
        ax.barh(y, a, color=BLUE, height=0.55, edgecolor=SURFACE, linewidth=1.5)
        ax.barh(y, b, left=a, color=TEXT_2, alpha=0.35, height=0.55, edgecolor=SURFACE, linewidth=1.5)
        ax.text(a + b + 4, y, f"reward 1: {a}   reward 0: {b}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(ys, verdicts)
    ax.tick_params(axis="y", colors=TEXT)
    clean(ax, "x")
    ax.set_xlim(0, 420)
    ax.set_xlabel(f"R1 training rollouts (n = {tot})")
    ax.set_title("R1: reward is exactly the VERIFIED indicator")

    ax = axes[1]
    bins = [(lambda x: x == 0, "0"), (lambda x: 0 < x < 0.25, "(0, .25)"), (lambda x: 0.25 <= x < 0.5, "[.25, .5)"),
            (lambda x: 0.5 <= x < 0.75, "[.5, .75)"), (lambda x: 0.75 <= x < 1, "[.75, 1)"), (lambda x: x == 1, "1")]
    colors = {"VERIFIED": BLUE, "INVALID": ORANGE, "UNRESOLVED": AQUA}
    width = 0.27
    r2 = [r for r in rows if r["run"] == "R2"]
    assert sum(int(r["rollouts"]) for r in r2) == sum(int(r["rollouts"]) for r in r2 if any(f(float(r["grounding_g"])) for f, _ in bins))
    for i, v in enumerate(verdicts):
        counts = []
        for f, _ in bins:
            counts.append(sum(int(r["rollouts"]) for r in r2 if r["training_verdict"] == v and f(float(r["grounding_g"]))))
        xs = [j + (i - 1) * width for j in range(len(bins))]
        ax.bar(xs, counts, width=width - 0.03, color=colors[v], label=f"{v} (n = {sum(counts)})")
        for x, c in zip(xs, counts):
            if c:
                ax.text(x, c + 3, str(c), ha="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(range(len(bins)), [b[1] for b in bins])
    ax.set_xlabel("grounding score g of the rollout")
    ax.set_ylabel("R2 training rollouts")
    clean(ax, "y")
    ax.legend(loc="upper center", fontsize=8.5)
    ax.set_title("R2: grounding score g by training verdict")
    fig.suptitle("Reward against the verifier's verdict on training rollouts (training grader rules v1)", x=0.01, ha="left", fontsize=11.5)
    note(fig, "Every VERIFIED rollout has g = 1 by definition. Non-VERIFIED rollouts with g > 0 are where the grounding reward adds "
              "partial credit beyond the outcome reward.")
    fig.tight_layout()
    save(fig, "train_grpo_reward_vs_verdict.png")


# ---------------------------------------------------------------- E2 diagnostics

def measures() -> dict[tuple[str, str], tuple[int, int]]:
    return {(r["model"], r["measure"]): (int(r["count"]), int(r["denominator"])) for r in read_csv("e2_episode_measures.csv")}


def model_bars(ax, vals: list[tuple[int, int]], xmax: float, fmt="pct") -> None:
    ys = list(range(len(MODELS)))[::-1]
    for y, (k, n) in zip(ys, vals):
        pct = 100 * k / n
        hbar(ax, y, 0, pct, BLUE, height=0.55)
        ax.text(pct + xmax * 0.02, y, f"{pct:.1f}%  ({k}/{n})" if fmt == "pct" else f"{k}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(ys, [SHORT[m] for m in MODELS])
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    style_axes(ax, xmax, "% of episodes")


def fig_accuracy_metrics() -> None:
    m = measures()
    panels = [("verified", "VERIFIED (any route the identities prove)"),
              ("answer_correct", "Answer correct (value only)"),
              ("frozen_end_to_end", "End-to-end on the reference route")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 2.9), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        model_bars(ax, [m[(x, key)] for x in MODELS], 75)
        ax.set_title(title)
    fig.suptitle("Three success criteria on E2 (132 episodes per model)", x=0.01, ha="left", fontsize=11.5)
    note(fig, "Answer correct ignores how the answer was reached. The reference-route grader (frozen_end_to_end) accepts only the accepted "
              "route, so it is stricter than VERIFIED, which accepts any route the filing's identities prove.")
    fig.tight_layout()
    save(fig, "e2_success_criteria.png")


def fig_failures() -> None:
    m = measures()
    panels = [("invalid_operands", "Invalid financial operands", "stored E2 measure, not a failures.py code"),
              ("reference_table_not_read", "Reference table not read (suspected)", "evidence"),
              ("some_reference_lines_missing", "Some reference lines missing (suspected)", "metric"),
              ("answer_is_another_withheld_total", "Answer is another withheld total (suspected)", "metric"),
              ("episode_with_repeated_identical_call", "Episode repeats an identical tool call", "tool"),
              ("max_steps", "Hit the 10-step limit", "completion"),
              ("context_limit", "Hit the context guard (ContextLimit)", "completion"),
              ("no_tool_call", "Ended without a tool call", "completion")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 5.6), sharey=True)
    for ax, (key, title, kind) in zip(axes.flat, panels):
        model_bars(ax, [m[(x, key)] for x in MODELS], 80)
        ax.set_title(f"{title}\n[{kind}]", fontsize=9.5)
    fig.suptitle("Failure taxonomy on E2: share of all 132 episodes with each code (an episode can have several)",
                 x=0.01, ha="left", fontsize=11.5)
    rep = [m[(x, "n_repeated_calls")][0] for x in MODELS]
    note(fig, "Bracketed kinds are those of evaluation/failures.py; 'suspected' codes fit the record but are not proven faults (another table or route may also work). "
              f"Repeated identical calls in total: M0 {rep[0]}, SFT {rep[1]}, R1 {rep[2]}, R2 {rep[3]}. "
              "Per-episode tool-call counts and context usage were not exported from the evaluation and are not shown.", y=-0.01)
    fig.tight_layout()
    save(fig, "e2_failure_taxonomy.png")


def fig_task_groups() -> None:
    rows = read_csv("e2_task_group_results.csv")
    groups = ["G1", "G2", "G3"]
    desc = {"G1": "component withheld, printed in another table", "G2": "component is a subtotal to expand",
            "G3": "component is another table's total"}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 5.4), sharey=True)
    for j, gname in enumerate(groups):
        sub = {r["model"]: r for r in rows if r["task_group"] == gname}
        n = int(sub["M0"]["episodes"])
        model_bars(axes[0][j], [(int(sub[x]["verified"]), n) for x in MODELS], 110)
        model_bars(axes[1][j], [(int(sub[x]["context_limit"]), n) for x in MODELS], 110)
        axes[0][j].set_title(f"{gname}: {desc[gname]}\n{sub['M0']['tasks']} tasks, {n} episodes per model — VERIFIED", fontsize=9.5)
        axes[1][j].set_title(f"{gname} — ContextLimit", fontsize=9.5)
    fig.suptitle("E2 by task group (descriptive; G3 has only 3 tasks)", x=0.01, ha="left", fontsize=11.5)
    note(fig, "Groups as defined in docs/data_pipeline.md. No intervals are shown: with 3–24 tasks per group and one training seed, "
              "group differences are descriptive only.")
    fig.tight_layout()
    save(fig, "e2_task_groups.png")


def fig_transitions() -> None:
    rows = read_csv("e2_paired_transitions.csv")
    pairs = [("M0", "M2s11"), ("M2s11", "R1"), ("M2s11", "R2"), ("R1", "R2")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), gridspec_kw={"wspace": 0.75})
    for ax, (a, b) in zip(axes, pairs):
        mat = [[0, 0], [0, 0]]
        for r in rows:
            if r["model_a"] == a and r["model_b"] == b:
                mat[1 - int(r["a_verified"])][int(r["b_verified"])] += int(r["episodes"])
        total = sum(map(sum, mat))
        assert total == 132
        vmax = 132
        for i in range(2):
            for j in range(2):
                v = mat[i][j]
                step = 0 if v == 0 else max(1, min(len(SEQ) - 1, int(round((len(SEQ) - 1) * v / vmax * 1.6))))
                ax.add_patch(plt.Rectangle((j, 1 - i), 0.97, 0.97, color=SEQ[step], linewidth=0))
                ax.text(j + 0.485, 1 - i + 0.485, str(v), ha="center", va="center", fontsize=13,
                        color="#ffffff" if step >= 4 else TEXT, fontweight="bold")
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_aspect("equal")
        ax.set_xticks([0.485, 1.485], ["not VERIFIED", "VERIFIED"])
        ax.set_yticks([1.485, 0.485], ["VERIFIED", "not VERIFIED"])
        ax.set_xlabel(SHORT[b], color=TEXT)
        ax.set_ylabel(SHORT[a], color=TEXT)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, colors=TEXT)
        gained, lost = mat[1][1], mat[0][0]
        ax.set_title(f"{SHORT[a]} →\n{SHORT[b]}\ngained {gained}, lost {lost}, net {gained - lost:+d}", fontsize=9.5)
    fig.suptitle("Episode-level VERIFIED transitions on E2 (episodes matched by task and rollout seed; 132 per pair)",
                 x=0.01, ha="left", fontsize=11.5, y=1.04)
    note(fig, "Rows: the earlier model; columns: the later model. Off-diagonal cells are the episodes that changed. "
              "Intervals for the net differences are in paired_differences.png.", y=0.02)
    save(fig, "e2_paired_transitions.png")


def fig_conditional() -> None:
    """Submission x VERIFIED decomposition of a paired comparison: where the net gain comes from."""
    rows = read_csv("e2_paired_transitions.csv")
    pairs = [("M2s11", "R1"), ("M2s11", "R2"), ("R1", "R2")]
    cats = [("both", "Both submitted"), ("only_b", "Only later model submitted"), ("only_a", "Only earlier model submitted"), ("neither", "Neither submitted")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.2), sharey=True)
    for ax, (a, b) in zip(axes, pairs):
        agg = {c: [0, 0, 0] for c, _ in cats}
        for r in rows:
            if r["model_a"] != a or r["model_b"] != b:
                continue
            sa, sb = int(r["a_submitted"]), int(r["b_submitted"])
            c = "both" if sa and sb else "only_b" if sb else "only_a" if sa else "neither"
            n = int(r["episodes"])
            agg[c][0] += n
            agg[c][1] += n * int(r["a_verified"])
            agg[c][2] += n * int(r["b_verified"])
        ys = list(range(len(cats)))[::-1]
        for y, (c, _) in zip(ys, cats):
            n, va, vb = agg[c]
            ax.barh(y + 0.17, va, height=0.32, color=TEXT_2, alpha=0.45, linewidth=0)
            ax.barh(y - 0.17, vb, height=0.32, color=BLUE, linewidth=0)
            ax.text(max(va, vb) + 1.5, y, f"n = {n}:  {va} → {vb} VERIFIED  ({vb - va:+d})", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(ys, [lbl for _, lbl in cats])
        ax.tick_params(axis="y", colors=TEXT)
        clean(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 135)
        ax.set_xlabel("VERIFIED episodes")
        ax.set_title(f"gray: {SHORT[a]}\nblue: {SHORT[b]}", fontsize=9.5)
    fig.suptitle("Where the paired VERIFIED differences come from: episodes split by which model submitted", x=0.01, ha="left", fontsize=11.5)
    note(fig, "Descriptive and post hoc. The submitted sets differ between models, so accuracy among submitted episodes is not a like-for-like comparison.")
    fig.tight_layout()
    save(fig, "e2_submission_decomposition.png")


def main() -> None:
    models = benchmark()
    fig_verified(models)
    fig_outcomes()
    fig_finishing(models)
    fig_paired(read_csv("paired_differences.csv"))
    fig_sft()
    g = grpo_rows()
    fig_grpo_reward(g)
    fig_grpo_components(g)
    fig_grpo_optim(g)
    fig_grpo_groups(g)
    fig_grpo_rollouts(g)
    fig_reward_vs_verdict()
    fig_accuracy_metrics()
    fig_failures()
    fig_task_groups()
    fig_transitions()
    fig_conditional()
    from diagrams import main as diagrams_main
    diagrams_main()


if __name__ == "__main__":
    main()
