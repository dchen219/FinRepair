"""Architecture diagrams. Every box names a component implemented in this repository (module in parentheses) or a
setting from configs/; nothing here is measured data. Run through make_figures.py, or alone: python figures/diagrams.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
TEXT, TEXT_2, SURFACE = "#191919", "#555555", "#ffffff"
# Role tints: fill = a light step, edge = the series step of the same hue. Text always stays in text inks.
AGENT = ("#e8f1fc", "#257de0")
TOOLS = ("#e0f6f1", "#00a888")
TRAIN = ("#fdeee6", "#f47230")
EVAL = ("#efecfc", "#6a4ce2")
NEUTRAL = ("#f4f4f4", "#9c9c9c")


def canvas(w=13.0, h=6.6, xmax=130, ymax=66):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), role=NEUTRAL, size=9.0, title_size=10.0, align="left"):
    """A rounded box whose text is shrunk until every line fits its width; fails if the lines do not fit its height."""
    fc, ec = role
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.4))
    tx = x + 1.4 if align == "left" else x + w / 2
    fig = ax.figure
    r = fig.canvas.get_renderer()
    to_px = lambda dx: ax.transData.transform((dx, 0))[0] - ax.transData.transform((0, 0))[0]  # noqa: E731
    room = to_px(w - 2.6)

    def fit(t, fs):
        while t.get_window_extent(r).width > room and fs > 6.0:
            fs -= 0.2
            t.set_fontsize(fs)
        return fs

    t = ax.text(tx, y + h - 1.4, title, ha=align, va="top", fontsize=title_size, fontweight="bold", color=TEXT)
    fit(t, title_size)
    texts = [ax.text(tx, 0, s, ha=align, va="top", fontsize=size, color=TEXT_2) for s in lines]
    fs = min([fit(tt, size) for tt in texts] or [size])
    step = 2.55 * fs / 9.0
    for i, tt in enumerate(texts):
        tt.set_fontsize(fs)
        tt.set_y(y + h - 1.6 - (i + 1) * step - 0.4)
    if texts and y + h - 1.6 - (len(texts) + 1) * step - 0.4 < y - 0.5:
        raise ValueError(f"box {title!r}: lines do not fit its height")


def arrow(ax, p, q, text=None, rad=0.0, off=(0, 1.2), style="-|>", dashed=False, ha="center", tsize=8.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, lw=1.3, color=TEXT_2,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=(0, (4, 3)) if dashed else "-", shrinkA=2, shrinkB=2))
    if text:
        mx, my = (p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1]
        ax.text(mx, my, text, ha=ha, va="bottom", fontsize=tsize, color=TEXT_2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.8))


def title(ax, s, sub=None, ymax=66):
    ax.text(0.5, ymax - 0.5, s, ha="left", va="top", fontsize=13, fontweight="bold", color=TEXT)
    if sub:
        ax.text(0.5, ymax - 3.6, sub, ha="left", va="top", fontsize=9.5, color=TEXT_2)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


# ------------------------------------------------------------------------------------------------

def agent_architecture():
    fig, ax = canvas(14, 6.8, 140, 68)
    title(ax, "Multi-turn financial tool-use agent (src/agent)",
          "One tool call per turn; the conversation grows by one call and one tool result per turn until the episode ends.", 68)
    y, h = 38, 18
    box(ax, 1, y, 22, h, "Task", ["question", "index_document_id", "filing: an index document", "+ one document per table", "(filing.py)"], NEUTRAL)
    box(ax, 27, y, 24, h, "Conversation", ["system prompt: the", "navigation contract (prompts.py,", "navigation.py)", "user prompt: question + overview",
                                           "+ every earlier call and result"], AGENT)
    box(ax, 55, y, 24, h, "Context guard", ["rollout.Guard counts the prompt", "tokens before each turn", "> 10,000 tokens → ContextLimit:",
                                            "the episode ends; it counts", "as not VERIFIED"], AGENT)
    box(ax, 83, y, 25, h, "Policy", ["Qwen3-8B, 4-bit NF4 + LoRA", "thinking off", "≤ 512 new tokens per turn",
                                     "backends: transformers, HTTP,", "scripted (backends.py)"], AGENT)
    box(ax, 112, y, 27, h, "Parse one <tool_call>", ["Hermes format (backends.py)", "arguments checked against", "the tool's JSON schema",
                                                     "no call twice in a row", "→ no_tool_call"], AGENT)
    for a, b in [(23, 27), (51, 55), (79, 83), (108, 112)]:
        arrow(ax, (a, y + h / 2), (b, y + h / 2))
    box(ax, 27, 1, 74, 28, "Navigation tools (NavEnvironment, navigation.py; tools/)", [
        "search_document(query, document_id)",
        "      BM25 over passages and table rows; grants the (document, table) of each hit",
        "read_table(document_id, table_id)",
        "      only a pair that an earlier search granted; rows with evidence ids",
        "calculate(expression)  —  AST-restricted arithmetic (calculator.py); no eval or exec",
        "submit_answer(answer, evidence_ids)  —  1–20 ids returned by the tools; ends the episode",
        "No tool returns correctness feedback."], TOOLS, size=8.6)
    box(ax, 106, 1, 33, 28, "Episode ends (runtime.py)", ["submitted", "max_steps: 10 turns used", "no_tool_call", "backend_error, incl. ContextLimit",
                                                          "→ transcript + submission", "    to evaluation/"], NEUTRAL)
    arrow(ax, (125, y), (90, 29.2), "tool call", rad=0.0, off=(5, -1))
    arrow(ax, (30, 29.2), (36, y), "tool result appended → next turn", rad=-0.25, off=(-14, -3), ha="center")
    arrow(ax, (101, 10), (106, 10), "submit", off=(0, 1.5))
    save(fig, "diagram_agent_architecture.png")


def tool_workflow():
    fig, ax = canvas(14, 5.8, 140, 58)
    title(ax, "Tool workflow: search → read → calculate → submit (navigation contract m0v2-nav-v1)",
          "Typical order of one episode. The model may search and read several tables before it calculates.", 58)
    y, h, w = 27, 21, 31
    xs = [1, 36, 71, 106]
    steps = [("1  search_document", ["query + document_id (first: the index)", "BM25 over passages and table rows", "returns evidence ids,",
                                     "document_id and table_id", "grants that (document, table)"]),
             ("2  read_table", ["document_id + table_id of one", "search result; anything else is", "refused (unknown_document,",
                                "table_not_found)", "returns header, rows, row ids, cells"]),
             ("3  calculate", ["one arithmetic expression", "+ − × ÷ **, abs, round, min, max", "parsed with ast; no eval/exec",
                               "the model must do ALL arithmetic", "with this tool"]),
             ("4  submit_answer", ["answer + evidence_ids", "ids must have been returned", "by the tools", "only the format is validated",
                                   "ends the episode"])]
    for x, (t, lines) in zip(xs, steps):
        box(ax, x, y, w, h, t, lines, TOOLS, size=8.8)
    for a in xs[:-1]:
        arrow(ax, (a + w, y + h / 2), (a + w + 4, y + h / 2))
    arrow(ax, (51, y), (16, y), "need another table: search again", rad=-0.35, off=(0, -6.0))
    box(ax, 1, 3, 136, 15, "Checked only after the episode, by the graders (evaluation/)", [
        "• every operand must have appeared in a table cell that a read showed BEFORE the calculation (cell provenance)",
        "• the calculation must give exactly the submitted answer; the identity grader must prove its operands give the target concept and period",
        "• the cited evidence ids must be exactly the rows of the numbers used"], EVAL, size=8.8)
    save(fig, "diagram_tool_workflow.png")


def training_pipeline():
    fig, ax = canvas(14, 7.6, 140, 76)
    title(ax, "Post-training pipeline: LoRA SFT, then online multi-turn GRPO (src/training)",
          "One training seed per run. No company of the evaluation sets is in SFT or GRPO training.", 76)
    top = 52
    box(ax, 1, top, 18, 14, "M0", ["Qwen3-8B (b968826d)", "4-bit NF4 base", "thinking off"], NEUTRAL)
    box(ax, 24, top - 2, 44, 18, "Stage 1: clean tool-use SFT (sft.py, masks.py)", [
        "1,107 executed assistant turns, 215 tasks, 21 companies",
        "loss only on assistant tokens of the turn (masks)",
        "LoRA r 8, α 16 on 7 projections (~21.8 M params)",
        "AdamW 2e-4 constant, clip 1.0, 3 epochs = 831 steps",
        "last step kept; no evaluation-based selection"], TRAIN, size=8.6)
    box(ax, 73, top, 18, 14, "M2s11", ["SFT adapter", "seed 11, step 831", "start of both runs"], NEUTRAL)
    box(ax, 96, top + 7.5, 43, 8.5, "R1: outcome-only GRPO", ["reward = 1 if VERIFIED else 0;  32 iterations, 30 updates"], TRAIN, size=8.6)
    box(ax, 96, top - 3, 43, 8.5, "R2: outcome + grounding GRPO", ["reward = outcome + 0.5·g;  31 iterations, 30 updates"], TRAIN, size=8.6)
    arrow(ax, (19, top + 7), (24, top + 7))
    arrow(ax, (68, top + 7), (73, top + 7))
    arrow(ax, (91, top + 9), (96, top + 11.5))
    arrow(ax, (91, top + 5), (96, top + 1.5))
    ax.text(117.5, top - 5.5, "R2 replays R1's task sets; only the reward differs", ha="center", fontsize=8.5, color=TEXT_2)

    # GRPO iteration loop
    ax.text(1, 41, "One GRPO iteration (grpo.py, grpo_loop.py): 68 training tasks from 19 companies", fontsize=10.5, fontweight="bold", color=TEXT)
    bw, bh, by = 25.5, 17, 18
    loop = [("1  choose 4 tasks", ["each task once (seeded),", "then revisit by last outcome:", "mixed 1 : all-fail 0.5", ": all-pass 0.1"]),
            ("2  roll out 4 × 4", ["real runtime, tools, guard", "temperature 1, no top-p/k", "batched threaded engine;", "exact per-turn token ids"]),
            ("3  grade + reward", ["verdict.assess (rules v1)", "after the episode ends", "outcome; R2 adds 0.5·g", "(src/rewards)"]),
            ("4  group advantage", ["A = (r − mean) / (std + 1e-6)", "within each task's 4 rollouts", "equal rewards → A = 0", "(no gradient)"]),
            ("5  one policy step", ["−mean A · log π over sampled", "tokens of every turn", "AdamW 5e-5, clip 1.0", "no KL penalty; ratio = 1"])]
    xs = [1, 28.5, 56, 83.5, 111]
    for x, (t, lines) in zip(xs, loop):
        box(ax, x, by, bw if x < 111 else 28, bh, t, lines, TRAIN, size=8.4)
    for a in xs[:-1]:
        arrow(ax, (a + bw, by + bh / 2), (a + bw + 2, by + bh / 2))
    box(ax, 56, 1.5, 83, 12, "Safety checks around the step", [
        "before: recomputed log-probs must match the sampled ones (mean gap < 0.1)",
        "after: KL probe on stratified sampled turns; stop if mean KL > 0.5 or any token KL > 5.0",
        "an iteration with no informative group takes no step"], NEUTRAL, size=8.4)
    arrow(ax, (125, by), (125, 13.5))
    arrow(ax, (56, 7.5), (14, by), "next iteration", rad=-0.2, off=(-12, -4))
    save(fig, "diagram_training_pipeline.png")


def reward_mechanisms():
    fig, ax = canvas(14, 6.8, 140, 68)
    title(ax, "Reward mechanisms (src/rewards): computed only after the episode, from the verifier's assessment",
          "The model never sees the answer or the accepted operands; they enter only these numbers.", 68)
    box(ax, 1, 40, 25, 18, "Finished episode", ["transcript, submission,", "termination", "(task answer and accepted", "operands stay private)"], NEUTRAL)
    box(ax, 31, 40, 30, 18, "verdict.assess (rules v1)", ["VERIFIED: right answer, route", "proven by the identity grader,", "citations exactly the rows used",
                                                         "INVALID: proven wrong / no submission", "UNRESOLVED: not established"], EVAL, size=8.6)
    box(ax, 66, 44, 30, 14, "Outcome reward (outcome.py)", ["1 if VERIFIED", "0 otherwise: wrong, unresolved,", "no submission, step or context limit"], TRAIN, size=8.6)
    box(ax, 1, 3, 72, 34, "Evidence-grounding score g ∈ [0, 1] (grounding.py)", [
        "g = 0   no submission, or a technical failure (incl. ContextLimit)",
        "g = 1   VERIFIED (also for a valid alternative route)",
        "g = 0   nothing cited, or a cited id never shown before the submission",
        "g = 0   no calculation gives exactly the submitted answer",
        "",
        "else     g = m / (n + k − m + e)   if m ≥ 2, else 0",
        "            n  numbers in the calculation that gives the answer",
        "            k  operands of the task's accepted derivation",
        "            m  of the n: an accepted operand with the right sign, shown in a table before the calculation, row cited",
        "            e  cited ids that are no row of a number used",
        "Missing lines raise k − m; invented or wrongly signed numbers raise n − m; padded citations raise e."], TRAIN, size=8.5)
    box(ax, 101, 48, 37, 10, "R1 reward = outcome", ["∈ {0, 1}"], TRAIN, size=8.6)
    box(ax, 78, 3, 60, 30, "R2 reward = outcome + 0.5 · g   ∈ [0, 1.5]", [
        "a VERIFIED rollout gets 1.5; a non-VERIFIED rollout gets",
        "at most 0.5 · g, i.e. partial credit for grounded work",
        "",
        "Both rewards feed the same group-normalised advantage:",
        "A = (r − mean of the 4 rollouts) / (std + 1e-6)",
        "",
        "The task scheduler sees outcomes only, never g."], TRAIN, size=8.6)
    arrow(ax, (26, 49), (31, 49))
    arrow(ax, (61, 51), (66, 51))
    arrow(ax, (96, 53), (101, 53))
    arrow(ax, (46, 40), (46, 37.2), None)
    ax.text(47.5, 38.2, "verdict + transcript", fontsize=8.5, color=TEXT_2, va="center")
    arrow(ax, (73, 18), (78, 18), "g")
    arrow(ax, (85, 44), (85, 33.2), None)
    ax.text(86.5, 38.6, "outcome", fontsize=8.5, color=TEXT_2, va="center")
    save(fig, "diagram_reward_mechanisms.png")


def evaluation_pipeline():
    fig, ax = canvas(14, 6.8, 140, 68)
    title(ax, "Deterministic evaluation and verification (evaluation/)",
          "No model is in the loop: the same transcript always gets the same verdict.", 68)
    box(ax, 1, 38, 24, 20, "Episode record", ["transcript of tool calls", "and tool results", "submission + evidence ids", "termination"], NEUTRAL)
    box(ax, 30, 47, 36, 13, "Reference grader (reference_grader.py)", ["answer parsing, the accepted route,", "cell provenance: a number counts only if a", "table cell showed it before the calculation"], EVAL, size=8.4)
    box(ax, 30, 30, 36, 15, "Identity grader (grade.py, identities.py)", ["exact rational linear algebra over the filing's", "identities: calculation links, member sums,",
                                                                         "roll-forwards; accepts ANY route it proves", "rules v1 (training) / v2.1 (reported)"], EVAL, size=8.4)
    box(ax, 71, 36, 30, 22, "verdict.assess (verdict.py)", ["outcome, process and evidence", "reports kept separate", "", "VERIFIED / INVALID / UNRESOLVED",
                                                           "technical failures and ContextLimit", "→ UNRESOLVED, never a wrong answer"], EVAL, size=8.4)
    box(ax, 106, 44, 33, 14, "Failure codes (failures.py)", ["kinds: tool, evidence, metric, period,", "sign, unit, arithmetic, completion",
                                                             "observed vs suspected"], EVAL, size=8.4)
    box(ax, 106, 26, 33, 14, "Paired comparison (compare.py)", ["episodes matched by task and seed", "task-cluster bootstrap, 10,000",
                                                                "resamples; company-cluster check"], EVAL, size=8.4)
    box(ax, 1, 5, 64, 18, "Replay check (replay.py)", ["re-executes a recorded call sequence in a fresh environment and checks:",
                                                       "the verdict, identifier errors, withheld-number leaks and the context guard",
                                                       "used to verify reference trajectories and the released code"], EVAL, size=8.4)
    box(ax, 71, 5, 68, 18, "Reported metric: VERIFIED on E2 (configs/evaluation.json)", ["44 tasks × 3 rollouts (greedy + 2 sampled) = 132 episodes per model",
                                                                                     "a sound but conservative lower bound: 0 of 10,131 wrong trajectories accepted;",
                                                                                     "19 of 49 valid non-reference routes rejected on one validation set"], NEUTRAL, size=8.4)
    arrow(ax, (25, 50), (30, 53))
    arrow(ax, (25, 46), (30, 39))
    arrow(ax, (66, 53), (71, 50))
    arrow(ax, (66, 38), (71, 42))
    arrow(ax, (101, 51), (106, 51))
    arrow(ax, (101, 40), (106, 34))
    arrow(ax, (13, 38), (13, 23), "re-run", off=(4, 0))
    arrow(ax, (122.5, 26), (122.5, 23))
    save(fig, "diagram_evaluation_pipeline.png")


def main():
    agent_architecture()
    tool_workflow()
    training_pipeline()
    reward_mechanisms()
    evaluation_pipeline()


if __name__ == "__main__":
    main()
