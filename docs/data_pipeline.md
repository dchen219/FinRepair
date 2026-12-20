# Data pipeline

The training and evaluation data come from XBRL financial statements in public company filings. The task records,
document renderings, identity packs, company lists and episode logs are **not part of this repository**. Neither are the
package parser and task builder that produced them. This page describes what they contain, so the code's inputs are clear.
`examples/synthetic_tasks.json` shows the exact format on a fictional filing.

## Tasks

A task asks for one value that is **withheld**: it never appears in any document the agent can see. It must be derived from
printed lines, for example a subtotal from its components or a change between two years. Task families:

| Family | Question |
|---|---|
| F1 | a total from its components in the same table |
| F2 | a change between two years |
| F3 | a ratio |
| G1 | a total where one component is withheld in the main table and printed in another table |
| G2 | a total whose component is itself a subtotal, which must be expanded |
| G3 | a total where one component is the total of another table |

The G families are the harder, navigation-heavy sums: the agent must find and combine the right lines across tables or levels.

Each task record carries:

- `question` and `documents`: what the agent sees. Documents are content-hashed renderings of the filing's tables, with an
  index document under the navigation contract.
- `answer`, `scale` and `form`: what the answer must be.
- `parts[*].accepted`: the accepted operand sets, which are private labels.
- `withheld_magnitudes`: numbers that must never be shown. `evaluation.replay` checks this.
- `values`: cell provenance, i.e. which table cell prints which fact and period.

An **identity pack** per company lists the filing's accounting identities: calculation links, member sums and
roll-forwards (beginning balance + flows = ending balance). The identity grader proves routes against it.

## Splits and isolation

- Evaluation companies are disjoint from training companies. `training.sft.load_examples` and
  `training.grpo.training_tasks` refuse any example from an evaluation company. The list is passed in and is not stored
  in the code.
- E2, the set used for the reported results, has 44 tasks from 8 companies. None of its tasks or companies appears in SFT or GRPO training.

## SFT data (M2, "clean tool-use SFT")

| Step | Count |
|---|---|
| checked candidate trajectories (scripted reference policy) | 571 (21 companies) |
| outside the training-pool rule (held-out concepts, shortcut-answerable controls) | 348 |
| eligible | 223 |
| admitted: replayed in a fresh navigation environment, VERIFIED, cited ids shown, no withheld number, within the context guard | 217 tasks, 1,117 turns |
| removed: two tasks whose withheld total also appeared as a printed nil line | 2 |
| **M2 training set** | **215 tasks, 1,107 turn examples, 21 companies** |

Every M2 trajectory is a reference route by construction. One example is one assistant turn
(`training.masks.turn_examples`): the prompt is the conversation up to that turn, and the completion is the exact tool
call. Loss falls only on the completion (see [training.md](training.md)).

## GRPO data

68 tasks from 19 companies: the admitted G1/G2/G3 tasks (16 / 45 / 7). All are single-part sums. No evaluation company is among them.
66 of the 68 were also in the M2 SFT set, so GRPO revisits tasks the policy has seen as demonstrations and now has to solve on its own.

## Not included

- the XBRL package parser, the task builder and the renderer (`xbrl_t2*` modules of the private archive);
- the identity-pack builder, including the v2.1 roll-forward rows;
- the mining and repair pipelines that produced repair-SFT variants M3/M4 (not part of the reported results);
- all task files, packs, company lists and episode logs.
