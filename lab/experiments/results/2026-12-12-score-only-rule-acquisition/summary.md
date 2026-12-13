# Score only rule acquisition

**Supported within this controlled run, not blind confirmation.** A rule list learned from serving observations and a binary score got 76/84 hidden cases right, compared with 24/84 for the five-nearest control. It fixed 52 decisions and broke none versus that control: +61.90 percentage points [41.30, 79.55]. It preserved all 94 fully specified decisions. All eight hidden misses were transfers in the last window.

The deterministic actor reads the public documents, calls the simulator tools and carries out the workflow. The learner chooses among hand-designed predicate types and action priors; it does not invent the domain or perform language understanding. A miss excludes the action tried, while a success helps reject overbroad alternatives. Working memory is the serialized rule list. The full singleton history remains available offline. A coordinator saw an L1 source comment while checking the document API **after predictions but before any scored decisions**. Separate implementers built the learner and the controls from the visible schema and docs, without the comment. The [prerun disclosure and protocol](../../../score_memory/PROTOCOL.md) limit L1 to an engineering result. This is neither a language-model leaderboard entry nor an evaluation of the upstream text-RAG method.

## Held-out outcomes

| Tier | Policy | Hidden | Fully specified | All | Fixed / broken vs manual | Final active / history | Final snapshot bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| L1 | Manual only | 0/84 | 94/94 | 94/178 | — | — | — |
| L1 | Five nearest | 24/84 | 73/94 | 97/178 | 24 / 21 | 336 / 336 | 74154 |
| L1 | Cumulative rules | 76/84 | 94/94 | 170/178 | 76 / 0 | 4 / 336 | 385 |
| L1 | Failures only | 34/84 | 67/94 | 101/178 | 34 / 27 | 3 / 148 | 283 |
| L1 | Discounted rules | 66/84 | 89/94 | 155/178 | 66 / 5 | 4 / 336 | 406 |

Active = exceptions, or the complete set of retained observations for the nearest baseline (five consulted per item). History = retained singleton decisions, not the number of all serving tasks. The final snapshot is serialized JSON, not a model token count or the training archive. Categorical exception lists may grow.

## Paired windows

Left minus right: `rules` vs `nearest`. These are chronological windows of one fixed stream per tier; the learner is not told the window.

| Tier | Window | Hidden left | Hidden right | Fixed / broken | Fully specified left | Fully specified right |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 1 | 16/16 | 6/16 | 10 / 0 | 25/25 | 18/25 |
| L1 | 2 | 24/24 | 4/24 | 20 / 0 | 23/23 | 17/23 |
| L1 | 3 | 20/20 | 6/20 | 14 / 0 | 22/22 | 17/22 |
| L1 | 4 | 16/24 | 8/24 | 8 / 0 | 24/24 | 21/24 |

## Other contrasts

| Paired difference | Percentage points [95% window interval] |
|---|---:|
| `l1_fully_specified_rules_vs_failures` | +28.72 [19.57, 37.50] |
| `l1_hidden_rules_vs_docs` | +90.48 [73.91, 100.00] |
| `l1_hidden_rules_vs_nearest` | +61.90 [41.30, 79.55] |

## Audit and reconstruction

Upstream [ServeLearnBench](https://github.com/Infini-AI-Lab/ServeLearnBench/tree/57aa919b5ae71d60c38a7ed559262447406f1e8b) runner, tools, stream, category definitions and scorer unmodified. Actor replaced with a deterministic program. Official fingerprints checked, synthetic integration passed all three tiers, one frozen snapshot per block, one attempt per task per condition. No test feedback or privileged labels reached the learner. All 15 processes together: 5,744 serving and 5,580 test episodes, 157,914 simulator tool calls excluding finish, 2,079 seconds summed process elapsed time with up to three concurrent streams. No paid model or GPU calls. Identical predecision test tool observations checked across conditions; zero rejected or failed tool calls. This includes the separate discounting study. Do not count shared comparisons as independent confirmations. The 95% paired bootstrap resamples four entire windows here, not 84 independent training runs. Intervals are sensitive to the mix of windows and do not quantify generalization across environments.

Predictions `0f65ad7`, source `e705ddb`. [Manifest](manifest.json), [block and arm checks](cells.json), [held-out rows](rows.jsonl), [all scores and paired counts](result.json). To replay both studies without a benchmark install: `python -m lab.score_memory.run mode=verify root=lab/experiments/results/2026-12-12-score-only-rule-acquisition`. The optional [raw audit](audit.py) takes the `ignored/score-memory` folder as its argument. That local-only folder is archived at `ignored/experiment-artifacts/score-memory-e705ddb/results.tgz`, SHA256 `4beb05fdcb0bfc003a6b97d7e9e471c0424f0d9f6bed9f790810aa740aebd870`. Content hashes check consistency, not third-party authenticity.
