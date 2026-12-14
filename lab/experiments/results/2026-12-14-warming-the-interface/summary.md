# Warming the interface

**Supported, narrowly.** With a fixed architecture and identical new experiences, pretraining the interface on 16 other task streams improved complete groups from 5/64 to 10/64. Under the ordinary adaptation objective it improved from 9 to 16. These are new projects with new names and domains, but **not** evidence of consistent paraphrase transfer.

| Fast update | Familiar property wording / 32 | Paraphrases / 32 | Single conflicts / 256 | Agree / 128 | Unrelated / 128 |
|---|---:|---:|---:|---:|---:|
| Cold, contrastive | 5 | 0 | 153 | 125 | 128 |
| Warm, contrastive | 10 | 0 | 173 | 127 | 128 |
| Cold, ordinary | 9 | 0 | 161 | 122 | 125 |
| Warm, ordinary | 16 | 0 | 178 | 122 | 128 |
| Warm, association exchanged | 0 | 1 | 91 | 126 | 128 |
| Verified rule in context | 11 | 7 | 187 | 128 | 128 |

## What was trained

Qwen3.5-9B was frozen. The sidecar sees the project and option-body spans in a fixed template. Two shared projections of the layer-15 activations were trained through eight steps of fast adaptation. Their outer training objective decreased from 0.6143 to 0.01934 over 40 steps. That is a fit statistic, not a transfer measure. All prior fast matrices were discarded. Each new stream's shared 32×32 fast matrix was then learned from zero. Only its own 12 verified decisions, no ordinary test prompts or answers, were available to the writer. The reader adds its correction in one prescribed direction at the frozen vocabulary head. This is a small supervised classifier with privileged layout information, not a trained general reasoning module or general language generation. Cold starts share the same unsupervised centering and exact architecture.

## Interpretation

The warmed contrastive reader beat its association placebo by 9 net quartets (+10/−1), +14.06 points [6.25, 21.88]. Warming under ordinary training improved seven and harmed none (+10.94 [4.69, 18.75]). But contrastive updating itself did not win: it lost six complete groups vs ordinary on the warmed interface (−9.38 [−17.19, −3.12]). Ordinary was more disruptive on agreement cases: five formerly correct answers lost and three rescued vs one lost and four rescued for contrastive. Both warmed readers got 428/512 individual choices across all categories. This aggregate hides the trade-off and is not the primary score. There is no deployment. Labels and directions were constrained; claims should not be generalized to real user projects.

[All conditions, raw scores, confidence intervals and replay commands](../2026-12-14-contrastive-project-writes/summary.md). These results come from the same one rental, not a second run. [Machine-readable shared report](../2026-12-14-contrastive-project-writes/result.json).
