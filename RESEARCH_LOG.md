# PPPC research continuation log

Read latest dated entries first, then [the technical handoff](docs/reference/continual-learning-handoff.md). This is the decision trail, not a list of every run. The experiment records are authoritative for predictions and results.

## 2026-12-17 · Returns can teach a local gate

[New acquisition](lab/experiments/results/2026-12-17-return-trained-switch/summary.md): 16 comparisons per stream, no new sign labels. 639 → 816/1,024 optimal, 23 → 173/314 reversal pairs, 6.86 pp less mean excess work. Against the same action menu on original wording the unconditionally substituted gate cost 12.85 pp more. Against an explicitly hand-specified rule this entire task is already solved. Don't advocate the learned system for it. [Actionable disagreements](lab/experiments/results/2026-12-17-disagreement-budget/summary.md) supply more labels at eight comparisons but reward advantage is inconclusive. [A single observed plan](lab/experiments/results/2026-12-17-one-observed-plan/summary.md) helped slightly if randomized and centered; 16 complete comparisons beat 32 single outcomes. These are three readings of one study. The local gain did not repay the full rival cost over a short evaluation.

Next investigate conditional activation of a learned gate. Can a controller choose old vs updated gate using only information available before acting? Compare against leaving the old gate alone, global replacement and a direct action learner. Check both errors a gate can fix and errors that no existing branch could fix. Move next to an executable task with more than a few fixed templates; controlled SQL is useful for identification, not evidence of open-ended coding skill.

## 2026-12-17 · Retrospective negative transfer control

[Cross-fitting on an old SQL cohort](lab/spikes/outcome-only-address/NOTES.md) used price differences on **match/violate** during training, then measured **satisfy/do not match**. A cost-weighted mean contrast gave 9.46% excess vs frozen 10.17% and fixed positive 8.79%, no clear gain. The true sign would have achieved 1.62%. This is a closed-cohort analysis, not confirmation. Don't conflate it with the independent prospective trial that directly practices the two troublesome expressions. It is possible to acquire a local correction and still not transfer it to an unseen expression.

## 2026-12-17 · First portable checkpoint

`967cedc` adds [a NumPy-only deployment replay](lab/portable_route/README.md). Exported into a new directory, ran without repository or model dependencies on the import path and checked against earlier sealed outputs. Treat these five chosen families as mechanism illustrations, not new trials. Copy this before leaving the original platform. Raw state coverage is a subset, but the archived predictions include the entire previous evaluation.

Next independent questions locked `2e6d134`, `c57a809`: can return differences supervise a gate without fresh meaning tags; do verified disagreements buy more than uniform labels; and can randomized one-plan logging replace executing a rival? The tiny rehearsal caught an axis bug before main measurement; `deb0b7b` fixed and tested it. No new outcome claims in this entry.

## 2026-12-17 · Next question: can feedback teach addressing?

At `1e296e5` we had a compact gate and two value functions. The gate needs a direction for expressing the current condition. Routing by closeness of whole states is too coarse; supplying the correct branch produced a large gain on the same state. That suggests **freeze both value functions first**. For each independently executed comparison, evaluate which branch would have reduced cost. Train the gate only where it could matter; count uninformative agreements, ties, and both-wrong cases. Do not train with the true sense, counterpart query or a preferred answer unless marked as a privileged comparator. Require a direct policy trained on exactly the same outcomes, an always-one-branch baseline and an oracle ceiling.

Decision sequence: (1) cheap engineering and retrospective learning curves on the archived bank, (2) independent fresh-family test with new calibration and audit examples, (3) transfer to unseen expressions and a domain without a complete handwritten expert, (4) test branch selection vs updating values on cases where existing options are insufficient, (5) measure verification economics and rejection. Change course if a simple rule wins, a gate has little leverage, or an apparent benefit depends on a repeated phrase. A meaningful result is a deployable small mechanism with measured boundaries, not a requirement that our preferred neural design win.
