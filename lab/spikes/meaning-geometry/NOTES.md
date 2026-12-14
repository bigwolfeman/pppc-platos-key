# Where meaning survives

Exploratory geometry diagnostic locked before inference. No extra model or optimizer steps. The warmed interface compresses 4,096 evidence dimensions to 32. A missing distinction in the correction can reflect weak input representations or a write/read failure. Keep within-family pairwise cosines of the uncompressed and compressed **current** evidence differences, not old examples. No use for test-time decisions or tuning.

```
finish every test decision before computing any cross-query statistic
for each evidence encoder (contextual, meaning and literal), compute 20×20 Gram matrices per stream
use held-out familiar conflicts as diagnostics, never training points
orient each vector to favor the attribute preferred by that project, using the label only in local offline analysis
compare its average cosine with novel wordings in that project, at raw vs compressed widths
report overall signed alignment and count of correct relative orderings per family
```

Only the raw difference between the two candidate options is assessed. No project embedding enters the cosine or ground truth on the measuring host. Geometry of two related views does not prove a model uses this distinction. The diagnostic groups use a fixed synthetic grammar, including field ordering, tags and shared features. A 32-dimensional cosine carries more sampling noise than its 4,096-dimensional precursor; the projection is not proven causal by a change in similarity alone.

## Post-hoc decision decomposition

After the registered comparison, ask whether the rewording improved the correction before thresholding, or whether a larger gain would have helped the incidental control just as much. The preregistered gate and 4× conditions ran only on the rewritten arm. Do not use them to claim rewording helped. Compare all methods at identical strengths offline using released scalars, not the BF16 head. No new training, tuning or rerun.

```
compute correction sign, native + correction, native + calibrated correction, and native + fourfold correction
for each, compare novel, old, agreement and unrelated decisions, and four-correct novel groups
compare project ordering from the unrounded correction alone and signed separation under each rule
compute paired family intervals for verified or perfect rewrite versus incidental edits at each strength
ask what one common positive scalar per quartet could do even with ground truth (non-deployable)
```

## Privileged representation probe

The raw contextual signed alignment was positive on 188/256 novel choices. To interpret that observation, count complete groups and compare a lexical representation on the same calculation. This is **not** an arm in the experiment: it uses two already scored familiar anchors with gold labels and oracle project grouping. No weights are updated, held-out scores replaced or new models run.

```
within each family and input representation, orient the two familiar evidence vectors using their true answers
use each project's own signed mean direction as an oracle-addressed probe for new wording
also try an exactly opposite direction shared with sign reversed between projects
compare the same cosine computation with word counts of the current options and no hidden states
report novel groups and unrelated/agree damage to show what this diagnostic cannot do
```

A probe trained on two opposed anchors may represent little more than a rule that these projects should always disagree. It sees no agreement anchors. It is deliberately evaluated on agreement and irrelevant cases too. Zero evidence ties choose North.

## Is it a switch or just a smaller gain?

The observed calibrated selector chose gain 2 below or at 9.5 absolute native margin, zero above. After seeing this, compare offline predictions from the ideal scalar sum with always using gain 2. Count how often suppression changes the winner. This cannot replace a live BF16 gain-2 condition, but prevents calling a global scale effect evidence of intelligent contextual arbitration.

## Findings and reproduction

Use the [registered archive](../../experiments/results/2026-12-14-new-wording-consolidation/summary.md) with `D=lab/experiments/results/2026-12-14-new-wording-consolidation` from the root. Set `PYTHONPATH=.:src`; `python lab/spikes/meaning-geometry/check.py "$D"` reconstructs `result.json`; `margins.py`, `gain.py` and `probe.py` run the same way and reconstruct their corresponding JSON. These use the same labels as the parent study and have no independent status.

- **Matched strength:** verified vs incidental directed corrections using ideal increments alone were 87 vs 84 out of 128 (difference +2.34 points [−6.25, +10.94]). As standalone action signals they scored 158/256 vs 152/256 on novel cases. The perfect-proposal signal reached 174/256, but as a standalone answer gave 69/128 agreement and 54/128 unrelated choices. Both verified and incidental replay yield 14/64 novel groups under the same simulated calibrated gain (difference 0 [−7.81, +9.38]). Do not attribute the calibrated arm's improvement over native to paraphrasing. Even a separate oracle positive gain per quartet could solve only 23/64 groups using the verified branch and 28 with perfect proposals.
- **Conditional suppression:** 16 agreement and 60 unrelated choices passed the high-margin cutoff; no familiar or novel conflict did. In ideal arithmetic the high-confidence switch changed zero choices versus always using gain two. Actual BF16 heads differed from the ideal gate on two of 640. We did not run a matched BF16 2× arm. The observed lower cost vs 4× is real, but not evidence of successful conditional arbitration.
- **Postscore evidence probe:** signed raw contextual alignment was positive on 188/256 cases and positive on average in 24/32 families. Mean signed cosine 0.0326 [0.0105, 0.0533]; the compressed mean was 0.0867 [0.0161, 0.1560] with positive signs on 167/256 and positive average in 20/32. Fewer positive signs but larger average is consistent with more variable alignments. These numbers do not on their own show information loss. Using the signs as a privileged classifier gave the table below. The query anchors and exact project grouping were **not available to the deployed-style reader**, so comparisons to its performance are not head-to-head tests.

| Privileged probe | Novel / 256 | All four / 64 | Agree / 128 | Other / 128 |
|---|---:|---:|---:|---:|
| Word counts | 112 | 24 | 64 | 63 |
| Raw contextual evidence, 4,096 wide | 188 | 40 | 64 | 62 |
| Warm projection, 32 wide | 167 | 33 | 63 | 63 |
| Raw before paraphrase | 150 | 31 | 64 | 64 |
| Raw before copy | 142 | 32 | 64 | 64 |

The exact per-project probe failed every complete agreement and unrelated group. The familiar anchors come from the held-out audit and are oriented by their known answers. It is a diagnostic of accessible geometry, **not a post-reset learning score**. Strong quartet counts can arise from near-antisymmetric variants with a substantial per-family chance of getting both directions right. Compare like-for-like lexical vs neural, not a nominal 1/16 chance level. No threshold or label chosen here is promoted.
