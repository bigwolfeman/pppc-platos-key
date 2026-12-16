# Common offset or different ordering?

Exploratory examination after both SQLite verdicts were known. Same numerical inputs and answers, different rendering. No confirmation from this replay. Test whether *variation within one style* remains decodable. Re-center using public unlabeled pairs from other streams only. No extra execution, no test scores used to learn transforms, no tuning.

```
for each stream: take the first 1, 8, 32, 128 paired public examples of other streams in order, or all other streams
use old map trained on historical unlabeled inputs and same frozen cost reader
estimate mean change in layer-15 two-view state; subtract from reworded vector
compare to per-coordinate affine calibration on the estimated four facts, and a 4×4 least-squares map, min 8 pairs
compute field correlations and mean-centered R²; compare regret, both-correct and individual optimum; no paid jobs
```

Estimate fact-to-fact calibration from **predicted** paired features, not parsed quantities. 1-pair offset only. Two paired views are still needed for state. Cross-fitted diagnostic consumes unlabeled evaluation covariates from other streams, so the streams are coupled and this isn't the original setting. Inspect immutable recorded standard and rephrased scores for parity before drawing conclusions.

[Replay](result.json). The new selectivity estimate correlates 0.922 with nominal fraction and its within-family difference 0.964 with the real difference. Its absolute error includes a mean bias of +0.470 on scale 0–1. The translated reader solved 0/315. At 32 anchor pairs per held-out stream, common offset solved 86, diagonal slope and offset 116, joint affine 218, standard wording 241. The best anchor count was not monotonic (all 1,488 affine: 206). Thus some information seems preserved, but a single global correction seems incomplete. These are retrospective shared covariates, not confirmations. Frozen weight bank from `ignored/experiment-artifacts/query-e73dedb/trial` and GPU tensors from `results.tar` extracted inside `gpujob/`.
