# Experiment: World-paired decision learning

Status: refuted

Date proposed: 2026-12-16 UTC
Date run: 2026-12-16 UTC
Artifacts: [results/2026-12-16-world-paired-learning](../results/2026-12-16-world-paired-learning/tables.md)
Owner: PPPC home · decision boundaries

## Question

Can practice that changes one observable constraint and holds both candidate descriptions fixed teach a reader **when to reverse** its choice, rather than just increase its preference for a generally good option?

## Hypothesis

[Structured transfer](../successes/2026-12-16-structured-versus-latent-readouts.md) improved reward but rarely solved both decisions on opposite-winner pairs; [exploratory action lookup](../../spikes/candidate-familiarity/NOTES.md) outperformed it. Paired situations supply a difference of outcome differences that cancels any constant action bias. This alone cannot determine absolute payoff gaps, so retain a mean term and separately evaluate it.

## Predictions

Main prediction: training on matched within-action changes improves the fraction of both decisions correct on held-out, verified opposite-winner pairs vs training on two independently sampled worlds at the same verification budget.

Other predictions: the effect transfers to unseen numerical action descriptions; centering both features and payoffs within each pair of worlds adds value over ordinary regression on the same actions and situations.

If supported, test on a new representation. If not, identify whether the public state suffices for the task using an exact model before more learned representations. If inconclusive, check how often the intervention actually changed the better decision and whether the attainable headroom warrants another test.

## Method

```
qualify a public executable environment with controllable constraint and a known single-action fork
separate whole families and candidate identities into translation, practice, and test roles before outcomes
construct legal paired worlds differing only in one constraint; include unchanged-winner worlds too
charge all verification including unsatisfactory attempts and retain both action outcomes; no outcome-based selection in practice
separate effects of matched sampling and within-action loss by fitting the same reader on the same outcomes
commit one prediction per world independently, before revealing grades, no paired option at read time
report both-correct on verified reversals, false reversals, profit regret overall and reference ceiling on all worlds
```

CPU and exact features first. Include unconditional action ranking, fixed routine, direct interaction calculation and supervised ceiling. No access to the other world's true action, outcome or selection stratum at inference. Before measurement specify exact task schema, action identities, split and counts, pre-outcome draw rules, equal-cost control, model, bootstrap unit, gates and stop rule. No spend launched or requested in this plan.

### Execution lock · 2026-12-16 UTC

Predictions above are unchanged. This lock fixes the schema before any measurement of the study. Full protocol, split, controls, gates and pseudocode: [lab/world_pairs/PROTOCOL.md](../../world_pairs/PROTOCOL.md). Code and fixtures are committed first; the design-selection stage and a disjoint smoke run precede the trial.

- **World change.** Starting cash only, through the unmodified Farm generator and executor (SelfImprove-Bench `569438708d3de1989ba9cbcd0667bf79d2cc5d30`, pinned). First-action forks use two crops eligible at lean cash, drawn uniformly before outcomes; every later decision follows one fixed continuation. Profit is the executor's, never a stale reference. A third world with 25 percent more cash than the ample world measures false changes.
- **Main prediction, made concrete.** Compared arms: matched centered reader vs independent-worlds centered reader, same ridge, same practice cost (four plays per slot) and the same action triples; only whether the second world is the same family differs. Measure: both decisions correct on held-out verified reversals in fresh synthetic families, 24 practice slots, 32 whole-stream units, paired interval over streams.
- **Controls.** Unconditional action ranking (cannot reverse), the continuation priors, four closed-form expert heads, the best scripted head chosen on practice, ordinary-regression versions of both samplings, privileged ceiling.
- **Realistic vs synthetic.** Synthetic numeric families are primary. Official-catalog families (real crop table, fresh seeds) and a larger farm shape are separate strata, read by readers trained on synthetic small families only.
- **Stop rule.** Failed gate: fix and rerun from the failed stage. The verdict does not depend on any other result; a null result leaves the follow-up on supervision versus context features for a separate planned file.

## Results

Counts, contrasts and all strata: [tables.md](../results/2026-12-16-world-paired-learning/tables.md); machine-readable [result.json](../results/2026-12-16-world-paired-learning/result.json) and per-pair [rows](../results/2026-12-16-world-paired-learning/rows.jsonl.gz). Practice plays: [practice_outcomes](../results/2026-12-16-world-paired-learning/practice_outcomes.jsonl.gz). Stage receipts and the calibration table ([design.json](../../world_pairs/design.json)) are committed.

Run: commit `fa9a66c` code, one trial, 32 independent streams, 8,312 test pairs, 9,216 practice and about 100,000 test plays through the unmodified official executor. Design chosen by the locked rule from six candidates (calibration seeds only): 100 vs 1,500 cash on 16 plots (6.25 vs 93.75 per plot), continuation by return per day. Gates passed: engine forecast equals executor profit on every play, altered cash seen by the executor, roles disjoint, deterministic rebuild equals the sealed digest, predictions sealed before any test play. One smoke attempt failed at grade because a placeholder column of the swap diagnostic entered the counts; fixed in `fa9a66c` and the disjoint smoke rerun from the start before the trial.

Synthetic fresh numeric families (the main stratum), 4,734 pairs, 4,664 with a verified winner in both worlds, **939 verified reversals** (21 to 41 per stream) and 3,725 stable pairs:

| reader | both right on reversals | both right on all verified | false reversals (stable) | regret |
|---|---|---|---|---|
| matched centered (paired learning) | 262 / 939 | 3,414 / 4,664 | 381 / 3,725 | 0.0513 |
| independent-worlds centered (main control) | 281 / 939 | 3,461 / 4,664 | 374 / 3,725 | 0.0493 |
| matched / independent ordinary regression | 276 / 284 | 3,420 / 3,477 | 398 / 378 | 0.0523 / 0.0502 |
| unconditional action ranking (matched data) | 0 / 939 | 3,412 / 4,664 | 0 | 0.0521 |
| scripted expert heads 0, 1, 2, 3 (no practice) | 479, 526, 474, 471 | 3,359, 3,314, 3,343, 3,363 | 626 to 679 | 0.068 to 0.072 |
| scripted head chosen on practice | 353 / 939 | 3,281 / 4,664 | 473 | 0.0755 |

Main contrast: matched minus independent, centered, 24 practice slots, both right on reversals: 262/939 vs 281/939, **-0.020 [-0.067, +0.028]** over 32 streams. Pair tally: 63 only matched, 82 only independent, 199 both, 595 neither. Across practice sizes 6, 12, 24, 48 the difference was +0.021, +0.014, -0.020, +0.018, each interval containing zero. The within-action centered fit scored below ordinary regression on matched rows (-0.015 [-0.029, -0.003]), descriptive.

Context swap (matched centered, synthetic reversals): ranking with the partner world's cash changed 610 of 1,878 decisions and produced the partner winner on both sides in 262 pairs; the reader does use cash. False changes: it flipped 94 of 4,655 stable hi-vs-hi+25% pairs.

Strata read by readers trained on synthetic small families only. Official crop table (real, 1,223 reversals): matched 301, independent 340; expert heads 899 to 976; per-world accuracy 0.53 vs scripted 0.86 to 0.89 and action-only 0.41. Larger farm (273 reversals): matched 94, independent 86, expert 106 to 138.

## Verdict

**can't tell**: matched minus independent worlds, both decisions right on verified reversals, -0.020 (95% paired stream interval -0.067 to +0.028; 262 vs 281 of 939). Whole stream is the independent unit; the interval excludes both a gain of 0.03 and a loss of 0.07. There is no sign of a matched-sampling advantage at any practice size.

What this does not support: the matched design improving the reader. What it also shows: at 24 slots the learned reader's both-right on reversals (0.28) is well below the fixed expert heads (0.50 to 0.56) and its overall verified accuracy equals unconditional action ranking (3,414 vs 3,412 of 4,664). Reversals it gets right are paid for by false reversals on stable pairs. Cash-aware learned readers were not needed to match action ranking here, and scripted estimates were better on reversals but not on regret. Limits: one game, one design chosen to avoid scripted ceilings (best scripted both-right 0.49 on calibration), one linear context feature identified from two cash levels, ridge readers only, one continuation rule, 24 slots primary. The head chosen on practice scored worse than any fixed head, so "strongest scripted control" here is the best fixed head, picked after seeing test counts and therefore optimistic for the control. Not an official benchmark score.

## Updated hypothesis

Paired sampling of cash did not teach reversals to this low-capacity reader. A guess, untested: with two cash levels only a linear cash term is identified, while a reversal depends on how cash interacts with plot filling, which the scripted estimates encode. The next question is whether outcome supervision adds anything once a closed-form estimate exists: [Supervision versus context features](../planned/2026-12-16-supervision-versus-context-features.md).
