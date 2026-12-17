# Is there a useful tail of exceptions?

Exploratory analysis on the [closed single-bit test](../../experiments/results/2026-12-17-one-bit-intercept/summary.md), not a new population. [Base-rate sensitivity](../learned-base/NOTES.md) found that always intervening can harm frequent cases more than it helps the others. Question: are **confident disagreements** worth applying? Avoid different evidence on the two sides. No new model calls or learning on held-out observations.

```
recover the archived eps1_zero policies (failure-aware without global intercept) and their chosen-action receipts
reconstruct a context-free baseline solely from their uniformly randomized exploration subset
for each activation read candidate C = argmax of the old local score, and constant B = best estimated hit rate
allow C to override B iff C differs and its score minus B's score exceeds a fixed margin
compare the exact same realized disagreements under an equal-count uniformly random override in expectation
check whether earlier logged feedback can forecast the realized gain of this test plan
```

## Locked diagnostic choices · 2026-12-17

Use `lab.bias_stream` and full 616-step snapshots, same 32 assignment blocks, all 16 coupled replicas, raw single-view pre-head. Use only the randomized epsilon draws `u0<0.1` in the actor's log for B. Estimate each action's success by `(1+yes)/(4+trials)`; no samples means 1/4. This is **not** the adaptive base-rate learner in the earlier spike and it incurs no extra calls. No action-label or category fields used in computing B or C. Ties go to the first maximum. Fixed thresholds 0, 0.5, 1, 2, 4, 8 in logit units; **no selection of a winner**. Score = logit difference, not predicted net benefit. Report acceptance of overrides (number applied), beneficial and harmful changes, residual wrong-to-wrong, per-arm rare/majority hits and misses, and how often B actually learned the dominant action. For each stream and replica the expected net gain under random acceptance is applied count times the overall signed gain divided by all disagreements (0 if none). Do not use that expectation to choose what to deploy.

For a separate diagnostic of *prequential* feedback, condition on each request's proposed action and baseline from past data only, before the current feedback. Reconstruct the same bias-off learner from the archived one-bit log and verify the randomized behavior actions, plus final weight and greedy test choice parity. Estimate net correctness of each threshold over **all practice arrivals** via inverse propensity weighting for differences: on selected overrides, count returned positive for logged C divided by `0.925` minus returned positive for logged B divided by `0.025`, else zero. Contrast with realized prequential gain, measured offline only. With 10% independent bit flips compare this estimate to the difference of observed success probabilities, 0.8 times true difference. Record variation by block. This is a highly variable lagging estimate of past proposals, not an estimator of a particular fixed future checkpoint. No access to other responses while making decisions. Require exact candidate and receipt replay, independent no-randomization baseline, and preservation of all counts; no more than one paid bit per arm and no new verification. Report all thresholds even if no overrides. No confidence gate justified from looking at the closed curve alone.

## Observations · 2026-12-17

[All conditions](tables.md) · [per-block counts](result.json). The first run stopped on a broadcast mismatch while verifying the bit-flip mask. After correcting the replica axis, all chosen actions, feedback bits, final weights and final greedy decisions reproduced exactly. Data order: 32 blocks × six listed cuts × four strata (balanced, balanced noisy, skewed, skewed noisy) × `[applied, helped, harmed, correct, other_correct, prior_matches_mode, expected_uniform_gain, IPS_gain, practice_true_gain]`. “Other” excludes the designated modal deadline; balanced has only 20 vs 19 categories per slot, so the modal label there is not very meaningful. The baseline at read time is greedy and deterministic given earlier epsilon probes.

On clean skewed jobs the probe-only prior found the mode in 128/128 workspaces. None of the six cuts beat using that mode alone. With gap above 4, 5,068 applied overrides recovered 1,427 infrequent cases but spoiled 2,612 frequent cases. Better than same-count random selection (−1,185 vs −1,506 expected), yet still harmful. With gap above 8 only 16 decisions changed, too few for a meaningful safety claim. In balanced conditions nearly every disagreement helped *on average*, not individually: all 59,757 disagreements contain 26,168 fixes and 11,180 regressions. At threshold 2 this became 3,402 vs 355, at substantially lower coverage. The practice estimator had the right aggregate sign for the broad policies but large variation at block level. The same gap is not interchangeable across prevalence regimes. No gate here is validated for deployment; scores were already exposed. The next useful discriminator is **decision-specific opportunity** rather than confidence alone. Compute an upper bound on how often the two proposed actions can be profitably switched before attempting to fit another classifier.

## Opportunity accounting · closed diagnostic

Before adding a learned guard, identify the maximum attainable improvement. Let `B` be the greedy prior estimated only from the actor's logged exploration bits and `C` its activation prediction. On a disagreement count a win `W` where only C is right, a loss `L` where only B is right, and a tie `T` where both are wrong. An ideal guard can reach at most `correct(B)+W`, and no guard can fix `n−correct(B)−W` of B's errors. If a guard admits fractions `s` of wins and `f` of losses its improvement is `sW−fL`. When `W>0` and `L>0`, a strictly positive gain requires `f/s < W/L`. Neither high absolute coverage nor frequent correct routing on ties guarantees this. At `s=0.5` report the maximum number of harmful interventions (strict inequality, round down); this is an oracle bound, not an implementable selector.

```
use observed zero-cut actions only; ties with identical scores but different decisions are excluded by that fixed rule
check prior-only and always-local totals; compute ceilings for each regime and aggregate counts at all fixed cuts
never use these oracle counts for action selection or claim a new test
```

[Bounds](bounds.json): 10,066 wins vs 22,690 losses in 40,263 clean skewed disagreements. At most 61,266/78,848 correct using these proposals; 17,582 errors remain outside the menu. If exactly half the wins are retained, accept at most 5,032 losses for a positive return, about 22.2% of losses. The existing >2 threshold captured 4,819 wins but accepted 10,072 losses. In other words, about twice as many damaging changes as break-even at that coverage. Rounding in `bounds.py` defines the integer half as floor(W/2). Aggregates condition on the same 616 held-out requests under different simulated preferences.
