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

## Candidate ranks, 2026-12-17

Closed data only. How much of V's unreachable mass reflects the local reader choosing the same date as the prior? A single refusal of the prior, when noiseless, would make that date ineligible. This is a *hypothetical* extra-verification setting and not a one-action intervention. Never use an audit label to construct rankings. No claim of viability without the extra feedback.

```
verify all 32 archived bias-off weight hashes and first-choice identity; rebuild probe-only B from the earlier logged bits
rank all 4 options from archived candidate logits, ties ascending by index
fix both policies: local alone and prior B followed by local ranks excluding B (no repeated guesses)
then on the saved answers tabulate full rank, rank given prior miss, and next unique option after B
compare against 1/3 success on a random distinct second option; count extra verification jobs needed
```

[Rank histograms](ranks.json) per block and regime, rank one first. `all`: original candidate ranks; `miss`: those counts on a prior miss only; `distinct`: prior removed from ranking; `duplicates`: local top action repeated a wrong prior. All 315,392 local top choices across four conditions matched. Training feedback corruption does not affect the assumption of **clean** hypothetical refusal at test.

| Practice | Prior misses (extra checks) | Correct at ranks 1 / 2 / 3 / 4 on misses | Repeated bad prior | Hits on first distinct alternative |
|---|---:|---:|---:|---:|
| Balanced |59,096|26,168 / 13,873 / 10,526 / 8,529|10,519|30,658|
| Noisy balanced |59,080|23,412 / 14,550 / 11,608 / 9,510|11,890|28,372|
| Skewed |27,648|10,066 / 8,844 / 5,886 / 2,852|10,075|14,894|
| Noisy skewed |28,304|9,642 / 8,705 / 6,394 / 3,563|9,975|13,962|

In clean skewed jobs a prior-first system with reliable rejection and exactly one distinct retry would recover 14,894/27,648 (53.87%) vs 9,216 expected by picking uniformly among three remaining options. The resulting 66,094/78,848 accepts exceed the prior two-policy ceiling of 61,266 **only because the menu and information changed**. A single extra fallback is worth less than a correct action when the additional attempt costs over 0.539 successes on average. No claim about silent production failures, probabilistic acceptance or per-user value. Confirming failure before routing is different from predicting it.

## Price and reliability of replacing the answer

Analytical sensitivity only on the same cases. Let B be prior hits, M misses, F recoverable misses with the first distinct candidate. A separate verifier incorrectly rejects correct outcomes at rate r and approves mistakes at rate a, independently of candidate rank given correctness. Run the distinct alternative exactly once on a rejection; it **replaces** the prior. First verification costs v per request, retry costs c per rejected request, measured in units of one correct response. Do not subtract costs already present in both arms. If the response is naturally observed use v=0; otherwise include the additional checking cost. For an equally priced uniform retry use F=M/3. There is exactly one correct output.

```
expected fixes = (1−a) F; expected spoiled = r B
paid retries = (1−a) M + r B
net = fixes − spoiled − c × retries − v × (M+B)
```

Evaluate symmetric rates 0, .05, .10, .20 and .30 and separate .10 cases on each side; c=.25,v=0 and v=.05. Report break-even r for a fixed .10 false approval rate, not a chosen operating point. These probabilities are hypothetical, not measured error rates. Retry and replacement are only appropriate for reversible sandbox actions.

[Machine-readable sensitivity](prices.json) rows: false refusal, false approval, expected retries, conditional fallback net (no check fee), same with .05 fee, uniform fallback net (no check fee). On clean-training skew with 10% false approvals and a retry priced at .25, the refusal rate among correct outcomes must be below **11.22%** with no added fee, or below **5.06%** at .05 per check. At symmetric 10% error the two nets are +783.8 and −3,158.6 per 78,848 presentations. At the same rates the free-check uniform fallback loses 4,326.4. This is a sensitivity calculation, **not** evidence that any actual verifier meets those limits. If errors correlate with action ambiguity, use conditional rates on recoverable vs unrecoverable misses rather than the independence assumption.
