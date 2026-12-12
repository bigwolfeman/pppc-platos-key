# Experiment: Self model rehearsal

Status: refuted

Date proposed: 2026-12-11
Date run: 2026-12-11 (America/Chicago)
Owner: PPPC home; CPU-only, separate simulated mechanism study

## Question

With identical observations of the same world, does choosing what to rehearse using *my* prediction errors improve subsequent counterfactual predictions more than choosing with another agent's errors?

## Hypothesis

A good outcome can hide compensating errors in estimates of the environment, one's own action and their interaction. Stable disagreement between a learner's forecasts and evidence reconstructed from waking experience should identify useful rehearsal contexts specific to the learner. Pure task difficulty and another learner's equally large bias should not serve as well under a tight update budget.

## Predictions

Main prediction: the post-rehearsal mean squared error of the predicted contact outcome under unseen command interventions is lower with own-error targeting than with partner-error targeting (paired interval for own minus partner below zero, worlds as units).

Other predictions: own-error targeting improves endpoint forecasts over targeting only final-outcome discrepancies. Correcting the world model improves subsequent action success vs the unrevised learner.

If supported, test learner-specific rehearsal with unknown, distributed biases and no assumed factorization. If not, prefer a simpler replay policy or direct fitting. If inconclusive, test on new independent worlds with stronger identification. A winning control over random sampling matters even if the main comparison passes. No promotion to an LLM claim.

## Method

```
for each independent world, give two learners different equal-size mistaken coefficients
share the same waking records, split-half predictors and proposed scenes; never query the world at night
compare eight transitions of positive replay, random imagination, contrast pairs,
    adversarial failures, boundary pairs, own error, swapped error, endpoint error and self confirmation
use the same regularized update for each; include no update, full waking fit and generator references
test fresh states under all possible actions, then act to reach unseen objectives
pair worlds, not individual commands, learners or dream samples
```

See [frozen protocol](../../reflective_replay/PROTOCOL.md). The 9B studies are separate: no project data, learned LLM weights, paid hardware, claims about brain states or deployment. Report counts, forecast errors, mechanism localization, old successes lost, and signs of self-confirmation. A failed gate invalidates the run. The simulation is an intentionally favorable test of identifiability, not a naturalistic benchmark.

## Results

[Full comparison and reproduction notes](../results/2026-12-11-self-model-rehearsal/summary.md). Local error identified the planted module in 512/512 learners (179 environment, 163 movement, 170 interaction). The mistake was deliberately conspicuous and the intermediate quantities were observed. It was not necessary to infer a hidden representation. Despite identification, own targeting had lower forecast error in 80/256 worlds, higher in 174 and tied in two. It reached 34,184/65,536 goals vs 36,392 with its partner's examples. No model saw fresh outcomes during rehearsal.

## Verdict

not supported. Own minus partner final prediction MSE +0.002671 [0.001582, 0.003700] over 256 worlds, opposite the prediction. The decline relative to the partner matters even though own targeting improved over no update.

## Updated hypothesis

Largest repeated errors may be redundant. Exploratory inspection of the saved indices found 411/512 own selections on one side of zero for the input of the biased coefficient, vs 169/512 with partner choices and 10/512 uniformly at random. Count a selection when all eight values are nonnegative or all nonpositive. Use incoming v, commanded u or the learner's pre-update predicted movement y according to the planted module, for diagnosis only. Proposal pools regenerated from the stored world seeds. One-sided selection is a possible explanation, not a proven cause. Test reversal pairs on fresh worlds. Distinguish a better prior from an effective rehearsal policy; the full log remains the strongest practical baseline.
