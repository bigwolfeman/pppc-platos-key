# Experiment: Self model rehearsal

Status: planned

Date proposed: 2026-12-11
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
