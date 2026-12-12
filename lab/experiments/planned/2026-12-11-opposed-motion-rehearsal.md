# Experiment: Opposed motion rehearsal

Status: planned

Date proposed: 2026-12-11
Owner: PPPC home; synthetic CPU study only

## Question

Can deliberately rehearsing an opposing movement improve prediction over repeatedly selecting the largest estimated errors, with no extra observations?

## Hypothesis

The first [experiment](../refuted/2026-12-11-self-model-rehearsal.md) diagnosed the biased module yet selected one-sided inputs. A learner can confuse a constant offset with an incorrect response to an input if the input stays near a single extreme. Pairing sign-reversed trials should separate these explanations.

## Predictions

Main prediction: own top four proposals each paired with a reflection yield lower fresh intervention MSE than own top eight, with the paired interval below zero, using the shared reconstruction.

Other predictions: reflected own beats reflected uniform selection; reflected own beats top eight even when all overnight reconstructions start at the learner's biased prior instead of the nominal coefficients.

If supported, distinguish diverse coverage from specifically repairing the learner. If not, reject this symmetry rule here. If inconclusive, use new worlds with explicitly varied bias size and observability. Report all controls even if the direction is unfavorable.

## Method

Use the [original dynamics, sample sizes, evaluation and paired bootstrap](../../reflective_replay/PROTOCOL.md) but 256 **new** worlds with seed 20261212 instead of 20261211. Disjoint smoke seed 17102. No future observations at night. Prior for the primary reconstruction and its split halves: nominal population coefficients. Repeat every budgeted method with the learner's own prior for all three fits; this is a prespecified sensitivity check, not the primary outcome.

```
rng: same three child streams; draw a permutation of the 512 proposal indices from the night child
score by the same signed split-half discrepancy across modules as in the first experiment
own eight: top eight unchanged
own reflected: top four, each with (-v,-w,-u,-p,goal); rerun the internal model, do not negate its outcome
own repeated: the same four, each twice (intentional duplicate dose control)
own plus random: same four plus first four other indices in the random permutation
uniform: first eight random proposals; uniform reflected: first four and reflections
observed reference: all 64 examples fitted around learner with penalty 2; also report full reconstruction and base
compare on fresh scenes under every command, group both learners within world before inference
```

Use the identical selected rows for comparisons within a reconstruction condition where indicated. Check opposite pairing, distinct eight rows except intentional duplicate control, evaluation separation, finite fits and fixed denominators. No successful-only subsampling here. A paired advantage tests this intervention, not unique causality of sign reversal: it also changes coverage. No additional search on these worlds.
