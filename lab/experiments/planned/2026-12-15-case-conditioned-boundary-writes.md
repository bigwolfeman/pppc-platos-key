# Experiment: Case-conditioned boundary writes

Status: planned

Date proposed: 2026-12-15 UTC
Owner: PPPC home · decision boundaries

## Question

When exactly the same actions trade places as the correct answer, does separating the shared preference from the case-specific write improve both decisions after a restart?

## Hypothesis

In the [retrospective reversal check](../../spikes/banking-reversals/NOTES.md), replacing the four-view corrections by their within-pair average changed 1/38 choices. A bilinear update can fit common action preference without using the difference between cases. Differencing two verified cases in the update should remove a shared term, but a contextual option representation might already encode that term. This deserves a controlled test rather than extrapolating from the retrospective pairs.

## Predictions

Main prediction: the decomposed writer beats the ordinary writer on the fraction of unseen reversal pairs where **both** decisions are correct with a single prefill, with a paired interval above zero across independent policy families.

Other predictions: exchanging the new case-dependent term within each reversal pair after sealing decisions hurts complete pairs; the deployed decomposed reader beats the action-text-only comparator on complete pairs.

If supported, test the cost of maintaining the distinction over policy changes. If not, check whether the frozen features can separate the two cases before fitting more weights. If inconclusive, size a new sample using distinct independent rule families and discordant pairs, not extra views of the same situations.

## Method

```
lock an independent public simulator, official feedback boundary, family split, blind pair generator and budget before measurement
obtain historical proposals and scores without reading hidden state; pair only equal available actions in the same regime
include same-winner controls; keep unpaired experiences and all same-winner test items in collateral reporting
canonicalize action orientation, balance names and order, verify byte-identical choices within test pairs
for each stream use exactly the same verified examples, steps and one-view parent margins in both writers
    ordinary: update from full e tensor-product c features, using the prior study's ordinary binary loss
    decomposed: fit a shared preference and learn a case part on differences of two matched feature products
    action-only control: learn from the current two action strings with no case features and add the same parent margin
serialize only parameters; after restart score one case per decision without its partner, policy identity, notes or examples
freeze all outputs before joining test rewards; only then exchange the logged case-specific terms analytically
report paired task changes, complete pairs, constant-winner harms, whole-stream reward and fixed-policy ceiling
```

The difference term is a *training* contrast; paired inference is not allowed. For a matched pair with opposite outcomes, the difference in oriented corrections is proportional to the inner product of the write with the difference of the two feature products, not the difference of actions alone. Include a prior-only readout, fixed strategies and an inverted preference control. No synthetic reward assumed from swapping fields; if the simulator cannot verify a counterfactual it is not a teaching pair. Qualify support on training data before the GPU. Seal the precise feature split, losses, data, seeds, gates, analysis, family count, resource cap and stop conditions separately before execution. No reuse of the 19 diagnostic pairs as a blind confirmation.
