# Experiment: Aligned evidence views

Status: success

Date proposed: 2026-12-14
Owner: PPPC home · multi-view comparison

## Question

At the same feature width, same number of model passes and same number of labels, does combining complementary views of the current evidence improve use of a learned convention under new wording?

## Hypothesis

A source representation can conflate its facts with the side label and listing position. Observing the same evidence under both labelings and both positions, aligning the signs and then averaging might cancel these nuisances better than changing clause order the same number of times. This is a within-text intervention, not a multimodal theorem or a test of independent external evidence.

## Predictions

Main prediction: at width 4,096 the aligned four-view writer and reader beats the four-view clause-order control on complete unseen-wording conflict groups with a positive paired family interval.

Other predictions: aligned views beat one view at full width; the improvement over a single view is also positive after the warmed 32-dimensional projection.

If supported, test whether the information can be distilled into one read on new projects. If not, separate complementary facts from interchangeable re-renderings before adding more views. If inconclusive, use the family discordance to size a fresh confirmatory comparison, not repeat these streams.

## Method

```
change the order and temporary labels of the same two options in a balanced 2 by 2 design
align each evidence vector into original option coordinates before averaging and normalizing
compare four other views that change clause order but preserve presentation and label assignment
always retain the same single-prompt parent prior for this test; vote and combined read are diagnostics
match all other data, learning hyperparameters, dimensions and evaluation gates; restart before test
```

[Joint study methods](../../evidence_width/PROTOCOL.md). Compare only complete groups from independent convention streams. No privileged address, earlier task context or labeled audit anchor. Fix the readout and budget before collecting results. Distinguish evidence fusion from output ensembling.

## Results

[Aligned views and interpretation](../results/2026-12-14-aligned-evidence-views/summary.md). At full width, exchanging the order and binding of the same evidence solved 15/64 complete conflict groups vs 8/64 for four clause permutations. One full view solved 6/64. After learned compression, balanced views solved 17/64 vs 16/64 for a single view. The effect did not clearly carry to that width.

## Verdict

supported: +10.94 percentage points [3.13, 20.31] over the equal-pass clause control, 8 gained and 1 lost. Six families improved, 26 tied, none declined on net. The benefit over a single full view was +14.06 [6.25, 23.44], nine gained and none lost. With the learned width-32 projection it was +1.56 [−7.81, 10.94], five gained and four lost.

## Updated hypothesis

Averaging sign-aligned views can suppress input-coordinate artifacts without changing the number of labels. The separate improvement from averaging the host's answer scores warrants a fresh test with one, two and four views at read time, independently of how many were used while writing. The text-only transformations are not a multimodal result. No deployment.
