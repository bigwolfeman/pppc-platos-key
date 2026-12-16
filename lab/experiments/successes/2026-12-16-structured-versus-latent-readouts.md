# Experiment: Structured versus latent readouts

Status: success

Date proposed: 2026-12-16 UTC
Owner: PPPC home · operational state

## Question

Can a compact learned translation of language-model states into verifiable facts recover the advantage of structured input when learning action values from very few comparisons?

## Hypothesis

[Early acquisition](../refuted/2026-12-16-normalized-early-acquisition.md) separated label selection from how a model uses the labels. The numerical reader reached more references than a raw high-dimensional probe on identical uniform observations. If the high-dimensional representation merely needs a better basis, a mapping learned on disjoint unlabeled-for-reward situations might help. A cheap parser may already provide the input more reliably.

## Predictions

Main prediction: a state-prediction bottleneck improves held-out executed reward over an equal-width random projection with uniform practice and the same frozen encoder, paired stream interval above zero.

Other predictions: the bottleneck reader improves over unprojected activations; swapping the inferred situation between matched opposite-winner cases reduces reward relative to each case's own inferred state.

If supported, test the bottleneck under a second task schema. If not, use native typed fields wherever possible and test whether language adds value on decisions lacking such fields. If inconclusive, check how many predictions and physical outcomes actually changed before adding samples.

## Method

```
qualify public tasks with verifiable state, recurring operations, variable constraints and executable scoring
learn a low-dimensional state map using public observations in separate source worlds with no test or reward labels
lock parent, layer, map, equal-width controls and parser; avoid comparing an oracle to a noisy learned extractor alone
collect one uniform alternative to a baseline and actual verified outcome gaps on practice tasks
train identical detached action readers on direct fields, inferred fields, random projection and original activation
seal choices before execution; report signal accuracy, task reward and causal case swaps separately
```

No investment is authorized by this plan. Before measurement lock a fresh workload, stream split, action sets, matched privacy and verification boundaries, budget, fit and control details, seed count and statistics. This concerns acquiring a new decision, not preserving previous skills. Do not claim cost effectiveness without comparing direct structured input with no language-model calls.

### Execution lock · 2026-12-16 03:55 UTC

[Detailed study](../../state_map/PROTOCOL.md). Test the representation mechanism on the pinned public game first, not a claim about unrestricted work. Same first prediction. Use crossed known-action pairs within each held-out stream for the second secondary diagnostic, not counterfactual labels in the reader. Earlier practice prompts and activations may teach observable quantities only. No feedback from any earlier evaluation case. One small separately capped extraction, no parent training.

## Results

[Tables, field diagnostics, replay and costs](../results/2026-12-16-structured-versus-latent-readouts/summary.md). The 17-coordinate translator beat matched random width and raw frozen activations. Of 512 new trials, 50 reached the reference vs 23 random and 33 full. With the exact parser 49 reached it, but 204 vs 84 scored as highly as the best available plan and the parser had higher mean profit. Swapping estimated context on opposed-winner pairs changed only 142 of 5,310 choices; the original contexts did not improve them. This failed secondary prediction matters.

## Verdict

supported — learned minus random +0.03337 mean relative score [95% paired stream interval +0.01089, +0.05573]; 263 improved, 186 worse, 63 tied over 512. Also +0.02509 [+0.00822, +0.04256] versus raw features. The map makes a useful linear prior, not demonstrated recovery of the causal state. It had additional public feature supervision, not just eight labels from scratch.

## Updated hypothesis

Train an operational basis without rewards when observations are plentiful, but expect transfer to depend on repeated action identities. Before another schema, isolate how well it handles new candidates and matched cases with genuine reversals. If exact action data exist, use them directly.
