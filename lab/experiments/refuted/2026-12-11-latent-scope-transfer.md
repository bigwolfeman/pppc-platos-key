# Experiment: Latent scope transfer

Status: refuted

Date proposed: 2026-12-11
Date run: 2026-12-11 (America/Chicago)
Owner: PPPC home, synthetic mechanism test only

## Question

Can a pre-choice activation correction from previous cases help a frozen reader apply the correct branch of a conditional rule to new cases after the two actions exchange roles?

## Hypothesis

If the host represents which condition is active separately from the associated action, nudging the decision prefix along the historical condition contrast should increase conditional accuracy even with reversed action bindings. Earlier [label steering](../../spikes/decision-tug/NOTES.md) cannot provide this separation.

## Predictions

Main prediction: on reversed bindings, oracle-scoped projection at zero-based layer 15 improves the mean fraction of correct choices across all label permutations vs the unmodified reader, with a paired family interval above zero.

Other predictions: on reversed bindings correct projection outperforms the opposite projection; automatic scope inference plus projection improves over the unmodified reader.

If supported, test a teacher-free gate on fresh families and compare with text before any deployment. If not, test whether explicit text helps and whether the direction encodes action identity rather than scope. If inconclusive, do not scale until a competence control and independent families are available.

## Method

```
freeze 24 synthetic rules and a disjoint smoke family, three distinct actions each
for each rule use two past paired cases (two ordinary, two exceptional) with the original binding
    capture free and explicitly scope-cued states at the last four common pre-choice tokens
    use the two mean cued states to define a one-dimensional condition contrast
for fresh ordinary and exceptional requests, original and reversed actions, all six A/B/C orders
    compare free vs text, oracle projection, wrong projection, matched random and automatic
    test replay identity and run a same-item cued-state replacement as a diagnostic
score constrained argmax; report actual first-choice accuracy, both branches, flips, permutation consistency
```

See [locked protocol](../../latent_scope/PROTOCOL.md). No tuning on outcomes. One 9B, one seed, no fine-tuning, no private inputs. This tests a short-lived intervention, not autonomous learning, and the oracle arm knows the applicable branch, not the displayed letter. Do not count multiple renderings as independent examples.

## Results

[All arms, paired comparisons, controls, timing and reconstruction](../results/2026-12-11-latent-scope-transfer/summary.md). The current binding was stated in every arm. The no-intervention reader was right on 203/288 reversed presentations, the historical projection on 204/288, the opposite projection on 204/288, and the random direction on 204/288. All three interventions gained exactly the same top tie resolved in favor of A. Requiring correctness in all six permutations, all four scored 14/48. Self replay was exact. The explicit textual scope cue scored 270/288 and 37/48 across every order. It fixed 67 mistakes and broke none. It had the same privileged branch information as the targeted projection; neither was a self-generated correction.

## Verdict

can't tell. Projection minus no intervention: +0.35 percentage points [0.00, +1.04] using 24 paired families. The interval is not above zero, and the apparent win was identical under opposite and random controls. Do not promote this write mechanism. This is not evidence of equivalence of all possible interventions.

## Updated hypothesis

Historical free-state centroids identified the branch for 36/48 reversed requests, but moving four pre-choice states along the cued contrast failed to exercise the computation that made the full text cue effective. A readable bit is not necessarily a causal control input at that site. Test [self-cued rule application](../planned/2026-12-11-self-cued-rule-application.md) next before tuning any adapter.
