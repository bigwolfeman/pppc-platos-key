# Experiment: Latent scope transfer

Status: planned

Date proposed: 2026-12-11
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
