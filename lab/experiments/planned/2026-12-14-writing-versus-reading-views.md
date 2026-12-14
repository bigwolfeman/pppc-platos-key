# Experiment: Writing versus reading views

Status: planned

Date proposed: 2026-12-14
Owner: PPPC home · prospective follow-up

## Question

Can the gain from complementary views be consolidated at write time, so a frozen reader can use it on new wording with one ordinary forward pass?

## Hypothesis

In the [aligned-view pilot](../successes/2026-12-14-aligned-evidence-views.md) the multi-view writer and reader changed together. Reversing incidental output names while aligning evidence may suppress shortcuts in what is written. But the original prompt may still activate those same shortcuts in the reader. Only the write-only arm tests whether the new ability can persist without extra inference.

## Predictions

Main prediction: four aligned presentations at write time with single-view reading beat one at both stages on complete novel conflict groups at the same single-view parent prior, positive paired interval across independent streams.

Other predictions: four-read/single-write beats one at both; averaging two exchanged label assignments at both stages beats averaging two listing orders at equal cost.

If supported, test single-pass retention as new projects are added, measuring interference and effective write rank. If not, separate coordinate alignment at read time from what is stored, then test distillation. If inconclusive, plan more independent domains from the observed family discordance; do not repeat audit items.

## Method

```
lock fresh project pairs with unseen expressions, same-answer probes, irrelevant tasks and new response names
cross one vs four aligned views while writing with one vs four aligned views when reading
use the same full-width evidence basis, fixed name encoder, original prior, steps, data and gain
reconstruct a compact post-write factorization and verify it against the dense matrices in a new process
verify one-view inference performs exactly one parent prefill, no runtime access to a second view or its score
separately compare relisting-only and label-exchange-only two-view systems, including their actual full reading cost
separate parent margin averaging from evidence fusion; keep wrong-project and explicit-rule controls
compare complete groups, costs, stability, collateral damage and accumulated capacity at matched exposures
```

For an additional output-combination study, test the previously diagnostic combined score against a locked constant-gain alternative. All transformations are other views of the current input, not independent evidence. Keep the actor frozen and avoid per-project routes or labeled test anchors. No claim of equivalence from a tie. Before collection lock number of streams, extraction site, rendering checks, teacher and direction controls, calibration, gates, sample budget and compute ceiling. No additional rental is scheduled by this record.
