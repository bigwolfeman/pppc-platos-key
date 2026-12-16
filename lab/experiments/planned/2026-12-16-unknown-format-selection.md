# Experiment: Unknown format selection

Status: planned

Date proposed: 2026-12-16 UTC
Owner: PPPC overnight · avoiding hard routing

## Question

Without a style identifier, can a single translation learned from a few paired variants of other formats improve decisions on an uncalibrated wording?

## Hypothesis

Public descriptions of the same world may induce common operational directions across renderings. A joint linear map may be able to read them despite displacements that destroy the original readout. If templates are too distinct, correcting the observed formats may help only for those templates.

## Predictions

Main prediction: leave-one-style-out pooled translation saves mean fractional excess cost over the original translated policy across seven primary styles, paired interval above zero.

Other predictions: the same approach beats nearest-centroid calibration with held-out style excluded; when all formats have anchors, routing by proximity preserves at least 95% of known-style corrected choices.

If supported, test unseen compositional tasks before calling this open-ended. If not, demand explicit coverage before activating updates. If inconclusive, inspect failed wordings and compare the advantage of unlabeled coverage to a typed baseline.

## Method

```
use the fresh format bank before opening any trial outcomes
for each template learn a global reward-free operational basis on anchor descriptions excluding that template
apply to evaluation states without style identifiers; compare unchanged, wrong-coverage and known-style controls
seal both experiments before grading; compare cost with entire streams kept intact
```

[Protocol](../../blind_bridge/PROTOCOL.md). CPU only, no extra extraction, same worlds and costs, no claim of independent replication.
