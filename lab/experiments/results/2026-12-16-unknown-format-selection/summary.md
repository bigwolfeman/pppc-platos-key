# A template classifier is not generalization

[Prediction](../../refuted/2026-12-16-unknown-format-selection.md) · [known format study, costs and counts](../2026-12-16-format-calibration/summary.md) · [predictions](scores.npz) · [result](result.json). Committed `9d3519d`, measured `293860c`, same labels, schedules and seven-format aggregation as primary. No additional exposure. The same 32 situations each rendered in either eight (held-out) or nine (known) styles, target frozen estimated standard quantities. Exclusion applies to adapting the reader for a template, not pretraining, and no distinct vocabulary claim. All 32 streams share the adapter.

| Policy | Both /665 | Optimal /3,584 | False switches /1,113 | Mean excess cost |
|---|---:|---:|---:|---:|
| Original |3|1,959|6|11.16%|
| Known affine by identifier |349|2,761|259|3.57%|
| Known nearest |349|2,761|259|3.57%|
| Known pooled |304|2,776|185|3.15%|
| Unknown nearest |25|1,690|105|21.98%|
| Unknown pooled |60|2,021|46|11.37%|

The nearest known centroid identified every renderer correctly on the fixed templates, a quick signal that formatting dominates some distances. Without coverage, selecting the nearest incorrect map hurts. The pooled reader recovered 8.23 pp [7.39,9.10] mean excess cost when allowed to see the same format in calibration. Its small edge on cost over known routing was uncertain (+0.42 pp [−0.18,+1.03]). With coverage, routing recovered more both-correct pairs but also more false changes. The fixed arithmetic task control beat every neural policy. Original and known scores were checked against the companion scores before opening either result. `lab.blind_bridge.run.report` replays from `scores.npz` and the sibling `cost.npz` observations. Tuple of styles serializes as JSON array.
