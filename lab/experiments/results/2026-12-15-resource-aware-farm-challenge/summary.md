# A stronger baseline changes the conclusion

The hand-engineered controller reached the reference on **100/128** new harder farms; the neural policy reached **54/128**. On profit the neural policy won 12, lost 99 and tied 17. The d3 comparison was effectively tied in reference counts, 54/64 apiece; the d6 interval included zero on mean relative score. There is no general optimality claim for either system.

[Protocol](../../../farm_challenge/PROTOCOL.md) · [arithmetic implementation](../../../farm_challenge/expert.py) · [original frozen weights](../2026-12-15-farm-proposal-construction/weights/) · [paired metrics](result.json) · [grades](rows.json) · [submitted action strings](plans.json) · [receipts](receipts/).

The expert estimates when reinvesting returns stops being cash-limited and starts being constrained by plot count. Its four variants differ on pending returns, time remaining after complete harvest cycles and whether to reinvest. It has explicit domain assumptions and unrestricted finite score offsets; the learner is bounded. Both read the same public features and use the same constructor and four schedules. They do not use the same runtime or development budget. “Fixed” and “static” are the earlier simple four priorities and the crop-only learned adjustment. No features from the original benchmark reference. Four independent submissions per farm, one per policy, none available to the other policies.

The first two heads of fixed search reproduce the old proposal logic. Even the best of those two by visible cash could not match the learned plan on 124 of the 128 d5 cases. The bottleneck in the earlier perfect choice result really was the restricted proposal set. This does **not** say new proposals require training: on this cohort the expert produced much better ones by calculation alone.

## d5

| Planner | Reached reference | Mean relative | Mean profit | CPU ms | Unique plans of four |
|---|---:|---:|---:|---:|---:|
| fixed | 11/128 | 0.70089 | 2400.20 | 2.93 | 2.72 |
| static | 14/128 | 0.76649 | 2631.80 | 3.15 | 2.11 |
| expert | 100/128 | 1.15117 | 4027.66 | 4.28 | 3.20 |
| learned | 54/128 | 0.95899 | 3351.29 | 2.65 | 2.95 |

| Learned minus | Difference [95% interval] | Better / worse / tied | Reached reference: gained / lost |
|---|---:|---:|---:|
| expert | -0.19219 [-0.22092, -0.16363] | 12/99/17 | 2/48 |
| fixed | +0.25810 [+0.23220, +0.28414] | 121/0/7 | 43/0 |
| static | +0.19250 [+0.17076, +0.21513] | 119/4/5 | 40/0 |

The learned plan earned more than the public cash ceiling of the original two proposals in 124 cases, less in 0, and tied in 4. The old pair's predicted mean best profit was 1980.12. This comparison is an arithmetic diagnostic, not additional official calls.

## d3

| Planner | Reached reference | Mean relative | Mean profit | CPU ms | Unique plans of four |
|---|---:|---:|---:|---:|---:|
| fixed | 24/64 | 0.91210 | 1015.39 | 1.34 | 2.41 |
| static | 25/64 | 0.91671 | 1020.08 | 1.47 | 1.86 |
| expert | 54/64 | 1.02197 | 1144.53 | 2.38 | 2.23 |
| learned | 54/64 | 1.02179 | 1144.22 | 1.48 | 1.84 |

| Learned minus | Difference [95% interval] | Better / worse / tied | Reached reference: gained / lost |
|---|---:|---:|---:|
| expert | -0.00018 [-0.01852, +0.01758] | 13/12/39 | 7/7 |
| fixed | +0.10969 [+0.08098, +0.14089] | 41/11/12 | 31/1 |
| static | +0.10508 [+0.08278, +0.12770] | 51/1/12 | 29/0 |

The learned plan earned more than the public cash ceiling of the original two proposals in 52 cases, less in 1, and tied in 11. The old pair's predicted mean best profit was 894.30. This comparison is an arithmetic diagnostic, not additional official calls.

## d6

| Planner | Reached reference | Mean relative | Mean profit | CPU ms | Unique plans of four |
|---|---:|---:|---:|---:|---:|
| fixed | 0/64 | 0.59350 | 3312.97 | 3.81 | 2.83 |
| static | 1/64 | 0.68127 | 3803.44 | 4.02 | 2.19 |
| expert | 32/64 | 0.98846 | 5577.34 | 5.16 | 3.66 |
| learned | 20/64 | 0.95680 | 5433.05 | 3.33 | 3.00 |

| Learned minus | Difference [95% interval] | Better / worse / tied | Reached reference: gained / lost |
|---|---:|---:|---:|
| expert | -0.03167 [-0.07541, +0.01208] | 25/39/0 | 8/20 |
| fixed | +0.36330 [+0.30944, +0.41909] | 63/0/1 | 20/0 |
| static | +0.27552 [+0.22375, +0.32756] | 60/3/1 | 19/0 |

The learned plan earned more than the public cash ceiling of the original two proposals in 63 cases, less in 0, and tied in 1. The old pair's predicted mean best profit was 2768.28. This comparison is an arithmetic diagnostic, not additional official calls.

## Execution

Locked at `c852100`, split and harness `7a9951c`, expert and measured tree `4d7fda59a691e3b9e2f5c7c9677209ee8982dc3c`. New seeds, all catalog sets disjoint from earlier experiments. Same crop universe, same training stream and frozen policy; not a second training seed. Same pinned SelfImprove-Bench Farm execution as the [original construction test](../2026-12-15-farm-proposal-construction/summary.md); changed schedule, no official RSI score. Intervals resample whole farms separately at each difficulty, 10,000 paired draws. D5 learned minus expert is the primary, others descriptive. Values above 1 are possible because the simulator's reference is not a proven optimum.

24 smoke submissions, then 4,096 proposals and 1,024 final submissions. All valid. Complete proposal SHA256 digest `6bad8ada3b3c096aa6d9f4b14920fb9d7fcea0bbcbcb3f71663d44ee4d047ff2` was locked before grading. Independent ledger, hash and interval replay passed. CPU only, no model rental. Local archive `ignored/experiment-artifacts/farm-challenge-4d7fda5/challenge/`. For replay use `lab.farm_challenge.run.summarize` on `rows.json`. For the full setup invoke `bash lab/farm_challenge/execute.sh /new/absolute/root smoke` and then `trial` with the same root and the original inputs and benchmark installed. No training.
