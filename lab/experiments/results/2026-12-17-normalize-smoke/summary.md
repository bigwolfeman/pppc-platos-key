> **Not evidence.** This is a rehearsal or an invalidated trial. Gate 5 failed; see [withdrawal](../../../spikes/normalize-invalid/NOTES.md).

# Summary of 2026-12-17-normalize-smoke

Mean over streams of the test receipt rate (all 384 fresh-source records).

## inherited (2 streams)

| arm | B=128 | B=512 |
|---|---|---|
| rule_oracle | 1.000 | 1.000 |
| menu_oracle | 1.000 | 1.000 |
| frozen_e0 | 0.644 | 0.644 |
| best_constant | 0.664 | 0.664 |
| gate_only | 0.833 | 0.897 |
| decomposed | 0.833 | 0.897 |
| decomposed_no_residual | 0.833 | 0.897 |
| value_all | 0.840 | 0.905 |
| direct_full | 0.852 | 0.887 |
| direct_bandit | 0.822 | 0.905 |
| typed_table | 0.767 | 0.891 |
| kind_table | 0.720 | 0.720 |
| source_id_table | 0.644 | 0.644 |
| lexical_full | 0.794 | 0.861 |
| null_decomposed |  | 0.543 |
| null_value_all |  | 0.508 |

## novel (2 streams)

| arm | B=128 | B=512 |
|---|---|---|
| rule_oracle | 1.000 | 1.000 |
| menu_oracle | 0.853 | 0.853 |
| frozen_e0 | 0.561 | 0.561 |
| best_constant | 0.622 | 0.622 |
| gate_only | 0.721 | 0.767 |
| decomposed | 0.754 | 0.865 |
| decomposed_no_residual | 0.721 | 0.769 |
| value_all | 0.827 | 0.878 |
| direct_full | 0.823 | 0.901 |
| direct_bandit | 0.850 | 0.917 |
| typed_table | 0.731 | 0.927 |
| kind_table | 0.633 | 0.659 |
| source_id_table | 0.561 | 0.561 |
| lexical_full | 0.796 | 0.898 |
| null_decomposed |  | 0.570 |
| null_value_all |  | 0.589 |

## Paired comparisons (stream-level, bootstrap 95%)

- **E1 gap at B=128**: gate_only@128 - direct_full@128 [rate, inherited]: -0.0182 [-0.0234, -0.0130], positive in 0/2 streams, negative 2/2
- **E1 gap at B=1024**: gate_only@512 - direct_full@512 [rate, inherited]: +0.0104 [-0.0052, +0.0260], positive in 1/2 streams, negative 1/2
- **E1 typed direct_full - lexical_full, inherited, B=1024**: direct_full@512 - lexical_full@512 [rate, inherited]: +0.0260 [+0.0026, +0.0495], positive in 2/2 streams, negative 0/2
- **E2 main: decomposed - gate_only, novel, B=512**: decomposed@512 - gate_only@512 [rate, novel]: +0.0977 [+0.0938, +0.1016], positive in 2/2 streams, negative 0/2
- **E2 decomposed - menu_oracle, novel, B=1024**: decomposed@512 - menu_oracle@0 [rate, novel]: +0.0117 [+0.0052, +0.0182], positive in 2/2 streams, negative 0/2
- **E2 all-fail stratum decomposed - gate_only, novel, B=512**: decomposed@512 - gate_only@512 [af_rate, novel]: +0.6857 [+0.5714, +0.8000], positive in 2/2 streams, negative 0/2
- **E3 main: false change decomposed - value_all, novel, B=512**: decomposed@512 - value_all@512 [false_change, novel]: -0.0516 [-0.0758, -0.0273], positive in 0/2 streams, negative 2/2
- **E3 rate decomposed - value_all, novel, B=512**: decomposed@512 - value_all@512 [rate, novel]: -0.0130 [-0.0260, +0.0000], positive in 0/2 streams, negative 1/2
- **E3 false change decomposed - value_all, inherited, B=512**: decomposed@512 - value_all@512 [false_change, inherited]: -0.0073 [-0.0231, +0.0085], positive in 1/2 streams, negative 1/2
- **E3 rate decomposed - value_all, inherited, B=512**: decomposed@512 - value_all@512 [rate, inherited]: -0.0078 [-0.0104, -0.0052], positive in 0/2 streams, negative 2/2
- **gate null_decomposed - frozen_e0, novel, B=512**: null_decomposed@512 - frozen_e0@0 [rate, novel]: +0.0091 [+0.0000, +0.0182], positive in 1/2 streams, negative 0/2
- **gate null_value_all - frozen_e0, novel, B=512**: null_value_all@512 - frozen_e0@0 [rate, novel]: +0.0273 [-0.0026, +0.0573], positive in 1/2 streams, negative 1/2
- **gate null_decomposed - frozen_e0, inherited, B=512**: null_decomposed@512 - frozen_e0@0 [rate, inherited]: -0.1016 [-0.1276, -0.0755], positive in 0/2 streams, negative 2/2
- **gate null_value_all - frozen_e0, inherited, B=512**: null_value_all@512 - frozen_e0@0 [rate, inherited]: -0.1367 [-0.1484, -0.1250], positive in 0/2 streams, negative 2/2
- **explore decomposed - residual off, novel, B=512**: decomposed@512 - decomposed_no_residual@512 [rate, novel]: +0.0951 [+0.0938, +0.0964], positive in 2/2 streams, negative 0/2
- **explore decomposed - typed_table, novel, B=512**: decomposed@512 - typed_table@512 [rate, novel]: -0.0625 [-0.0625, -0.0625], positive in 0/2 streams, negative 2/2
- **explore gate_only - typed_table, inherited, B=512**: gate_only@512 - typed_table@512 [rate, inherited]: +0.0065 [-0.0052, +0.0182], positive in 1/2 streams, negative 1/2
- **explore direct_full - typed_table, novel, B=512**: direct_full@512 - typed_table@512 [rate, novel]: -0.0260 [-0.0312, -0.0208], positive in 0/2 streams, negative 2/2
- **explore decomposed - frozen_e0, novel, B=512**: decomposed@512 - frozen_e0@0 [rate, novel]: +0.3034 [+0.2682, +0.3385], positive in 2/2 streams, negative 0/2
- **explore gate_only - frozen_e0, inherited, B=512**: gate_only@512 - frozen_e0@0 [rate, inherited]: +0.2526 [+0.2031, +0.3021], positive in 2/2 streams, negative 0/2
- **explore source_id_table - frozen_e0, novel, B=512**: source_id_table@512 - frozen_e0@0 [rate, novel]: +0.0000 [+0.0000, +0.0000], positive in 0/2 streams, negative 0/2
- **explore decomposed pairs - value_all pairs, novel, B=512**: decomposed@512 - value_all@512 [pair_rate, novel]: -0.1458 [-0.2500, -0.0417], positive in 0/2 streams, negative 2/2
- **E1 gap(1024) - gap(128), inherited**: +0.0286 [+0.0078, +0.0495], positive in 2/2
