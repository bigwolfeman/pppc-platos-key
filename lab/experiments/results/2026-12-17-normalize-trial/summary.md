> **Not evidence.** This is a rehearsal or an invalidated trial. Gate 5 failed; see [withdrawal](../../../spikes/normalize-invalid/NOTES.md).

# Summary of 2026-12-17-normalize-trial

Mean over streams of the test receipt rate (all 384 fresh-source records).

## inherited (32 streams)

| arm | B=128 | B=256 | B=512 | B=1024 |
|---|---|---|---|---|
| rule_oracle | 1.000 | 1.000 | 1.000 | 1.000 |
| menu_oracle | 1.000 | 1.000 | 1.000 | 1.000 |
| frozen_e0 | 0.625 | 0.625 | 0.625 | 0.625 |
| best_constant | 0.689 | 0.689 | 0.689 | 0.689 |
| gate_only | 0.844 | 0.887 | 0.901 | 0.911 |
| decomposed | 0.844 | 0.887 | 0.901 | 0.911 |
| decomposed_no_residual | 0.844 | 0.887 | 0.901 | 0.911 |
| value_all | 0.840 | 0.886 | 0.898 | 0.907 |
| direct_full | 0.838 | 0.882 | 0.901 | 0.911 |
| direct_bandit | 0.856 | 0.885 | 0.901 | 0.912 |
| typed_table | 0.790 | 0.869 | 0.895 | 0.899 |
| kind_table | 0.740 | 0.749 | 0.752 | 0.759 |
| source_id_table | 0.625 | 0.625 | 0.625 | 0.625 |
| lexical_full | 0.796 | 0.855 | 0.882 | 0.890 |
| null_decomposed |  |  | 0.554 |  |
| null_value_all |  |  | 0.572 |  |

## novel (32 streams)

| arm | B=128 | B=256 | B=512 | B=1024 |
|---|---|---|---|---|
| rule_oracle | 1.000 | 1.000 | 1.000 | 1.000 |
| menu_oracle | 0.856 | 0.856 | 0.856 | 0.856 |
| frozen_e0 | 0.562 | 0.562 | 0.562 | 0.562 |
| best_constant | 0.624 | 0.624 | 0.624 | 0.624 |
| gate_only | 0.692 | 0.731 | 0.755 | 0.769 |
| decomposed | 0.742 | 0.802 | 0.837 | 0.866 |
| decomposed_no_residual | 0.685 | 0.728 | 0.751 | 0.765 |
| value_all | 0.792 | 0.830 | 0.862 | 0.873 |
| direct_full | 0.799 | 0.854 | 0.885 | 0.902 |
| direct_bandit | 0.823 | 0.862 | 0.893 | 0.904 |
| typed_table | 0.753 | 0.853 | 0.887 | 0.889 |
| kind_table | 0.682 | 0.698 | 0.700 | 0.707 |
| source_id_table | 0.562 | 0.562 | 0.562 | 0.562 |
| lexical_full | 0.772 | 0.838 | 0.874 | 0.887 |
| null_decomposed |  |  | 0.592 |  |
| null_value_all |  |  | 0.586 |  |

## Paired comparisons (stream-level, bootstrap 95%)

- **E1 main: gate_only - direct_full, inherited, B=256**: gate_only@256 - direct_full@256 [rate, inherited]: +0.0042 [-0.0028, +0.0113], positive in 17/32 streams, negative 13/32
- **E1 gap at B=128**: gate_only@128 - direct_full@128 [rate, inherited]: +0.0062 [-0.0036, +0.0157], positive in 19/32 streams, negative 11/32
- **E1 gap at B=1024**: gate_only@1024 - direct_full@1024 [rate, inherited]: -0.0001 [-0.0048, +0.0046], positive in 16/32 streams, negative 14/32
- **E1 typed direct_full - lexical_full, inherited, B=1024**: direct_full@1024 - lexical_full@1024 [rate, inherited]: +0.0206 [+0.0123, +0.0293], positive in 23/32 streams, negative 7/32
- **E2 main: decomposed - gate_only, novel, B=512**: decomposed@512 - gate_only@512 [rate, novel]: +0.0823 [+0.0710, +0.0931], positive in 32/32 streams, negative 0/32
- **E2 decomposed - menu_oracle, novel, B=1024**: decomposed@1024 - menu_oracle@0 [rate, novel]: +0.0102 [-0.0039, +0.0237], positive in 21/32 streams, negative 10/32
- **E2 all-fail stratum decomposed - gate_only, novel, B=512**: decomposed@512 - gate_only@512 [af_rate, novel]: +0.6566 [+0.6146, +0.6981], positive in 32/32 streams, negative 0/32
- **E3 main: false change decomposed - value_all, novel, B=512**: decomposed@512 - value_all@512 [false_change, novel]: -0.0328 [-0.0464, -0.0195], positive in 4/32 streams, negative 25/32
- **E3 rate decomposed - value_all, novel, B=512**: decomposed@512 - value_all@512 [rate, novel]: -0.0251 [-0.0382, -0.0116], positive in 10/32 streams, negative 22/32
- **E3 false change decomposed - value_all, inherited, B=512**: decomposed@512 - value_all@512 [false_change, inherited]: -0.0070 [-0.0117, -0.0026], positive in 5/32 streams, negative 16/32
- **E3 rate decomposed - value_all, inherited, B=512**: decomposed@512 - value_all@512 [rate, inherited]: +0.0024 [-0.0013, +0.0062], positive in 19/32 streams, negative 11/32
- **gate null_decomposed - frozen_e0, novel, B=512**: null_decomposed@512 - frozen_e0@0 [rate, novel]: +0.0297 [+0.0072, +0.0523], positive in 21/32 streams, negative 10/32
- **gate null_value_all - frozen_e0, novel, B=512**: null_value_all@512 - frozen_e0@0 [rate, novel]: +0.0238 [-0.0010, +0.0493], positive in 20/32 streams, negative 12/32
- **gate null_decomposed - frozen_e0, inherited, B=512**: null_decomposed@512 - frozen_e0@0 [rate, inherited]: -0.0707 [-0.0997, -0.0433], positive in 8/32 streams, negative 23/32
- **gate null_value_all - frozen_e0, inherited, B=512**: null_value_all@512 - frozen_e0@0 [rate, inherited]: -0.0531 [-0.0815, -0.0268], positive in 10/32 streams, negative 22/32
- **explore decomposed - residual off, novel, B=512**: decomposed@512 - decomposed_no_residual@512 [rate, novel]: +0.0864 [+0.0776, +0.0951], positive in 32/32 streams, negative 0/32
- **explore decomposed - typed_table, novel, B=512**: decomposed@512 - typed_table@512 [rate, novel]: -0.0500 [-0.0612, -0.0379], positive in 3/32 streams, negative 29/32
- **explore gate_only - typed_table, inherited, B=512**: gate_only@512 - typed_table@512 [rate, inherited]: +0.0059 [-0.0037, +0.0160], positive in 18/32 streams, negative 14/32
- **explore direct_full - typed_table, novel, B=512**: direct_full@512 - typed_table@512 [rate, novel]: -0.0016 [-0.0086, +0.0053], positive in 15/32 streams, negative 13/32
- **explore decomposed - frozen_e0, novel, B=512**: decomposed@512 - frozen_e0@0 [rate, novel]: +0.2749 [+0.2569, +0.2932], positive in 32/32 streams, negative 0/32
- **explore gate_only - frozen_e0, inherited, B=512**: gate_only@512 - frozen_e0@0 [rate, inherited]: +0.2758 [+0.2499, +0.3002], positive in 32/32 streams, negative 0/32
- **explore source_id_table - frozen_e0, novel, B=512**: source_id_table@512 - frozen_e0@0 [rate, novel]: +0.0000 [+0.0000, +0.0000], positive in 0/32 streams, negative 0/32
- **explore decomposed pairs - value_all pairs, novel, B=512**: decomposed@512 - value_all@512 [pair_rate, novel]: -0.0599 [-0.1022, -0.0189], positive in 10/32 streams, negative 21/32
- **E1 gap(1024) - gap(128), inherited**: -0.0063 [-0.0173, +0.0052], positive in 12/32
