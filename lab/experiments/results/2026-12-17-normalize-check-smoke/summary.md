# Summary (generated)

## Registered contrasts (B=512, paired stream bootstrap 95%)

- a: decomposed@512 − gate_only@512 [novel, ok/n]: +0.0846 [+0.0729, +0.0964], + in 2/2, − in 0/2
- b: decomposed@512 − null_decomposed@512 [novel, ok/n]: +0.3229 [+0.3125, +0.3333], + in 2/2, − in 0/2
- inherited_a: decomposed@512 − gate_only@512 [inherited, ok/n]: +0.0000 [+0.0000, +0.0000], + in 0/2, − in 0/2
- null_vs_e0: null_decomposed@512 − frozen_e0@512 [novel, ok/n]: +0.0195 [+0.0156, +0.0234], + in 2/2, − in 0/2
- inherited difference not above zero (prediction 2): True
- novel null above frozen E0 (prediction 3): True
- main verdict word by the pre-set rule: **supported**

## inherited: mean test receipt rate per arm (32-stream mean) and paired difference vs gate only at the same B

| arm | B=128 | B=512 |
|---|---|---|
| frozen_e0 | 0.641 | 0.641 |
| random_expert | 0.632 | 0.632 |
| random_valid | 0.553 | 0.553 |
| gate_only | 0.805 | 0.931 |
| decomposed_no_residual | 0.805 (+0.000 [+0.000,+0.000]) | 0.931 (+0.000 [+0.000,+0.000]) |
| decomposed | 0.805 (+0.000 [+0.000,+0.000]) | 0.931 (+0.000 [+0.000,+0.000]) |
| value_all | 0.786 (-0.018 [-0.034,-0.003]) | 0.910 (-0.021 [-0.023,-0.018]) |
| direct_full | 0.815 (+0.010 [-0.016,+0.036]) | 0.911 (-0.020 [-0.026,-0.013]) |
| direct_bandit | 0.845 (+0.040 [+0.026,+0.055]) | 0.917 (-0.014 [-0.023,-0.005]) |
| typed_table | 0.751 (-0.053 [-0.068,-0.039]) | 0.888 (-0.043 [-0.044,-0.042]) |
| kind_table | 0.724 (-0.081 [-0.091,-0.070]) | 0.740 (-0.191 [-0.193,-0.190]) |
| source_id_table | 0.641 (-0.164 [-0.198,-0.130]) | 0.641 (-0.290 [-0.299,-0.281]) |
| null_decomposed | 0.585 (-0.220 [-0.299,-0.141]) | 0.533 (-0.398 [-0.424,-0.372]) |
| null_value_all | 0.598 (-0.207 [-0.258,-0.156]) | 0.609 (-0.322 [-0.359,-0.284]) |
| rule_oracle | 1.000 | 1.000 |
| menu_oracle | 1.000 | 1.000 |
| best_constant | 0.719 | 0.719 |

## novel: mean test receipt rate per arm (32-stream mean) and paired difference vs gate only at the same B

| arm | B=128 | B=512 |
|---|---|---|
| frozen_e0 | 0.546 | 0.546 |
| random_expert | 0.564 | 0.564 |
| random_valid | 0.587 | 0.587 |
| gate_only | 0.688 | 0.803 |
| decomposed_no_residual | 0.693 (+0.005 [+0.000,+0.010]) | 0.810 (+0.007 [+0.003,+0.010]) |
| decomposed | 0.764 (+0.077 [+0.062,+0.091]) | 0.888 (+0.085 [+0.073,+0.096]) |
| value_all | 0.771 (+0.083 [-0.010,+0.177]) | 0.876 (+0.073 [+0.034,+0.112]) |
| direct_full | 0.789 (+0.102 [+0.016,+0.188]) | 0.918 (+0.115 [+0.083,+0.146]) |
| direct_bandit | 0.839 (+0.151 [+0.094,+0.208]) | 0.910 (+0.107 [+0.060,+0.154]) |
| typed_table | 0.734 (+0.047 [+0.005,+0.089]) | 0.879 (+0.076 [+0.042,+0.109]) |
| kind_table | 0.655 (-0.033 [-0.049,-0.016]) | 0.694 (-0.109 [-0.143,-0.076]) |
| source_id_table | 0.546 (-0.142 [-0.214,-0.070]) | 0.546 (-0.258 [-0.276,-0.240]) |
| null_decomposed | 0.581 (-0.107 [-0.198,-0.016]) | 0.565 (-0.238 [-0.260,-0.216]) |
| null_value_all | 0.626 (-0.061 [-0.185,+0.062]) | 0.617 (-0.186 [-0.195,-0.177]) |
| rule_oracle | 1.000 | 1.000 |
| menu_oracle | 0.863 | 0.863 |
| best_constant | 0.612 | 0.612 |

## Budget curve: decomposed − gate only (exploratory except B=512)

- decomposed@128 − gate_only@128 [inherited, ok/n]: +0.0000 [+0.0000, +0.0000], + in 0/2, − in 0/2
- decomposed@512 − gate_only@512 [inherited, ok/n]: +0.0000 [+0.0000, +0.0000], + in 0/2, − in 0/2
- decomposed@128 − gate_only@128 [novel, ok/n]: +0.0768 [+0.0625, +0.0911], + in 2/2, − in 0/2
- decomposed@512 − gate_only@512 [novel, ok/n]: +0.0846 [+0.0729, +0.0964], + in 2/2, − in 0/2

## Strata, off-menu writes and false changes at B=512 (pooled counts over streams; exploratory)

| regime | arm | all-fail ok/n | address ok/n | e0-ok ok/n | false changes | off-menu ok/n | total ok/n |
|---|---|---|---|---|---|---|---|
| inherited | frozen_e0 | 0/0 | 0/276 | 492/492 | 0 | 0/0 | 492/768 |
| inherited | random_expert | 0/0 | 136/276 | 349/492 | 143 | 0/0 | 485/768 |
| inherited | random_valid | 0/0 | 104/276 | 321/492 | 171 | 0/68 | 425/768 |
| inherited | gate_only | 0/0 | 241/276 | 474/492 | 18 | 0/0 | 715/768 |
| inherited | decomposed_no_residual | 0/0 | 241/276 | 474/492 | 18 | 0/0 | 715/768 |
| inherited | decomposed | 0/0 | 241/276 | 474/492 | 18 | 0/0 | 715/768 |
| inherited | value_all | 0/0 | 239/276 | 460/492 | 32 | 0/16 | 699/768 |
| inherited | direct_full | 0/0 | 237/276 | 463/492 | 29 | 0/2 | 700/768 |
| inherited | direct_bandit | 0/0 | 241/276 | 463/492 | 29 | 0/0 | 704/768 |
| inherited | typed_table | 0/0 | 228/276 | 454/492 | 38 | 0/2 | 682/768 |
| inherited | kind_table | 0/0 | 174/276 | 394/492 | 98 | 0/0 | 568/768 |
| inherited | source_id_table | 0/0 | 0/276 | 492/492 | 0 | 0/0 | 492/768 |
| inherited | null_decomposed | 0/0 | 102/276 | 307/492 | 185 | 0/103 | 409/768 |
| inherited | null_value_all | 0/0 | 119/276 | 349/492 | 143 | 0/55 | 468/768 |
| inherited | rule_oracle | 0/0 | 276/276 | 492/492 | 0 | 0/0 | 768/768 |
| inherited | menu_oracle | 0/0 | 276/276 | 492/492 | 0 | 0/0 | 768/768 |
| inherited | best_constant | 0/0 | 183/276 | 369/492 | 123 | 0/28 | 552/768 |
| novel | frozen_e0 | 0/105 | 0/244 | 419/419 | 0 | 0/0 | 419/768 |
| novel | random_expert | 0/105 | 119/244 | 314/419 | 105 | 0/0 | 433/768 |
| novel | random_valid | 35/105 | 96/244 | 320/419 | 99 | 35/78 | 451/768 |
| novel | gate_only | 0/105 | 215/244 | 402/419 | 17 | 0/0 | 617/768 |
| novel | decomposed_no_residual | 0/105 | 221/244 | 401/419 | 18 | 0/0 | 622/768 |
| novel | decomposed | 65/105 | 218/244 | 399/419 | 20 | 65/70 | 682/768 |
| novel | value_all | 101/105 | 210/244 | 362/419 | 57 | 101/164 | 673/768 |
| novel | direct_full | 96/105 | 208/244 | 401/419 | 18 | 96/111 | 705/768 |
| novel | direct_bandit | 93/105 | 219/244 | 387/419 | 32 | 93/116 | 699/768 |
| novel | typed_table | 94/105 | 179/244 | 402/419 | 17 | 94/103 | 675/768 |
| novel | kind_table | 43/105 | 145/244 | 345/419 | 74 | 43/90 | 533/768 |
| novel | source_id_table | 0/105 | 0/244 | 419/419 | 0 | 0/0 | 419/768 |
| novel | null_decomposed | 48/105 | 75/244 | 311/419 | 108 | 48/119 | 434/768 |
| novel | null_value_all | 40/105 | 99/244 | 335/419 | 84 | 40/74 | 474/768 |
| novel | rule_oracle | 105/105 | 244/244 | 419/419 | 0 | 105/105 | 768/768 |
| novel | menu_oracle | 0/105 | 244/244 | 419/419 | 0 | 0/0 | 663/768 |
| novel | best_constant | 49/105 | 180/244 | 241/419 | 178 | 49/197 | 470/768 |

## Per kind at B=512 (pooled ok/n over streams)

| regime | arm | date | week | amount | count |
|---|---|---|---|---|---|
| inherited | frozen_e0 | 101/192 | 127/192 | 175/192 | 89/192 |
| inherited | gate_only | 192/192 | 162/192 | 190/192 | 171/192 |
| inherited | decomposed | 192/192 | 162/192 | 190/192 | 171/192 |
| inherited | decomposed_no_residual | 192/192 | 162/192 | 190/192 | 171/192 |
| inherited | value_all | 191/192 | 160/192 | 192/192 | 156/192 |
| inherited | direct_full | 191/192 | 163/192 | 186/192 | 160/192 |
| inherited | typed_table | 192/192 | 155/192 | 174/192 | 161/192 |
| inherited | null_decomposed | 111/192 | 130/192 | 117/192 | 51/192 |
| inherited | menu_oracle | 192/192 | 192/192 | 192/192 | 192/192 |
| novel | frozen_e0 | 100/192 | 100/192 | 143/192 | 76/192 |
| novel | gate_only | 166/192 | 145/192 | 172/192 | 134/192 |
| novel | decomposed | 176/192 | 150/192 | 175/192 | 181/192 |
| novel | decomposed_no_residual | 170/192 | 147/192 | 171/192 | 134/192 |
| novel | value_all | 178/192 | 170/192 | 171/192 | 154/192 |
| novel | direct_full | 170/192 | 171/192 | 185/192 | 179/192 |
| novel | typed_table | 166/192 | 180/192 | 184/192 | 145/192 |
| novel | null_decomposed | 97/192 | 127/192 | 137/192 | 73/192 |
| novel | menu_oracle | 178/192 | 170/192 | 175/192 | 140/192 |

## Coverage by old experts (test records, summed over streams; not assumed to partition)

- inherited: n=768, E0 correct 492, address 276, no expert correct 0
- novel: n=768, E0 correct 419, address 244, no expert correct 105

## Practice logs at B=512 (summed over streams)

- inherited: {'dec_records': 606, 'dec_all_fail': 0, 'gate_records': 606, 'full_records': 485, 'bandit_records': 1024, 'dec_accept': 604, 'null_accept': 298, 'null_true_accept': 543}
- novel: {'dec_records': 569, 'dec_all_fail': 67, 'gate_records': 617, 'full_records': 490, 'bandit_records': 1024, 'dec_accept': 568, 'null_accept': 298, 'null_true_accept': 509}
