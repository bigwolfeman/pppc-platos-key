# Objective versus architecture bias: results

Fresh-family test cases: 721 reversal pairs, 5279 stable pairs, 0 ties. Five matched initializations averaged inside each case; paired whole-case bootstrap (10,000 draws, percentile 95%). Protocol: [experiment](../../refuted/2026-12-16-neural-worlds-objective-versus-architecture.md).

| Arm (architecture / DoD weight) | Reversal both-correct | Init range | All-cell accuracy | Regret | False reversals | Final/first train loss (mean) |
|---|---:|---|---:|---:|---:|---:|
| interaction/lam0 | 0.341 | 0.311-0.393 | 0.851 | 1.69 | 0.074 | 0.095 |
| interaction/lam4 | 0.393 | 0.336-0.423 | 0.856 | 1.70 | 0.083 | 0.100 |
| interaction/lam16 | 0.353 | 0.325-0.373 | 0.831 | 2.30 | 0.099 | 0.058 |
| late_fusion/lam0 | 0.351 | 0.327-0.374 | 0.860 | 1.56 | 0.073 | 0.076 |
| late_fusion/lam4 | 0.383 | 0.373-0.398 | 0.860 | 1.63 | 0.080 | 0.092 |
| late_fusion/lam16 | 0.321 | 0.286-0.354 | 0.826 | 2.51 | 0.090 | 0.049 |
| additive/lam0 | 0.000 | 0.000-0.000 | 0.762 | 4.21 | 0.000 | 0.259 |
| additive/lam4 | 0.000 | 0.000-0.000 | 0.761 | 4.23 | 0.000 | 0.678 |
| additive/lam16 | 0.000 | 0.000-0.000 | 0.761 | 4.23 | 0.000 | 0.881 |
| fixed/oracle | 1.000 | single fit | 1.000 | 0.00 | 0.000 | n/a |
| fixed/public_simulator | 0.487 | single fit | 0.812 | 4.18 | 0.101 | n/a |

| Contrast | n cases | Mean diff | 95% interval | better / worse / tied |
|---|---:|---:|---|---:|
| interaction/lam4 - interaction/lam0 | 721 | +0.0513 | [+0.0305, +0.0732] | 249 / 155 / 317 |
| interaction/lam16 - interaction/lam0 | 721 | +0.0114 | [-0.0122, +0.0352] | 250 / 213 / 258 |
| late_fusion/lam4 - late_fusion/lam0 | 721 | +0.0316 | [+0.0086, +0.0552] | 238 / 177 / 306 |
| late_fusion/lam16 - late_fusion/lam0 | 721 | -0.0302 | [-0.0560, -0.0047] | 242 / 245 / 234 |
| additive/lam4 - additive/lam0 | 721 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 721 |
| additive/lam16 - additive/lam0 | 721 | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 721 |
| interaction/lam16 - interaction/lam4 | 721 | -0.0399 | [-0.0605, -0.0200] | 196 / 259 / 266 |
| late_fusion/lam16 - late_fusion/lam4 | 721 | -0.0619 | [-0.0824, -0.0413] | 180 / 271 / 270 |
| DiD: (interaction lam4 - ordinary) - (late_fusion lam4 - ordinary) | 721 | +0.0197 | [-0.0083, +0.0469] | 263 / 242 / 216 |
| DiD: (interaction lam16 - ordinary) - (late_fusion lam16 - ordinary) | 721 | +0.0416 | [+0.0130, +0.0707] | 290 / 239 / 192 |
| architecture at ordinary loss: interaction - late_fusion | 721 | -0.0103 | [-0.0311, +0.0103] | 182 / 193 / 346 |

Peak memory 865 MB, 288 s.
