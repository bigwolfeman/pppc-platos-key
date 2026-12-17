# Complete held-out curves

512 families, 314 reversals, 196 strictly stable, 2 tied. All blocks below condition on the same frozen base. Mean excess is mean of per-job fractions over the cheaper plan. Gains and losses are individual changes vs the named comparator. Intervals resample 32 complete streams.

| Order | Comparisons | Disagreements | Strict | Prefer branch 1 | Rival ticks | Both plans |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 64 | 40 | 40 | 21 | 37,464 | 71,895 |
| actionable | 64 | 64 | 64 | 34 | 28,705 | 56,484 |
| uncertain | 64 | 31 | 31 | 15 | 39,937 | 73,930 |
| uniform | 128 | 76 | 76 | 40 | 73,235 | 139,832 |
| actionable | 128 | 128 | 128 | 69 | 58,472 | 113,851 |
| uncertain | 128 | 65 | 65 | 35 | 77,504 | 147,567 |
| uniform | 256 | 145 | 145 | 81 | 159,462 | 303,126 |
| actionable | 256 | 256 | 255 | 140 | 126,373 | 249,269 |
| uncertain | 256 | 130 | 130 | 64 | 163,055 | 311,281 |
| uniform | 512 | 280 | 279 | 153 | 313,061 | 594,000 |
| actionable | 512 | 512 | 511 | 259 | 246,397 | 487,549 |
| uncertain | 512 | 270 | 270 | 140 | 318,178 | 610,391 |
| uniform | 1024 | 563 | 561 | 282 | 616,628 | 1,168,994 |
| actionable | 1024 | 835 | 831 | 412 | 548,731 | 1,067,210 |
| uncertain | 1024 | 541 | 541 | 267 | 642,904 | 1,219,995 |
| uniform | 1536 | 839 | 835 | 413 | 921,906 | 1,744,629 |
| actionable | 1536 | 839 | 835 | 413 | 921,906 | 1,744,629 |
| uncertain | 1536 | 839 | 835 | 413 | 921,906 | 1,744,629 |

## prior

| Method | Optimum /1024 | Both | False flips | Excess | Total ticks |
|---|---:|---:|---:|---:|---:|
| `frozen` | 905 | 252 | 52 | 1.316% | 512,639 |
| `native` | 528 | 18 | 24 | 12.999% | 562,765 |
| `first` | 680 | 17 | 12 | 10.334% | 544,316 |
| `second` | 616 | 5 | 28 | 16.468% | 560,729 |
| `typed` | 1024 | 314 | 0 | 0.000% | 507,902 |
| `privileged` | 922 | 267 | 55 | 0.769% | 511,071 |
| `actionable.2.sign` | 636 | 22 | 22 | 13.908% | 553,466 |
| `uncertain.2.sign` | 732 | 92 | 39 | 8.197% | 536,716 |
| `uniform.2.sign` | 691 | 62 | 24 | 11.347% | 544,315 |
| `actionable.4.sign` | 641 | 23 | 26 | 15.150% | 555,234 |
| `uncertain.4.sign` | 652 | 23 | 34 | 13.543% | 553,168 |
| `uniform.4.sign` | 662 | 37 | 28 | 13.338% | 551,406 |
| `actionable.8.sign` | 640 | 29 | 32 | 14.599% | 555,156 |
| `uncertain.8.sign` | 642 | 17 | 30 | 14.793% | 556,421 |
| `uniform.8.sign` | 632 | 21 | 28 | 15.633% | 557,545 |
| `actionable.16.sign` | 658 | 45 | 28 | 12.351% | 550,470 |
| `uncertain.16.sign` | 669 | 33 | 23 | 13.376% | 551,228 |
| `uniform.16.sign` | 642 | 29 | 31 | 14.165% | 552,659 |
| `actionable.32.sign` | 661 | 63 | 38 | 13.492% | 551,755 |
| `uncertain.32.sign` | 668 | 61 | 33 | 13.759% | 552,019 |
| `uniform.32.sign` | 660 | 45 | 27 | 12.686% | 549,934 |
| `actionable.48.sign` | 662 | 63 | 37 | 13.471% | 551,748 |
| `uncertain.48.sign` | 662 | 63 | 37 | 13.471% | 551,748 |
| `uniform.48.sign` | 662 | 63 | 37 | 13.471% | 551,748 |

| Improvement by first method | Mean saving pp [95%] | Better / worse | Streams up / down |
|---|---:|---:|---:|
| `actionable.2.sign-frozen` | -12.592 [-15.173, -10.187] | 39 / 308 | 0 / 32 |
| `actionable.2.sign-uncertain.2.sign` | -5.711 [-8.975, -2.433] | 118 / 214 | 9 / 18 |
| `actionable.2.sign-uniform.2.sign` | -2.561 [-4.980, -0.571] | 23 / 78 | 3 / 8 |
| `actionable.4.sign-frozen` | -13.833 [-16.721, -11.110] | 39 / 303 | 0 / 32 |
| `actionable.4.sign-uncertain.4.sign` | -1.607 [-4.396, +0.867] | 158 / 169 | 13 / 17 |
| `actionable.4.sign-uniform.4.sign` | -1.812 [-4.417, +0.595] | 70 / 91 | 10 / 13 |
| `actionable.8.sign-frozen` | -13.283 [-16.265, -10.577] | 41 / 306 | 0 / 32 |
| `actionable.8.sign-uncertain.8.sign` | +0.195 [-2.115, +1.987] | 121 / 123 | 19 / 11 |
| `actionable.8.sign-uniform.8.sign` | +1.034 [-0.372, +2.708] | 78 / 70 | 20 / 10 |
| `actionable.16.sign-frozen` | -11.035 [-14.293, -8.056] | 38 / 285 | 1 / 31 |
| `actionable.16.sign-uncertain.16.sign` | +1.024 [-1.539, +3.554] | 119 / 130 | 18 / 13 |
| `actionable.16.sign-uniform.16.sign` | +1.813 [-0.215, +3.834] | 108 / 92 | 24 / 7 |
| `actionable.32.sign-frozen` | -12.176 [-15.364, -9.284] | 33 / 277 | 1 / 31 |
| `actionable.32.sign-uncertain.32.sign` | +0.267 [-1.727, +2.287] | 98 / 105 | 16 / 15 |
| `actionable.32.sign-uniform.32.sign` | -0.807 [-2.046, +0.341] | 62 / 61 | 15 / 17 |
| `actionable.48.sign-frozen` | -12.155 [-15.344, -9.251] | 34 / 277 | 1 / 31 |
| `actionable.48.sign-uncertain.48.sign` | +0.000 [+0.000, +0.000] | 0 / 0 | 0 / 0 |
| `actionable.48.sign-uniform.48.sign` | +0.000 [+0.000, +0.000] | 0 / 0 | 0 / 0 |

## trained

| Method | Optimum /1024 | Both | False flips | Excess | Total ticks |
|---|---:|---:|---:|---:|---:|
| `frozen` | 639 | 23 | 26 | 10.907% | 548,428 |
| `native` | 577 | 64 | 92 | 8.629% | 547,695 |
| `first` | 630 | 10 | 21 | 8.336% | 540,790 |
| `second` | 637 | 2 | 13 | 15.835% | 557,631 |
| `typed` | 1024 | 314 | 0 | 0.000% | 507,902 |
| `privileged` | 861 | 228 | 68 | 1.440% | 514,480 |
| `actionable.2.sign` | 725 | 84 | 28 | 8.292% | 535,097 |
| `uncertain.2.sign` | 645 | 27 | 25 | 9.929% | 545,122 |
| `uniform.2.sign` | 667 | 33 | 16 | 11.220% | 544,092 |
| `actionable.4.sign` | 762 | 136 | 44 | 5.628% | 528,877 |
| `uncertain.4.sign` | 701 | 80 | 47 | 8.594% | 537,601 |
| `uniform.4.sign` | 733 | 101 | 32 | 8.090% | 535,117 |
| `actionable.8.sign` | 823 | 177 | 47 | 4.019% | 521,613 |
| `uncertain.8.sign` | 778 | 145 | 52 | 6.006% | 528,211 |
| `uniform.8.sign` | 771 | 135 | 44 | 5.556% | 528,032 |
| `actionable.16.sign` | 830 | 191 | 55 | 2.683% | 518,507 |
| `uncertain.16.sign` | 827 | 186 | 52 | 3.367% | 519,818 |
| `uniform.16.sign` | 816 | 173 | 49 | 4.043% | 522,350 |
| `actionable.32.sign` | 842 | 200 | 54 | 2.376% | 516,616 |
| `uncertain.32.sign` | 831 | 191 | 55 | 2.857% | 518,983 |
| `uniform.32.sign` | 824 | 185 | 51 | 2.935% | 519,270 |
| `actionable.48.sign` | 841 | 200 | 55 | 2.389% | 516,645 |
| `uncertain.48.sign` | 841 | 200 | 55 | 2.389% | 516,645 |
| `uniform.48.sign` | 841 | 200 | 55 | 2.389% | 516,645 |

| Improvement by first method | Mean saving pp [95%] | Better / worse | Streams up / down |
|---|---:|---:|---:|
| `actionable.2.sign-frozen` | +2.615 [-0.476, +5.539] | 215 / 129 | 19 / 12 |
| `actionable.2.sign-uncertain.2.sign` | +1.637 [-1.357, +4.492] | 205 / 125 | 17 / 11 |
| `actionable.2.sign-uniform.2.sign` | +2.928 [+0.614, +5.335] | 84 / 26 | 10 / 2 |
| `actionable.4.sign-frozen` | +5.279 [+3.084, +7.527] | 205 / 82 | 26 / 6 |
| `actionable.4.sign-uncertain.4.sign` | +2.967 [-0.145, +6.076] | 172 / 111 | 21 / 7 |
| `actionable.4.sign-uniform.4.sign` | +2.462 [+0.734, +4.559] | 82 / 53 | 15 / 5 |
| `actionable.8.sign-frozen` | +6.888 [+4.489, +9.200] | 246 / 62 | 28 / 4 |
| `actionable.8.sign-uncertain.8.sign` | +1.987 [-0.448, +4.776] | 101 / 56 | 16 / 9 |
| `actionable.8.sign-uniform.8.sign` | +1.537 [-0.053, +3.152] | 82 / 30 | 17 / 5 |
| `actionable.16.sign-frozen` | +8.224 [+5.813, +10.404] | 245 / 54 | 31 / 1 |
| `actionable.16.sign-uncertain.16.sign` | +0.684 [-0.880, +2.440] | 43 / 40 | 11 / 11 |
| `actionable.16.sign-uniform.16.sign` | +1.360 [+0.249, +2.573] | 45 / 31 | 16 / 7 |
| `actionable.32.sign-frozen` | +8.531 [+6.597, +10.491] | 252 / 49 | 31 / 1 |
| `actionable.32.sign-uncertain.32.sign` | +0.481 [-0.376, +1.398] | 31 / 20 | 13 / 7 |
| `actionable.32.sign-uniform.32.sign` | +0.558 [-0.220, +1.469] | 35 / 17 | 11 / 9 |
| `actionable.48.sign-frozen` | +8.518 [+6.590, +10.467] | 251 / 49 | 31 / 1 |
| `actionable.48.sign-uncertain.48.sign` | +0.000 [+0.000, +0.000] | 0 / 0 | 0 / 0 |
| `actionable.48.sign-uniform.48.sign` | +0.000 [+0.000, +0.000] | 0 / 0 | 0 / 0 |

## transfer

| Method | Optimum /1024 | Both | False flips | Excess | Total ticks |
|---|---:|---:|---:|---:|---:|
| `frozen` | 642 | 25 | 32 | 14.178% | 557,742 |
| `native` | 565 | 29 | 34 | 9.319% | 547,069 |
| `first` | 660 | 10 | 14 | 9.791% | 544,150 |
| `second` | 643 | 14 | 30 | 15.885% | 560,389 |
| `typed` | 1024 | 314 | 0 | 0.000% | 507,902 |
| `privileged` | 908 | 257 | 59 | 0.844% | 511,628 |
| `actionable.2.sign` | 705 | 57 | 18 | 10.263% | 543,436 |
| `uncertain.2.sign` | 646 | 21 | 28 | 12.427% | 553,669 |
| `uniform.2.sign` | 667 | 28 | 20 | 13.035% | 551,404 |
| `actionable.4.sign` | 706 | 63 | 26 | 10.142% | 544,515 |
| `uncertain.4.sign` | 675 | 53 | 36 | 12.096% | 548,346 |
| `uniform.4.sign` | 696 | 55 | 18 | 11.020% | 546,033 |
| `actionable.8.sign` | 721 | 88 | 32 | 9.476% | 540,763 |
| `uncertain.8.sign` | 732 | 94 | 32 | 9.682% | 540,527 |
| `uniform.8.sign` | 721 | 71 | 29 | 9.651% | 542,367 |
| `actionable.16.sign` | 720 | 88 | 36 | 9.292% | 541,401 |
| `uncertain.16.sign` | 757 | 109 | 34 | 8.888% | 534,873 |
| `uniform.16.sign` | 730 | 86 | 29 | 10.219% | 543,591 |
| `actionable.32.sign` | 705 | 75 | 38 | 10.649% | 544,323 |
| `uncertain.32.sign` | 740 | 99 | 42 | 9.216% | 538,917 |
| `uniform.32.sign` | 707 | 81 | 34 | 10.509% | 543,754 |
| `actionable.48.sign` | 705 | 75 | 38 | 10.675% | 544,347 |
| `uncertain.48.sign` | 705 | 75 | 38 | 10.675% | 544,347 |
| `uniform.48.sign` | 705 | 75 | 38 | 10.675% | 544,347 |

| Improvement by first method | Mean saving pp [95%] | Better / worse | Streams up / down |
|---|---:|---:|---:|
| `actionable.2.sign-frozen` | +3.915 [+1.482, +6.357] | 207 / 144 | 23 / 9 |
| `actionable.2.sign-uncertain.2.sign` | +2.164 [-0.104, +4.329] | 196 / 137 | 19 / 9 |
| `actionable.2.sign-uniform.2.sign` | +2.772 [+0.924, +4.977] | 87 / 49 | 10 / 2 |
| `actionable.4.sign-frozen` | +4.036 [+1.516, +6.424] | 206 / 142 | 25 / 7 |
| `actionable.4.sign-uncertain.4.sign` | +1.955 [-0.871, +4.676] | 189 / 158 | 19 / 11 |
| `actionable.4.sign-uniform.4.sign` | +0.878 [-1.086, +2.752] | 96 / 86 | 12 / 11 |
| `actionable.8.sign-frozen` | +4.702 [+2.289, +7.110] | 227 / 148 | 22 / 10 |
| `actionable.8.sign-uncertain.8.sign` | +0.206 [-2.398, +2.805] | 114 / 125 | 18 / 14 |
| `actionable.8.sign-uniform.8.sign` | +0.175 [-1.309, +1.638] | 76 / 76 | 16 / 14 |
| `actionable.16.sign-frozen` | +4.886 [+2.433, +7.416] | 215 / 137 | 26 / 6 |
| `actionable.16.sign-uncertain.16.sign` | -0.405 [-2.656, +1.940] | 87 / 124 | 16 / 16 |
| `actionable.16.sign-uniform.16.sign` | +0.927 [-1.418, +3.283] | 79 / 89 | 15 / 14 |
| `actionable.32.sign-frozen` | +3.529 [+1.415, +5.885] | 203 / 140 | 24 / 8 |
| `actionable.32.sign-uncertain.32.sign` | -1.433 [-2.985, +0.089] | 53 / 88 | 14 / 17 |
| `actionable.32.sign-uniform.32.sign` | -0.140 [-1.830, +1.538] | 58 / 60 | 14 / 12 |
| `actionable.48.sign-frozen` | +3.503 [+1.387, +5.855] | 202 / 139 | 24 / 8 |
| `actionable.48.sign-uncertain.48.sign` | +0.000 [+0.000, +0.000] | 0 / 0 | 0 / 0 |
| `actionable.48.sign-uniform.48.sign` | +0.000 [+0.000, +0.000] | 0 / 0 | 0 / 0 |
