# Complete held-out curves

512 families, 314 reversals, 196 strictly stable, 2 tied. All blocks below condition on the same frozen base. Mean excess is mean of per-job fractions over the cheaper plan. Gains and losses are individual changes vs the named comparator. Intervals resample 32 complete streams.


## prior

| Method | Optimum /1024 | Both | False flips | Excess | Total ticks |
|---|---:|---:|---:|---:|---:|
| `frozen` | 905 | 252 | 52 | 1.316% | 512,639 |
| `native` | 528 | 18 | 24 | 12.999% | 562,765 |
| `first` | 680 | 17 | 12 | 10.334% | 544,316 |
| `second` | 616 | 5 | 28 | 16.468% | 560,729 |
| `typed` | 1024 | 314 | 0 | 0.000% | 507,902 |
| `privileged` | 922 | 267 | 55 | 0.769% | 511,071 |
| `uniform.2.constant` | 650 | 8 | 20 | 13.122% | 550,608 |
| `uniform.2.direct` | 492 | 19 | 20 | 19.495% | 578,855 |
| `uniform.2.shuffled` | 687 | 58 | 26 | 11.633% | 546,093 |
| `uniform.2.sign` | 691 | 62 | 24 | 11.347% | 544,315 |
| `uniform.2.weighted` | 695 | 59 | 27 | 10.782% | 542,749 |
| `uniform.4.constant` | 646 | 7 | 22 | 13.587% | 552,649 |
| `uniform.4.direct` | 544 | 24 | 29 | 15.167% | 563,489 |
| `uniform.4.shuffled` | 662 | 36 | 29 | 12.729% | 548,778 |
| `uniform.4.sign` | 662 | 37 | 28 | 13.338% | 551,406 |
| `uniform.4.weighted` | 669 | 34 | 29 | 12.459% | 548,728 |
| `uniform.8.constant` | 646 | 7 | 22 | 13.415% | 553,169 |
| `uniform.8.direct` | 574 | 40 | 27 | 13.536% | 557,139 |
| `uniform.8.shuffled` | 647 | 24 | 27 | 14.937% | 556,556 |
| `uniform.8.sign` | 632 | 21 | 28 | 15.633% | 557,545 |
| `uniform.8.weighted` | 639 | 26 | 27 | 13.880% | 554,110 |
| `uniform.16.constant` | 666 | 10 | 16 | 11.601% | 548,027 |
| `uniform.16.direct` | 596 | 45 | 50 | 12.709% | 553,774 |
| `uniform.16.shuffled` | 634 | 32 | 25 | 13.737% | 553,007 |
| `uniform.16.sign` | 642 | 29 | 31 | 14.165% | 552,659 |
| `uniform.16.weighted` | 637 | 21 | 23 | 12.888% | 551,994 |
| `uniform.32.constant` | 657 | 11 | 16 | 12.218% | 549,879 |
| `uniform.32.direct` | 637 | 71 | 60 | 10.192% | 546,396 |
| `uniform.32.shuffled` | 661 | 58 | 32 | 11.523% | 547,422 |
| `uniform.32.sign` | 660 | 45 | 27 | 12.686% | 549,934 |
| `uniform.32.weighted` | 591 | 13 | 21 | 13.167% | 554,962 |
| `uniform.48.constant` | 660 | 11 | 20 | 12.507% | 550,058 |
| `uniform.48.direct` | 665 | 56 | 46 | 8.632% | 541,771 |
| `uniform.48.shuffled` | 668 | 58 | 37 | 13.092% | 550,678 |
| `uniform.48.sign` | 662 | 63 | 37 | 13.471% | 551,748 |
| `uniform.48.weighted` | 614 | 17 | 29 | 11.856% | 550,386 |

| Improvement by first method | Mean saving pp [95%] | Better / worse | Streams up / down |
|---|---:|---:|---:|
| `uniform.2.sign-frozen` | -10.031 [-12.913, -7.376] | 33 / 247 | 0 / 26 |
| `uniform.2.sign-uniform.2.constant` | +1.775 [-0.350, +3.705] | 104 / 63 | 11 / 2 |
| `uniform.2.sign-uniform.2.direct` | +8.149 [+3.927, +12.202] | 348 / 149 | 26 / 6 |
| `uniform.2.sign-uniform.2.shuffled` | +0.286 [-0.075, +0.924] | 42 / 38 | 2 / 1 |
| `uniform.2.sign-uniform.2.weighted` | -0.565 [-2.252, +0.672] | 30 / 34 | 4 / 2 |
| `uniform.4.sign-frozen` | -12.021 [-15.059, -9.012] | 41 / 284 | 0 / 30 |
| `uniform.4.sign-uniform.4.constant` | +0.249 [-2.410, +2.592] | 128 / 112 | 13 / 8 |
| `uniform.4.sign-uniform.4.direct` | +1.829 [-2.007, +5.535] | 268 / 150 | 21 / 11 |
| `uniform.4.sign-uniform.4.shuffled` | -0.609 [-2.748, +1.615] | 109 / 109 | 6 / 10 |
| `uniform.4.sign-uniform.4.weighted` | -0.879 [-3.071, +0.950] | 78 / 85 | 10 / 8 |
| `uniform.8.sign-frozen` | -14.317 [-17.273, -11.514] | 40 / 313 | 0 / 32 |
| `uniform.8.sign-uniform.8.constant` | -2.218 [-4.708, -0.077] | 104 / 118 | 7 / 17 |
| `uniform.8.sign-uniform.8.direct` | -2.097 [-4.751, +0.557] | 227 / 169 | 13 / 19 |
| `uniform.8.sign-uniform.8.shuffled` | -0.696 [-2.159, +0.595] | 93 / 108 | 11 / 12 |
| `uniform.8.sign-uniform.8.weighted` | -1.753 [-3.970, +0.201] | 82 / 89 | 10 / 17 |
| `uniform.16.sign-frozen` | -12.849 [-15.888, -9.990] | 36 / 299 | 0 / 32 |
| `uniform.16.sign-uniform.16.constant` | -2.564 [-4.858, -0.512] | 150 / 174 | 12 / 18 |
| `uniform.16.sign-uniform.16.direct` | -1.456 [-4.954, +1.962] | 233 / 187 | 17 / 15 |
| `uniform.16.sign-uniform.16.shuffled` | -0.428 [-3.052, +2.073] | 129 / 121 | 13 / 14 |
| `uniform.16.sign-uniform.16.weighted` | -1.277 [-3.271, +0.466] | 112 / 107 | 15 / 16 |
| `uniform.32.sign-frozen` | -11.369 [-14.340, -8.652] | 40 / 285 | 0 / 32 |
| `uniform.32.sign-uniform.32.constant` | -0.468 [-2.334, +1.242] | 119 / 116 | 16 / 15 |
| `uniform.32.sign-uniform.32.direct` | -2.494 [-5.308, +0.210] | 210 / 187 | 12 / 20 |
| `uniform.32.sign-uniform.32.shuffled` | -1.162 [-5.047, +2.555] | 168 / 169 | 18 / 14 |
| `uniform.32.sign-uniform.32.weighted` | +0.481 [-2.153, +2.745] | 140 / 71 | 21 / 11 |
| `uniform.48.sign-frozen` | -12.155 [-15.344, -9.251] | 34 / 277 | 1 / 31 |
| `uniform.48.sign-uniform.48.constant` | -0.964 [-2.433, +0.505] | 143 / 141 | 12 / 20 |
| `uniform.48.sign-uniform.48.direct` | -4.839 [-7.458, -2.367] | 190 / 193 | 5 / 27 |
| `uniform.48.sign-uniform.48.shuffled` | -0.380 [-3.763, +2.889] | 138 / 144 | 16 / 16 |
| `uniform.48.sign-uniform.48.weighted` | -1.615 [-4.559, +0.910] | 147 / 99 | 16 / 16 |

## trained

| Method | Optimum /1024 | Both | False flips | Excess | Total ticks |
|---|---:|---:|---:|---:|---:|
| `frozen` | 639 | 23 | 26 | 10.907% | 548,428 |
| `native` | 577 | 64 | 92 | 8.629% | 547,695 |
| `first` | 630 | 10 | 21 | 8.336% | 540,790 |
| `second` | 637 | 2 | 13 | 15.835% | 557,631 |
| `typed` | 1024 | 314 | 0 | 0.000% | 507,902 |
| `privileged` | 861 | 228 | 68 | 1.440% | 514,480 |
| `uniform.2.constant` | 646 | 6 | 15 | 11.508% | 545,945 |
| `uniform.2.direct` | 472 | 32 | 38 | 19.513% | 577,861 |
| `uniform.2.shuffled` | 649 | 22 | 16 | 13.037% | 549,968 |
| `uniform.2.sign` | 667 | 33 | 16 | 11.220% | 544,092 |
| `uniform.2.weighted` | 648 | 14 | 15 | 11.615% | 546,724 |
| `uniform.4.constant` | 643 | 7 | 19 | 11.659% | 547,066 |
| `uniform.4.direct` | 576 | 63 | 66 | 13.979% | 558,226 |
| `uniform.4.shuffled` | 646 | 34 | 31 | 12.566% | 550,454 |
| `uniform.4.sign` | 733 | 101 | 32 | 8.090% | 535,117 |
| `uniform.4.weighted` | 702 | 65 | 30 | 8.872% | 539,589 |
| `uniform.8.constant` | 641 | 5 | 12 | 12.227% | 549,101 |
| `uniform.8.direct` | 586 | 52 | 45 | 13.050% | 554,675 |
| `uniform.8.shuffled` | 634 | 24 | 19 | 12.891% | 550,226 |
| `uniform.8.sign` | 771 | 135 | 44 | 5.556% | 528,032 |
| `uniform.8.weighted` | 756 | 114 | 35 | 6.475% | 531,274 |
| `uniform.16.constant` | 635 | 8 | 20 | 9.897% | 543,805 |
| `uniform.16.direct` | 645 | 72 | 55 | 11.600% | 548,281 |
| `uniform.16.shuffled` | 635 | 52 | 32 | 12.627% | 549,553 |
| `uniform.16.sign` | 816 | 173 | 49 | 4.043% | 522,350 |
| `uniform.16.weighted` | 790 | 161 | 55 | 4.291% | 524,487 |
| `uniform.32.constant` | 635 | 10 | 17 | 10.127% | 544,697 |
| `uniform.32.direct` | 693 | 88 | 46 | 8.630% | 539,484 |
| `uniform.32.shuffled` | 605 | 25 | 30 | 13.105% | 553,859 |
| `uniform.32.sign` | 824 | 185 | 51 | 2.935% | 519,270 |
| `uniform.32.weighted` | 792 | 160 | 51 | 3.265% | 522,438 |
| `uniform.48.constant` | 632 | 10 | 21 | 10.164% | 544,179 |
| `uniform.48.direct` | 747 | 112 | 36 | 6.798% | 532,675 |
| `uniform.48.shuffled` | 612 | 24 | 33 | 13.761% | 553,272 |
| `uniform.48.sign` | 841 | 200 | 55 | 2.389% | 516,645 |
| `uniform.48.weighted` | 794 | 163 | 48 | 3.160% | 522,238 |

| Improvement by first method | Mean saving pp [95%] | Better / worse | Streams up / down |
|---|---:|---:|---:|
| `uniform.2.sign-frozen` | -0.313 [-2.963, +2.302] | 167 / 139 | 10 / 15 |
| `uniform.2.sign-uniform.2.constant` | +0.288 [-1.608, +2.536] | 72 / 51 | 7 / 7 |
| `uniform.2.sign-uniform.2.direct` | +8.293 [+4.335, +12.268] | 348 / 153 | 26 / 6 |
| `uniform.2.sign-uniform.2.shuffled` | +1.817 [+0.000, +4.314] | 43 / 25 | 3 / 0 |
| `uniform.2.sign-uniform.2.weighted` | +0.395 [-0.437, +1.206] | 39 / 20 | 5 / 2 |
| `uniform.4.sign-frozen` | +2.817 [-0.050, +5.522] | 196 / 102 | 21 / 9 |
| `uniform.4.sign-uniform.4.constant` | +3.569 [+1.336, +6.168] | 145 / 55 | 18 / 4 |
| `uniform.4.sign-uniform.4.direct` | +5.889 [+3.010, +8.810] | 282 / 125 | 24 / 8 |
| `uniform.4.sign-uniform.4.shuffled` | +4.476 [+2.008, +7.228] | 153 / 66 | 14 / 2 |
| `uniform.4.sign-uniform.4.weighted` | +0.782 [+0.119, +1.483] | 66 / 35 | 13 / 5 |
| `uniform.8.sign-frozen` | +5.351 [+2.625, +7.985] | 229 / 97 | 25 / 7 |
| `uniform.8.sign-uniform.8.constant` | +6.672 [+4.017, +9.617] | 176 / 46 | 22 / 4 |
| `uniform.8.sign-uniform.8.direct` | +7.494 [+4.861, +10.488] | 276 / 91 | 27 / 5 |
| `uniform.8.sign-uniform.8.shuffled` | +7.335 [+4.605, +10.239] | 187 / 50 | 21 / 2 |
| `uniform.8.sign-uniform.8.weighted` | +0.919 [-0.529, +2.538] | 56 / 41 | 12 / 11 |
| `uniform.16.sign-frozen` | +6.864 [+4.602, +9.047] | 244 / 67 | 27 / 5 |
| `uniform.16.sign-uniform.16.constant` | +5.854 [+4.051, +7.761] | 241 / 60 | 26 / 4 |
| `uniform.16.sign-uniform.16.direct` | +7.557 [+5.069, +10.220] | 270 / 99 | 27 / 5 |
| `uniform.16.sign-uniform.16.shuffled` | +8.584 [+5.941, +11.387] | 223 / 42 | 26 / 2 |
| `uniform.16.sign-uniform.16.weighted` | +0.248 [-0.917, +1.400] | 69 / 43 | 15 / 13 |
| `uniform.32.sign-frozen` | +7.972 [+5.747, +10.062] | 246 / 61 | 30 / 2 |
| `uniform.32.sign-uniform.32.constant` | +7.192 [+5.259, +9.288] | 239 / 50 | 31 / 1 |
| `uniform.32.sign-uniform.32.direct` | +5.695 [+3.988, +7.424] | 229 / 98 | 28 / 4 |
| `uniform.32.sign-uniform.32.shuffled` | +10.170 [+7.919, +12.494] | 278 / 59 | 30 / 2 |
| `uniform.32.sign-uniform.32.weighted` | +0.330 [-0.663, +1.293] | 66 / 34 | 19 / 9 |
| `uniform.48.sign-frozen` | +8.518 [+6.590, +10.467] | 251 / 49 | 31 / 1 |
| `uniform.48.sign-uniform.48.constant` | +7.775 [+5.958, +9.803] | 259 / 50 | 31 / 1 |
| `uniform.48.sign-uniform.48.direct` | +4.409 [+3.015, +5.927] | 197 / 103 | 29 / 3 |
| `uniform.48.sign-uniform.48.shuffled` | +11.372 [+9.247, +13.652] | 280 / 51 | 32 / 0 |
| `uniform.48.sign-uniform.48.weighted` | +0.771 [-0.116, +1.738] | 75 / 28 | 19 / 11 |

## transfer

| Method | Optimum /1024 | Both | False flips | Excess | Total ticks |
|---|---:|---:|---:|---:|---:|
| `frozen` | 642 | 25 | 32 | 14.178% | 557,742 |
| `native` | 565 | 29 | 34 | 9.319% | 547,069 |
| `first` | 660 | 10 | 14 | 9.791% | 544,150 |
| `second` | 643 | 14 | 30 | 15.885% | 560,389 |
| `typed` | 1024 | 314 | 0 | 0.000% | 507,902 |
| `privileged` | 908 | 257 | 59 | 0.844% | 511,628 |
| `uniform.2.constant` | 657 | 12 | 21 | 12.180% | 549,552 |
| `uniform.2.direct` | 496 | 19 | 19 | 18.563% | 575,179 |
| `uniform.2.shuffled` | 663 | 23 | 21 | 13.682% | 553,599 |
| `uniform.2.sign` | 667 | 28 | 20 | 13.035% | 551,404 |
| `uniform.2.weighted` | 651 | 14 | 21 | 13.027% | 551,625 |
| `uniform.4.constant` | 654 | 13 | 21 | 12.475% | 550,401 |
| `uniform.4.direct` | 561 | 20 | 27 | 13.681% | 558,631 |
| `uniform.4.shuffled` | 665 | 33 | 24 | 13.138% | 551,972 |
| `uniform.4.sign` | 696 | 55 | 18 | 11.020% | 546,033 |
| `uniform.4.weighted` | 685 | 41 | 25 | 11.560% | 547,843 |
| `uniform.8.constant` | 655 | 9 | 17 | 12.817% | 552,815 |
| `uniform.8.direct` | 573 | 31 | 28 | 14.204% | 559,218 |
| `uniform.8.shuffled` | 659 | 26 | 22 | 13.518% | 553,587 |
| `uniform.8.sign` | 721 | 71 | 29 | 9.651% | 542,367 |
| `uniform.8.weighted` | 705 | 59 | 22 | 8.812% | 539,774 |
| `uniform.16.constant` | 657 | 11 | 18 | 11.091% | 547,688 |
| `uniform.16.direct` | 610 | 43 | 33 | 13.031% | 553,638 |
| `uniform.16.shuffled` | 651 | 39 | 30 | 13.656% | 553,370 |
| `uniform.16.sign` | 730 | 86 | 29 | 10.219% | 543,591 |
| `uniform.16.weighted` | 700 | 73 | 41 | 8.463% | 539,058 |
| `uniform.32.constant` | 655 | 10 | 21 | 11.217% | 548,029 |
| `uniform.32.direct` | 628 | 64 | 48 | 11.640% | 549,561 |
| `uniform.32.shuffled` | 641 | 41 | 39 | 13.405% | 554,852 |
| `uniform.32.sign` | 707 | 81 | 34 | 10.509% | 543,754 |
| `uniform.32.weighted` | 707 | 79 | 44 | 6.712% | 536,043 |
| `uniform.48.constant` | 654 | 11 | 14 | 11.661% | 548,745 |
| `uniform.48.direct` | 645 | 62 | 37 | 12.318% | 551,268 |
| `uniform.48.shuffled` | 659 | 52 | 34 | 13.335% | 553,359 |
| `uniform.48.sign` | 705 | 75 | 38 | 10.675% | 544,347 |
| `uniform.48.weighted` | 702 | 76 | 41 | 6.724% | 535,505 |

| Improvement by first method | Mean saving pp [95%] | Better / worse | Streams up / down |
|---|---:|---:|---:|
| `uniform.2.sign-frozen` | +1.143 [-0.909, +3.172] | 155 / 130 | 16 / 10 |
| `uniform.2.sign-uniform.2.constant` | -0.855 [-2.867, +1.207] | 82 / 72 | 6 / 8 |
| `uniform.2.sign-uniform.2.direct` | +5.528 [+1.494, +9.477] | 336 / 165 | 22 / 10 |
| `uniform.2.sign-uniform.2.shuffled` | +0.647 [+0.000, +1.655] | 39 / 35 | 3 / 0 |
| `uniform.2.sign-uniform.2.weighted` | -0.008 [-1.065, +0.916] | 35 / 19 | 5 / 2 |
| `uniform.4.sign-frozen` | +3.158 [+0.779, +5.510] | 186 / 132 | 20 / 10 |
| `uniform.4.sign-uniform.4.constant` | +1.455 [-0.536, +3.604] | 137 / 95 | 13 / 8 |
| `uniform.4.sign-uniform.4.direct` | +2.661 [-0.343, +5.674] | 271 / 136 | 21 / 11 |
| `uniform.4.sign-uniform.4.shuffled` | +2.118 [-0.077, +4.356] | 125 / 94 | 11 / 4 |
| `uniform.4.sign-uniform.4.weighted` | +0.540 [-0.669, +1.790] | 71 / 60 | 10 / 7 |
| `uniform.8.sign-frozen` | +4.527 [+1.951, +7.048] | 217 / 138 | 24 / 8 |
| `uniform.8.sign-uniform.8.constant` | +3.166 [+1.218, +5.232] | 135 / 69 | 17 / 6 |
| `uniform.8.sign-uniform.8.direct` | +4.553 [+1.982, +7.116] | 271 / 123 | 24 / 8 |
| `uniform.8.sign-uniform.8.shuffled` | +3.867 [+1.525, +6.377] | 139 / 77 | 16 / 6 |
| `uniform.8.sign-uniform.8.weighted` | -0.839 [-2.533, +0.754] | 79 / 63 | 10 / 15 |
| `uniform.16.sign-frozen` | +3.959 [+1.594, +6.334] | 225 / 137 | 24 / 8 |
| `uniform.16.sign-uniform.16.constant` | +0.872 [-1.421, +3.017] | 193 / 120 | 20 / 11 |
| `uniform.16.sign-uniform.16.direct` | +2.812 [-0.165, +6.072] | 254 / 134 | 21 / 11 |
| `uniform.16.sign-uniform.16.shuffled` | +3.437 [+0.584, +6.624] | 171 / 92 | 17 / 10 |
| `uniform.16.sign-uniform.16.weighted` | -1.756 [-4.318, +0.902] | 133 / 103 | 12 / 20 |
| `uniform.32.sign-frozen` | +3.669 [+1.236, +6.192] | 215 / 150 | 22 / 10 |
| `uniform.32.sign-uniform.32.constant` | +0.708 [-1.847, +3.475] | 171 / 119 | 17 / 14 |
| `uniform.32.sign-uniform.32.direct` | +1.131 [-1.370, +3.816] | 221 / 142 | 18 / 14 |
| `uniform.32.sign-uniform.32.shuffled` | +2.896 [-0.292, +6.235] | 199 / 133 | 22 / 10 |
| `uniform.32.sign-uniform.32.weighted` | -3.797 [-5.957, -1.660] | 103 / 103 | 10 / 22 |
| `uniform.48.sign-frozen` | +3.503 [+1.387, +5.855] | 202 / 139 | 24 / 8 |
| `uniform.48.sign-uniform.48.constant` | +0.986 [-1.831, +4.022] | 205 / 154 | 17 / 15 |
| `uniform.48.sign-uniform.48.direct` | +1.643 [-0.943, +4.381] | 225 / 165 | 21 / 11 |
| `uniform.48.sign-uniform.48.shuffled` | +2.660 [+0.177, +5.310] | 177 / 131 | 22 / 10 |
| `uniform.48.sign-uniform.48.weighted` | -3.951 [-5.717, -2.141] | 104 / 101 | 7 / 25 |
