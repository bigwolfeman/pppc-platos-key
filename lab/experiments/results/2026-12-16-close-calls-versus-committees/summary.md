# Do nine readers beat one?

No clear advantage on the principal comparison. Fresh streams after the [first study](../2026-12-16-disagreement-guided-practice/summary.md), using just one uniformly nominated rival per situation for every method. No further search for the rival. Each reader still learns from its own 32 pairs. Tasks and seeds changed; treat this as a test of the same idea, not a bitwise repetition. Voting's 32-comparison advantage vs uniform was not clear either, unlike in the first study. The aggregate d5 reference count was identical for voting, normalized margin and uniform (243/1,536), but the selected actions and profit often differed.

**Cost.** Mean measured CPU milliseconds per eight-task block for selection plus update, excluding shared nomination, rendering and simulation: vote 1.330, close 0.300, normalized 0.268, short 0.169, geometry 0.330 and uniform 0.247. Shared nomination added 0.217 ms per block. CPU process time, not a latency guarantee. Only voting maintained the nine extra models. All policies deploy one 17-coefficient reader. `close` uses the minimum absolute predicted profit difference, `normalized` divides it by feature-difference norm, `short` uses the smallest norm without predictions, `geometry` uses normalized ridge leverage. These are numerical state representations. No paid inference or language model.

**What they asked about.** Among 768 verified pairs per learner, uniform selected 66 tied outcomes, voting 54, close 100 and normalized 24. Median absolute profit differences were respectively 180, 110, 80 and 100. The normalized criterion is a distance to the reader's indifference plane in difference coordinates, up to factors common to a slate. The data show a diagnostic association, not which feature caused an improvement. See [acquisition](acquisition.json).

[Protocol](../../../close_call/PROTOCOL.md) · [all estimates and intervals](result.json) · [decisions](decisions.json.gz) · [execution results](rows.json.gz) · [receipts](receipts/). Locked `bf646d7`, measured `f9062dc576cc9826e26ec95e28fbddaa3e58502e`. Same original benchmark simulator, non-official custom Farm schedule. 6,144 practice opportunities and 2,304 audit tasks. All 5,468 practice plus 21,677 held-out simulation outcomes independently replayed by schedule digest and manual inventory ledger. The raw run is in `ignored/experiment-artifacts/close-calls-versus-committees-f9062dc/run/`. No split overlap. Four isolated stages; choice digest `cb4827f46e914dbd224e10003a9406805323d6f19406d0ea0b356a9e2f32414e`. Reader tensor axes: stream, checkpoint (4/8/16/32), arm in `lab.close_call.policy.ARMS` order, coefficient. Compare the decompressed rows with `lab.close_call.run.compare`. Paired 95% intervals over whole streams; all except the registered primary are secondary.

## Difficulty 5 · 1,536 tasks

Mean executed relative score after each practice budget; counts at 32. Best allows ties. Reference = reaching the upstream target, not necessarily optimality.

| Policy | 4 | 8 | 16 | 32 | Mean profit | Reference | Best at fork |
|---|---:|---:|---:|---:|---:|---:|---:|
| close | 0.63734 | 0.70804 | 0.75254 | 0.76720 | 2694.25 | 241/1536 | 1005/1536 |
| geometry | 0.66002 | 0.69310 | 0.75398 | 0.77571 | 2719.64 | 242/1536 | 909/1536 |
| normalized | 0.66939 | 0.74407 | 0.77028 | 0.77533 | 2725.33 | 243/1536 | 1136/1536 |
| oracle | 0.80751 | 0.80751 | 0.80751 | 0.80751 | 2822.20 | 293/1536 | 1536/1536 |
| rate | 0.58517 | 0.58517 | 0.58517 | 0.58517 | 2003.30 | 63/1536 | 89/1536 |
| short | 0.66845 | 0.69875 | 0.71849 | 0.75586 | 2648.33 | 232/1536 | 829/1536 |
| uniform | 0.64001 | 0.69006 | 0.74724 | 0.76944 | 2704.24 | 243/1536 | 1095/1536 |
| vote | 0.65342 | 0.71733 | 0.76681 | 0.77318 | 2718.63 | 243/1536 | 1110/1536 |

| 32 comparisons: A minus B | Relative difference [95% interval] | Task wins / losses / ties | Streams up / down / tied |
|---|---:|---:|---:|
| vote-uniform | +0.00375 [-0.00239, +0.01002] | 110/79/1347 | 11/13/0 |
| vote-close | +0.00598 [-0.00126, +0.01331] | 174/95/1267 | 13/10/1 |
| vote-normalized | -0.00214 [-0.00726, +0.00284] | 44/93/1399 | 8/14/2 |
| vote-short | +0.01732 [+0.00563, +0.03110] | 473/164/899 | 17/7/0 |
| vote-geometry | -0.00253 [-0.00663, +0.00142] | 380/200/956 | 10/14/0 |
| close-uniform | -0.00224 [-0.00934, +0.00470] | 142/185/1209 | 11/12/1 |
| normalized-uniform | +0.00589 [-0.00088, +0.01245] | 128/58/1350 | 13/8/3 |
| short-uniform | -0.01358 [-0.02572, -0.00255] | 171/436/929 | 5/19/0 |
| geometry-uniform | +0.00627 [+0.00092, +0.01188] | 220/360/956 | 15/9/0 |
| uniform-rate | +0.18427 [+0.17472, +0.19370] | 1278/231/27 | 24/0/0 |
| vote-rate | +0.18801 [+0.17906, +0.19671] | 1278/226/32 | 24/0/0 |

## Difficulty 3 · 768 tasks

Mean executed relative score after each practice budget; counts at 32. Best allows ties. Reference = reaching the upstream target, not necessarily optimality.

| Policy | 4 | 8 | 16 | 32 | Mean profit | Reference | Best at fork |
|---|---:|---:|---:|---:|---:|---:|---:|
| close | 0.81897 | 0.91245 | 0.96645 | 0.99146 | 1079.71 | 438/768 | 596/768 |
| geometry | 0.84970 | 0.88869 | 0.96585 | 0.98055 | 1067.50 | 404/768 | 541/768 |
| normalized | 0.86624 | 0.94432 | 0.98743 | 0.99747 | 1086.30 | 447/768 | 610/768 |
| oracle | 1.01831 | 1.01831 | 1.01831 | 1.01831 | 1108.58 | 490/768 | 768/768 |
| rate | 0.79770 | 0.79770 | 0.79770 | 0.79770 | 855.99 | 146/768 | 156/768 |
| short | 0.86994 | 0.90098 | 0.93304 | 0.96478 | 1050.66 | 384/768 | 503/768 |
| uniform | 0.82572 | 0.88678 | 0.95622 | 0.98566 | 1073.12 | 431/768 | 572/768 |
| vote | 0.83220 | 0.90975 | 0.98023 | 0.98786 | 1076.10 | 434/768 | 586/768 |

| 32 comparisons: A minus B | Relative difference [95% interval] | Task wins / losses / ties | Streams up / down / tied |
|---|---:|---:|---:|
| vote-uniform | +0.00220 [-0.00777, +0.01113] | 53/40/675 | 10/9/5 |
| vote-close | -0.00360 [-0.01102, +0.00376] | 53/61/654 | 7/12/5 |
| vote-normalized | -0.00961 [-0.01922, -0.00134] | 31/57/680 | 6/14/4 |
| vote-short | +0.02307 [+0.01288, +0.03326] | 132/37/599 | 18/4/2 |
| vote-geometry | +0.00731 [-0.00119, +0.01611] | 120/73/575 | 13/9/2 |
| close-uniform | +0.00580 [-0.00310, +0.01519] | 68/47/653 | 13/9/2 |
| normalized-uniform | +0.01181 [+0.00444, +0.01998] | 54/14/700 | 14/5/5 |
| short-uniform | -0.02087 [-0.03029, -0.01195] | 27/115/626 | 5/18/1 |
| geometry-uniform | -0.00511 [-0.01339, +0.00369] | 65/101/602 | 7/14/3 |
| uniform-rate | +0.18796 [+0.17422, +0.20044] | 591/26/151 | 24/0/0 |
| vote-rate | +0.19016 [+0.17982, +0.20077] | 590/17/161 | 24/0/0 |
