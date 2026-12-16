# What earns one verified comparison?

Nine Poisson-resampled linear readers voted on which of two legal continuations would earn more. Every learner got **one pair per eight previously unseen situations**, 32 pairs in a stream. At deployment each used only one 17-weight linear score vector fit on its own observations. On harder tasks joint disagreement chose a best available action 1,126/1,536 times vs 986/1,536 for uniform. The lift in crossing the full-game reference was much smaller: 245 vs 236. Only 303 references could be reached by changing this one event even in hindsight. No claim about solving the full game.

## Comparing questions with answers

`uniform` randomizes both. `task` chooses by vote after nominating one random rival per task. `rival` chooses by vote inside the same random task as uniform. `joint` maximizes the minority vote fraction across the full union of pairs. `spread` maximizes standard deviation of predicted value differences, and `geometry` selects a low-coverage unit difference direction without querying a trained reader for acquisition. `rate` is the fixed routine. `oracle` uses the actual test outcomes, not deployable. Joint and geometry can favor large menus. No optimizer received outcomes from other methods. The table below summarizes what was selected, not the full population.

| Method | Comparisons | Mean minority vote | Median absolute profit gap | Rival wins | Ties | Mean distinct crop pairs per stream |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 768 | 0.125 | 160 | 394 | 58 | 21.38 |
| Situation | 768 | 0.344 | 110 | 392 | 38 | 18.33 |
| Rival | 768 | 0.281 | 110 | 359 | 59 | 18.96 |
| Joint | 768 | 0.413 | 30 | 399 | 37 | 15.54 |
| Spread | 768 | 0.054 | 155 | 502 | 1 | 5.42 |
| Geometry | 768 | 0.125 | 155 | 242 | 60 | 17.04 |

Spread found the most immediate improvements, yet exposed only 5.42 ordered crop pairs per stream and generalized poorly. Vote disagreement found smaller differences and fewer distinct pairs than uniform but did better on new work. Descriptive associations are not causal explanations. Votes include half votes for exact-zero model outputs; a divided committee is not a calibrated probability. Geometry's slightly higher mean d5 score with fewer best actions illustrates why error costs and exact choices differ.

## Evidence and costs

[Protocol](../../../committee/PROTOCOL.md), [scores and 24-stream intervals](result.json), [assignments](assignments.jsonl.gz), [verified labels](feedback.json.gz), [choices](decisions.json.gz), [outcome rows](rows.json.gz), [acquisition](acquisition.json), [receipts](receipts/). Locked `070889b`, executed `6d3dc191b51f538a910e57340fc64effb5fa76da`. Disjoint catalog sets, same underlying crop universe, unmodified SelfImprove-Bench Farm grading and adapted schedule. No LLM or GPU; no official benchmark claim. The 24 disjoint streams are resampled as whole units, not the 2,304 held-out tasks or the 6,144 practice worlds. Each has its own readers. One primary; other contrasts descriptive. Actual exposure is restricted to selected outcomes; the simulator internally creates reference schedules, never passed into the feature interface.

One CPU thread. Six arms each logically consume 1,536 practice submissions (768 pairs). 6,407 distinct submissions were actually needed after sharing identical requests within windows. Each assignment was appended before verification. Frozen decision digest `81201e52acdcf9b7845b86f5ecc1d33f3d143c67a18c297e9a64ae47d30aec82` before executing 21,629 held-out continuations. Separate replay checked each of 28,036 submitted schedule hashes, inventory, operation order and profit; independent stream resampling reproduced score intervals. The direct uniform sampler used 0.156 CPU seconds over 768 blocks; joint selection used 0.908 s with the full diagnostic stack. All arms in this harness evaluated all diagnostics; not a standalone implementation cost comparison. Study wall times inside prepare/practice/choose/grade were 17.60/18.93/2.63/25.01 seconds. No inference-time voters. Reader bank: axes stream, checkpoint (4/8/16/32), arm in `lab.committee.policy.ARMS` order, feature index. Recompute `lab.committee.stats.compare` on decompressed `rows.json.gz`. Raw workspace mirrored at `ignored/experiment-artifacts/disagreement-guided-practice-6d3dc19/run/`.

## Difficulty 5 · 1,536 tasks

Mean executed relative score after each practice budget; counts at 32. Best allows ties. Reference = reaching the upstream target, not necessarily optimality.

| Policy | 4 | 8 | 16 | 32 | Mean profit | Reference | Best at fork |
|---|---:|---:|---:|---:|---:|---:|---:|
| geometry | 0.68094 | 0.72529 | 0.76829 | 0.78273 | 2736.95 | 245/1536 | 979/1536 |
| joint | 0.65957 | 0.72994 | 0.76771 | 0.78023 | 2732.18 | 245/1536 | 1126/1536 |
| oracle | 0.81270 | 0.81270 | 0.81270 | 0.81270 | 2828.45 | 303/1536 | 1536/1536 |
| rate | 0.59262 | 0.59262 | 0.59262 | 0.59262 | 2019.93 | 75/1536 | 83/1536 |
| rival | 0.66287 | 0.70732 | 0.75550 | 0.77016 | 2694.66 | 241/1536 | 1059/1536 |
| spread | 0.62432 | 0.61113 | 0.62107 | 0.66521 | 2321.53 | 113/1536 | 358/1536 |
| task | 0.65995 | 0.71489 | 0.77295 | 0.78005 | 2731.39 | 244/1536 | 1121/1536 |
| uniform | 0.64014 | 0.69857 | 0.73877 | 0.76070 | 2663.27 | 236/1536 | 986/1536 |

| 32 comparisons: A minus B | Relative difference [95% interval] | Task wins / losses / ties | Streams up / down / tied |
|---|---:|---:|---:|
| joint-uniform | +0.01953 [+0.01244, +0.02793] | 225/23/1288 | 21/2/1 |
| task-uniform | +0.01935 [+0.01181, +0.02840] | 222/11/1303 | 21/1/2 |
| rival-uniform | +0.00946 [-0.00043, +0.01799] | 186/58/1292 | 18/5/1 |
| joint-task | +0.00018 [-0.00340, +0.00360] | 58/66/1412 | 11/11/2 |
| joint-rival | +0.01007 [-0.00028, +0.02324] | 144/61/1331 | 12/11/1 |
| spread-uniform | -0.09549 [-0.11431, -0.07478] | 135/774/627 | 3/21/0 |
| geometry-uniform | +0.02203 [+0.01350, +0.03142] | 334/215/987 | 21/3/0 |
| joint-spread | +0.11502 [+0.09422, +0.13371] | 952/117/467 | 24/0/0 |
| joint-geometry | -0.00250 [-0.00658, +0.00197] | 309/152/1075 | 9/15/0 |
| uniform-rate | +0.16808 [+0.15629, +0.17850] | 1260/257/19 | 24/0/0 |
| joint-rate | +0.18761 [+0.17790, +0.19709] | 1285/225/26 | 24/0/0 |

## Difficulty 3 · 768 tasks

Mean executed relative score after each practice budget; counts at 32. Best allows ties. Reference = reaching the upstream target, not necessarily optimality.

| Policy | 4 | 8 | 16 | 32 | Mean profit | Reference | Best at fork |
|---|---:|---:|---:|---:|---:|---:|---:|
| geometry | 0.87291 | 0.92475 | 0.97045 | 0.98729 | 1080.28 | 437/768 | 562/768 |
| joint | 0.84442 | 0.91936 | 0.97054 | 0.99742 | 1090.78 | 456/768 | 587/768 |
| oracle | 1.01977 | 1.01977 | 1.01977 | 1.01977 | 1114.71 | 512/768 | 768/768 |
| rate | 0.79746 | 0.79746 | 0.79746 | 0.79746 | 859.11 | 161/768 | 140/768 |
| rival | 0.83104 | 0.88925 | 0.96305 | 0.98622 | 1078.00 | 443/768 | 552/768 |
| spread | 0.77056 | 0.76316 | 0.78579 | 0.83683 | 918.49 | 182/768 | 228/768 |
| task | 0.83978 | 0.91145 | 0.98622 | 0.99576 | 1089.11 | 453/768 | 583/768 |
| uniform | 0.80999 | 0.87564 | 0.94076 | 0.96793 | 1059.08 | 418/768 | 511/768 |

| 32 comparisons: A minus B | Relative difference [95% interval] | Task wins / losses / ties | Streams up / down / tied |
|---|---:|---:|---:|
| joint-uniform | +0.02950 [+0.01738, +0.04257] | 115/27/626 | 20/2/2 |
| task-uniform | +0.02784 [+0.01720, +0.03936] | 100/22/646 | 20/2/2 |
| rival-uniform | +0.01829 [+0.00811, +0.02943] | 74/30/664 | 16/4/4 |
| joint-task | +0.00166 [-0.00295, +0.00620] | 44/35/689 | 11/9/4 |
| joint-rival | +0.01120 [+0.00061, +0.02456] | 74/30/664 | 12/7/5 |
| spread-uniform | -0.13109 [-0.15631, -0.10346] | 22/368/378 | 1/23/0 |
| geometry-uniform | +0.01937 [+0.00620, +0.03309] | 118/61/589 | 15/9/0 |
| joint-spread | +0.16059 [+0.13202, +0.18575] | 445/14/309 | 24/0/0 |
| joint-geometry | +0.01013 [+0.00460, +0.01643] | 78/51/639 | 17/5/2 |
| uniform-rate | +0.17046 [+0.15373, +0.18625] | 582/61/125 | 24/0/0 |
| joint-rate | +0.19996 [+0.19158, +0.20829] | 600/8/160 | 24/0/0 |
