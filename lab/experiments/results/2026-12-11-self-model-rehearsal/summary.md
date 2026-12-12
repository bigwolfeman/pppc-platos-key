# Self model rehearsal: first CPU experiment

Synthetic one-step control, not an LLM or sleep experiment. 256 independent worlds, two learners with different planted biases per world. Mean squared error (MSE) on the noiseless final outcome, lower is better; 589,824 forecasts per arm. The 65,536 decisions per arm include unreachable goals. `fixed` and `broken` count changes from no update. Only the paired contrast of own vs partner MSE is primary. All intervals resample 256 whole worlds.

| Rehearsal or reference | Final MSE | Goals reached / 65,536 | Fixed | Broken |
|---|---:|---:|---:|---:|
| No update | .031295 | 29,004 | 0 | 0 |
| Positive replay | .010998 | 39,519 | 11,688 | 1,173 |
| Random observed | .009163 | 40,666 | 12,380 | 718 |
| Random imagined | .008478 | 41,329 | 12,798 | 473 |
| Contrasting pair | .011482 | 39,202 | 11,192 | 994 |
| Adversarial failure | .007434 | 42,636 | 15,700 | 2,068 |
| Nearest boundary pair | .012771 | 38,447 | 10,635 | 1,192 |
| Own error targeting | .019411 | 34,184 | 11,093 | 5,913 |
| Partner error targeting | .016740 | 36,392 | 10,514 | 3,126 |
| Final discrepancy only | .016557 | 35,476 | 13,241 | 6,769 |
| Self-confirmation | .031295 | 29,004 | 0 | 0 |
| Fit all 64 transitions | .000431 | 50,749 | 21,773 | 28 |
| Shared reconstruction | .000197 | 51,034 | 22,098 | 68 |
| True simulator planner | 0 | 51,232 | — | — |

The primary own minus partner MSE was +.002671 [+.001582, +.003700]. Own minus endpoint was +.002854 [+.001844, +.003912]. Own vs no update success improved 7.90 percentage points [7.12, 8.69]. The shared reconstruction is a reference with all data and a more accurate population prior. Rehearsing the model's own exact targets is an algebraic identity for this update, not a general theorem about self-training.

Counts came from `rows.jsonl`. `selection.jsonl` contains the proposal indices and local error scores. In 142/256 worlds fewer than eight positive outcomes required cycling those outcomes. No other selector needed shortage filling. All gates passed. Reproduce from the source commit in `result.json` with `OPENBLAS_NUM_THREADS=1 python -m lab.reflective_replay.run mode=registered` from a clean clone. The smoke uses `mode=smoke`.
