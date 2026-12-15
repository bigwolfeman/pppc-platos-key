# Correcting a strong planner: results

Commit of code and protocol: `ab929df5af264be8a4c91408250710902329e30d` (receipts carry it). [Protocol](../../../strong_repair/PROTOCOL.md).
Seeds 820000-829999 only; [split](../../../strong_repair/split.json). Practice: 32 d3 + 32 d5 tasks; holdouts 64 d3, 128 d5.
Files: `result.json` (all contrasts), `rows.json` (per task per arm official score/profit/plan hash), `proposals.json` (sealed schedules, operation order), `forks.json` (practice counterfactual outcomes), `losses.json`, `weights/*.npz`, `receipts/` (trial) and `smoke-receipts/`. Task prompts/private tasks are regenerable from seeds (hashes in receipts).

## Practice (64 tasks, trial receipt)

- Simulator calls: 1,528 rollouts, each verified once with the Farm scorer (`FarmBenchmark.play`): 256 full expert heads + 1,272 forced continuations at 167 forks. Practice CPU 10.7 s. All four learned arms reuse them.
- Of 167 forks, 166 had unequal raw continuation profits but only 19 had unequal fallback-aware (kept) values; 13 of 64 tasks had any alternative beating the retained three heads, 44 any beating head 0 itself. Head 0 alone was best in 0 of 64 tasks (expert heads 1-3 already matched or beat it).
- Pairs: 4,925, of which 199 strict under kept labels (4,726 ties, no direction) vs 4,809 strict raw (no_fallback).

## Holdout mean official relative score (n=64 d3, n=128 d5)

| arm | d3 score | d3 success | d5 score | d5 success |
|---|---|---|---|---|
| expert4 (four expert heads) | 1.05192 | 52/64 | 1.14965 | 105/128 |
| repair (targeted, fallback-aware) | 1.07101 | 57/64 | 1.14997 | 106/128 |
| crop_only | 1.05192 | 52/64 | 1.14965 | 105/128 |
| no_fallback | 1.06285 | 56/64 | 1.15883 | 106/128 |
| inverted sham | 1.05192 | 52/64 | 1.14965 | 105/128 |
| weak_swap | 1.06198 | 59/64 | 1.14965 | 105/128 |

## Paired differences (10,000 whole-task draws, 95% percentile)

| contrast | d3 | d5 |
|---|---|---|
| repair - expert4 (main on d5) | +0.01909 [0.00504, 0.03624], 9 better 0 worse 55 tie | +0.00032 [0.00000, 0.00082], 2 better 0 worse 126 tie |
| repair - crop_only | +0.01909 [0.00504, 0.03624] | +0.00032 [0.00000, 0.00082] |
| repair - weak_swap | +0.00903 [-0.00138, 0.02107], 9/4/51 | +0.00032 [0.00000, 0.00082], 2/0/126 |
| repair - no_fallback | +0.00816 [-0.00460, 0.02068], 8/2/54 | -0.00886 [-0.01972, -0.00037], 0/9/119 |
| no_fallback - expert4 | +0.01093 [0.00173, 0.02263], 5/0/59 | +0.00918 [0.00072, 0.02011], 11/0/117 |
| weak_swap - expert4 | +0.01006 [0.00246, 0.01975], 7/0/57 | 0.00000, 0/0/128 |

d5 repair - expert4 profit: +1.25 per task [0, 3.1], 2 higher of 128. Plans changed vs expert4: repair 9/64 (d3), 5/128 (d5; 3 of those changed plans with no profit change). Slot-0 proposal won in d5: repair 2, no_fallback 30, expert4 8, weak_swap 0. Regressions where head 0 was the unique best: 0. Inference: 4 trajectories per arm; mean CPU per task, d5: expert4 4.1 ms, repair 4.9 ms. All gates passed (smoke: 4 practice + 4 test tasks, 24 grades).

## Independent replay and limits

A second inventory and cash ledger reproduced all 1,152 executed holdout profits and verified the three retained heads' cash values were identical across methods within each task. The removed slot was uniquely best on **0/64 d3 and 0/128 d5** tasks. Therefore a loss against the original four-head maximum was not possible here, provided the other proposals were untouched and the cash selector accurate. Zero observed regressions in this study is **not** evidence of skill preservation. A new slot or distribution may not be so forgiving. The unadjusted-profit control improved 11 of the hard cases vs 2 with the fallback-aware loss. This was not the main hypothesis.

The independent CPU driver used argparse and committed constants rather than the repository's requested Hydra entry point, a tooling deviation. W&B was waived. The full raw output is under `ignored/experiment-artifacts/strong-repair-ab929df/`; no new run was made to change tooling. The implemented expert priority is the underlying engine log priority **plus** `expert.adjust`, then the residual; `expert.adjust` returns an offset, not the complete score. See `lab/strong_repair/learn.py` for the target calculation and `run.py` for the decision-time rule.
