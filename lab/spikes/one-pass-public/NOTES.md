# One-pass public deadline learning: results

Retrospective CPU spike, 2026-12-17. Plan and expectations (committed first): [PLAN.md](PLAN.md). Code: [lab/online_date/](../../online_date/). Tables: [results/tables.md](results/tables.md). Aggregates: [results/result.json](results/result.json), [results/counts.npz](results/counts.npz). Reproduction: [REPRODUCE.md](REPRODUCE.md).

> [!WARNING]
> **Exploratory reuse of a previously scored cohort**, not a fresh result and not a retention study. Same 1,232 practice jobs, 3,080 test rows, frozen Qwen3.5-9B features and 32 mapping blocks as the [earlier 4-receipt study](../../bank_dates/PROTOCOL.md). Public Banking77 text with made-up local deadline rules; not an official benchmark, no data about people. Intervals are conditional on this corpus, one encoder and one capture.

## Answer

With exactly one chosen plan and one success/failure bit per job (no counterfactual, no repeat, no future pool, no topic label, no memory, no replay), a linear softmax over the first-view pre-head state improves its own actions online. After 1,232 jobs the failure-aware learner picks the accepted deadline on 37.2% of unseen test rows (95% interval over 32 blocks 36.2 to 38.2) against 25.0% with no learning; the context-free learner stays at 24.9%, so this is not action prevalence. Main prediction in PLAN.md (C1 and C2 intervals above zero at 1,232 jobs, noise 0): **supported for this cohort and encoder only**.

Absolute performance is modest and not saturated: the 4-receipt full-vector ridge ceiling reaches 76.8% on identical features, and one-pass supervised SGD with the same optimizer reaches 52.7%. Much of the gap to the ridge ceiling is one-pass optimization, not only missing information.

## Methods in brief

128 workspaces (32 blocks x 4 rotations) from the published world (seed 20261713). Each block has its own independent permutation of all 1,232 practice jobs, shared by every learner and rotation; common random numbers for action draws and noise. Feature: view 0, pre-head channel, centred with the mean of **past** inputs only, then unit length (test rows use the serving mean, never updated). Learners see `(x)`, then `(x, action, bit)`. A strict provider answers one bit for the selected action, once per job, in order, charged per call. Noise level 0 and 0.1 flip the returned bit. Learning rates were frozen on fabricated data ([constants.json](../../online_date/constants.json)); nothing was tuned on real scores.

## Metrics (unseen greedy acceptance, % of 3,080 rows, mean of 32 blocks; noise 0)

| arm | receipts/job | 32 | 128 | 512 | 1232 |
|---|---|---|---|---|---|
| no learning (fixed first / uniform) | 0 | 25.0 | 25.0 | 25.0 | 25.0 |
| context free (bias only) | 1 | 25.0 | 25.0 | 25.1 | 24.9 |
| positive only | 1 | 25.7 | 26.4 | 27.8 | 30.5 |
| **failure aware (main)** | 1 | 26.2 | 27.9 | 32.3 | **37.2** |
| baseline policy gradient | 1 | 25.8 | 26.3 | 27.6 | 29.4 |
| epsilon failure aware | 1 | 26.8 | 30.0 | 35.7 | 44.0 |
| supervised SGD (privileged) | 4 | 28.5 | 33.7 | 42.9 | 52.7 |
| ridge (privileged) | 4 | 33.5 | 48.1 | 67.3 | 76.8 |

Paired block contrasts at 1,232 jobs, noise 0 (pp, 95% interval, blocks up/down): failure aware minus fixed +12.2 [+11.2, +13.2] 32/0; minus context free +12.2 [+11.2, +13.3] 32/0; minus positive only +6.7 [+5.3, +8.1] 31/1; minus baseline policy gradient +7.8 [+6.6, +8.9] 31/1; minus **epsilon failure aware −6.8 [−8.1, −5.6] 0/32**. Noise 0.1 lowers every learner (failure aware 34.2%) but keeps all gaps above context free (+9.3 [+8.4, +10.2]). Full tables at every prefix, both noise levels: [tables.md](results/tables.md).

Cost and regressions. Prequential (in-run, sampled actions) reward over the whole stream: failure aware 31.5% vs 25.0% uniform, +6.5 pp [+6.1, +6.9], so learning paid for its exploration inside the run. Exploration cost (greedy shadow minus realized reward) is 1.3 pp or less per window for the one-receipt learners. Versus no learning, failure aware improved 112,286 and regressed 64,266 of 394,240 (workspace, row) pairs at 1,232 jobs; 0 of 77 intents fell below 25% on average (min 27.6%). Positive only left 6 intents below 25%. The context-free learner collapses to one action (largest share 1.00), the main learner's largest action share is 0.59, ridge 0.26.

Charges: one-receipt learners 157,696 calls per noise level (128 workspaces x 1,232 jobs); privileged ceilings 630,784. Sizes: reader (`W`, `b`, FP64 mean) 98,320 bytes per workspace; writer adds 24 bytes of counters and no optimizer state; the serving file is fixed size (identical bytes at job 512 and at the end).

## Audits (all passed before measuring and in the run)

Poisoning every unchosen receipt cell with random bits left actions and state bit-identical for all five one-receipt rules, and **changed** the privileged supervised learner (the audit can fail). Flipping one returned bit changed nothing before it and something after it. Replacing raw rows after job t changed no feature, action or state up to t. Saving at job 512, rebuilding everything from the file and continuing reproduced actions and state bit-for-bit. Streaming and vectorized normalization agreed exactly. Initial states are all zero. Provider rejects repeated, skipped and out-of-range queries. Calendar receipts equal `lab/bank_dates/score.py` for both roles; all archive hashes in `lock.json` and `capture-seal.json` matched.

## Surprises and what the plan got wrong

- Expectation (d) was wrong: cumulative prequential reward beat uniform for every learning rule, not only the final policy.
- The plan's main rule is not the best one-receipt rule here: epsilon failure aware (greedy, 10% uniform exploration; same loss) beats it by 6.8 pp. Sampling the softmax explores less usefully than the epsilon rule at these learning rates. This is a result of a pre-listed comparator, not a retuned arm.
- Learning rates frozen on fabricated data are not optimal on the real features: x0.25 would have raised failure aware to 43.0% and x4 lowered it to 28.6% (sensitivity, reported not selected). The ordering in contrasts C1 to C4 held at all three rates for failure aware over positive only, but treat absolute levels as lower bounds for the method, not estimates of what a tuned learner would get.

## Limits and residual risk

One cohort that was scored before; one frozen encoder; 32 blocks as replicates (rotations are not independent of their block); one seed per block by precommit. No multiplicity correction across the listed contrasts. Fabricated-data freezing is a weak proxy for the real feature geometry. Linear softmax with a single raw view only; no other layers, no text comparator, no deployment or retention evidence. The results transfer to nothing beyond this made-up rule family. Do not read the 394,240 workspace-row pairs as independent customer utterances. Peak RSS 1.06 GB, 297 s CPU for the main run, one thread.

Next, if pursued: a fresh-family prospective run with the epsilon rule, a pre-declared learning-rate rule that does not depend on fabricated difficulty, and the earlier ridge head-versus-lexical comparator on the same one-receipt budget.
