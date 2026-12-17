# One-pass public deadline learning: plan

Classification: **spike** (engineering prototype plus retrospective CPU diagnostic). It states expectations before it reads any data. It is not an experiment verdict and it is not a campaign. Written and committed **before any archive file is opened**; the only things read so far are repository code, the protocols below, and directory listings (file names and sizes) of the read-only archive.

> [!WARNING]
> **Exploratory reuse of a previously scored cohort.** The 1,232 practice jobs and 3,080 test rows are the same Banking77 cohort scored by [the public-intent transfer study](../../bank_dates/PROTOCOL.md) with 4 receipts per job. This is not a fresh result and not a retention study. All outcomes are local-workspace assignments over a public text dataset, not an official Banking77 benchmark and not data about people. Upstream attribution is preserved as in `lab/bank_dates/PROTOCOL.md` (public Banking77 text; frozen Qwen3.5-9B host, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`).

## Question

Can a small pointwise model improve its own real actions online when each job gives **exactly one receipt**: one chosen plan and one success/failure bit? No counterfactual receipt, no repeated attempt, no future pool, no topic label, no external memory, no replay.

## Pre-exposure and limits (written first)

- Same cohort, same frozen features, same calendar, same 32 mapping blocks x 4 rotations as the earlier study. Earlier results are tracked in the repository; **this run does not open them before its own aggregates exist**.
- Constants are frozen on **fabricated** data only (see Freeze). No real score informs any constant, arm, grid or analysis choice.
- 128 workspaces share one 1,232-job practice set and one 3,080-row test set. Blocks are the replicates; rotations are not independent of their block. Intervals are conditional on this corpus, one frozen encoder and one pinned capture.
- Prefix curves are a within-stream learning diagnostic. They say nothing about retention, deployment, other encoders, or customers.
- Multiple contrasts are listed below without multiplicity correction.

## Decisions

1. **Data (read only).** `banking/trial/{practice,audit,gather}.json` (task metadata: start date, hidden intent, source index; no text) and `banking/gpujob/farm_voice/capture/{practice,audit}.pt`. The learner never receives the intent, the source index, or text. Intents appear only in the evaluator's receipt table.
2. **Verify before use.** SHA-256 of both `.pt` files and `start.json` against `capture-seal.json`; digest of practice/audit/gather against `lab/bank_dates/lock.json`; `both.sha` agrees with the sealed result directory; capture bank digest; host name and revision. Any mismatch stops the run.
3. **Feature.** Tensor `[rows, 4, 4096]`, rows ordered `(unique text, view)`. Channel 3 is the pre-head state (`lab/query_voice/run.py`: layers 7/15/23 then head). Use **view 0 only** (the raw request prompt): one inference per job. Restore duplicates through the label-free gather map (3,080 test rows, 1,232 practice rows). BF16 to FP32 exactly.
4. **Online normalization.** For job t: `x_c = x_t - mu_{t-1}`, `x_hat = x_c / max(||x_c||, 1e-12)`. `mu_{t-1}` is the FP64 mean of the t-1 raw inputs seen **before** this job (zero before the first). The current job updates the mean after it is used. No batch center, no future or pooled statistics. Test rows use the serving mean after t practice jobs and never update it.
5. **World.** Replicates `lab/bank_dates/score.py::receipts`: seed 20261713, 32 blocks, 4 rotations, workspace `w = 4*block + rotation`, deadlines `busday_offset(start, [1,2,4,7])`. Re-derive independently and assert equal to `score.receipts` and to the original `calendar()`.
6. **Practice order.** The 1,232 practice jobs are the existing stream's job set (unchanged: same dedupe, same shots). Each mapping block gets its **own independent permutation** of all 1,232 jobs, `default_rng([20261718, 1, block])`. The 4 rotations of a block share its permutation. Every learner sees the same permutation. This removes the original round-robin order that shows one job per intent in the first 77 jobs.
7. **Strict provider.** The learner loop is `x -> action -> provider.query(job, action) -> bit -> update`. The provider holds the sealed table and returns one bit for the single selected action. It charges 1 call per query, rejects a second query for a job, rejects out-of-order jobs, and exposes no table, intent, or other column. The privileged learners use a separate provider class that charges 4 per job. Noise: the provider flips a returned bit with probability q in {0, 0.1}, with draws common across learners (`default_rng([20261718, 4, block])`).
8. **Common random numbers.** Per block: permutation, two action uniforms `u1, u2`, and noise uniforms `v`, all indexed by job position and **shared by every learner, rotation and noise level** (`[20261718, 2|3|4, block]`). Learners differ only in what they do with them.
9. **Action rule (all acting learners).** Sample action `a = inverse-CDF(softmax(z), u1)` unless stated. Exploration is the policy's own entropy, so its cost is in the prequential reward.
10. **Model.** Linear softmax `z = x_hat W + b`, `W` zero-initialised `[4096,4]` float32, `b` zero `[4]`. Plain SGD, constant learning rate, no momentum, no weight decay, no clipping. Serving state is fixed-size.
11. **Learners (arms, 2 to 5 words each).**

| Arm | Receipts used | Acts by | Update (descent direction on logits `z`) |
|---|---|---|---|
| `fixed first` | none | action 0 | none |
| `uniform random` | none | `floor(4 u1)` | none |
| `context free` | 1 bit | softmax on bias only (`x_hat` := 0) | failure-aware rule below |
| `positive only` | 1 bit | softmax | success: `p - e_a`; failure: nothing |
| `failure aware` (**main**) | 1 bit | softmax | success: `p - e_a`; failure: `p_a (e_a - p)/(1 - p_a)`, so loss `-log(1 - p_a)` |
| `baseline policy gradient` | 1 bit | softmax | `(r - rbar)(p - e_a)`, `rbar` EMA of past rewards (alpha 0.05, start 0.25) |
| `epsilon failure aware` | 1 bit | greedy w.p. 0.9, else uniform (`u1 < 0.1` then `floor(4 u2)`) | same as failure aware |
| `supervised sgd` (ceiling) | **full 4-vector, 4 charged** | softmax | `p - e_y`, `y` = true action |
| `ridge privileged` (ceiling) | **full 4-vector, 4 charged** | not acting online | dual ridge, penalty 0.1, equal-weight one-hot channels, train-mean intercept, same online-normalized rows, refit at each prefix |

`p` = softmax of the current logits, `a` the taken action, `r` the observed bit (0/1), `e_a` one-hot. Failure update derivation: `d/dz_a [-log(1-p_a)] = p_a`, `d/dz_j = -p_a p_j/(1-p_a)` for `j != a`; every component is bounded by 1 because `sum_{j != a} p_j = 1 - p_a`.
12. **Frozen constants** (Freeze section): per-learner learning rate from a fixed grid on fabricated data; `epsilon = 0.1`; ridge penalty 0.1 (prior study); `alpha = 0.05`.
13. **Prefixes.** 32, 128, 512, 1232 jobs. At each prefix: unseen **greedy** acceptance on all 3,080 test rows per workspace, averaged over the 4 rotations of the block (32 block values). Also: mean probability on the true action (secondary), action-histogram collapse (largest share of one action on test rows), prequential reward.
14. **Prequential reward.** True success of the sampled action (noise-free indicator, evaluator side) cumulatively over the first t jobs and per window `(0,32], (32,128], (128,512], (512,1232]`. **Exploration cost** per window = mean greedy-shadow reward minus realized reward, where greedy-shadow is whether `argmax z` before the update would have matched the true action (evaluation only, never fed back). Baseline reference: `uniform random` realized reward.
15. **Serving state.** `np.savez` of fixed arrays, no pickle: `W`, `b`, `mu_sum` (FP64), `n`, `rbar`, `t`. Size does not depend on `t`. Reader = `W`, `b`, `mu`; writer = reader + counters (no optimizer state). Restart test: save at prefix 512, rebuild from file, continue, compare bytes with the uninterrupted run.
16. **Implementation.** Pure NumPy, one thread. Learners are vectorized over a replica axis (rotation x noise). A K=1 run is the reference; tests assert batched == independent runs.

### Pseudocode

```
frozen: eta[rule] from constants.json; eps=0.1; alpha=0.05; lambda=0.1
for block b in 0..31:                                   # replicate
    perm  = rng(b,1).permutation(1232)                  # independent per block
    u1,u2,v = rng(b,2|3|4).random(1232)                 # common random numbers
    X     = online_normalise(raw[perm])                 # past-only mean, unit rows
    for each learner L, rotation r, noise q:  state = zeros (W,b,rbar)
    for t in 0..1231:
        for each acting learner L:
            a    = L.act(X[t], u1[t], u2[t])            # sees x only
            bit  = provider_L.query(t, a) ^ (v[t] < q)  # one charged call
            L.update(X[t], a, bit)                      # sees (x, a, bit) only
        privileged: L.update_full(X[t], provider.query_full(t))   # 4 charged
        at t+1 in {32,128,512,1232}: audit X_test(mu_t) greedy acceptance
    export per-block counts
```

## Audits of the one-receipt constraint

A. **Poisoned counterfactuals (replay).** Record actions; rebuild the table keeping only the chosen cell per job and replacing every other cell with random bits; rerun. One-receipt learners must reproduce actions and state **bit-for-bit**. The privileged learners must **fail** this test (positive control for the audit).
B. **Bit invariance.** Flip the returned bit at job s: actions at jobs <= s are identical, and at least one later action differs for the main learner on the test stream.
C. **Future invariance.** Replace features after job t by random vectors: serving state and actions up to t are unchanged (normalizer and learner are causal).
D. **No teacher fields.** Initial states are identical across all 128 workspaces; learner modules do not import the world or provider (static AST check); `update` signatures are `(x, a, bit)`; the one-receipt provider has no full-vector method; second query of a job and out-of-order jobs raise.
E. **Charge accounting.** One-receipt learners are charged exactly `jobs` calls per workspace (157,696 per learner per noise level over 128 workspaces); privileged are charged `4 x jobs`.
F. **Batched equals reference** and online equals vectorized normalization (real block 0 included, tolerance recorded).

## Gates (stop on failure)

Hashes (Decision 2); counts 1,232 and 3,080; practice/test text intersection is not checked here (no text is read; the earlier qualification gate covers it); features finite and non-constant; gather maps cover all rows; calendar replication equals `score.receipts`; the fixed arm scores exactly 0.25; supervised ceiling above `fixed first` at the final prefix, otherwise the run is invalid (broken feature or world), not a result.

## Freeze (fabricated data only)

`lab/online_date/dev.py`: seeds 20261719; 77 intents x 16 jobs, d=512, class centers `s m_c` plus isotropic noise plus a large shared offset, within-class cosine rho in {0.15, 0.4, 0.7} (`s^2 = rho/(1-rho)`), 4 dev blocks x 4 rotations, 10 test rows per intent. For each SGD rule independently choose the learning rate from `{0.1, 0.316, 1, 3.16, 10, 31.6}` that maximises mean unseen greedy acceptance at the final prefix averaged over rho and dev blocks (ties: smaller). The grid, criterion and seeds are fixed here; the chosen values are written to `lab/online_date/constants.json` and committed **before** any archive read. Real data may sit outside this regime; that is a stated risk, not a reason to retune.

## Comparison method

Unit of analysis: mapping block (mean over its 4 rotations). Paired block differences on identical requests and identical receipts tables. Bootstrap: `default_rng(0).integers(0, 32, (10000, 32))`, 2.5/97.5 percentiles, as in `lab/bank_dates/score.py`. Report counts: charged receipts, audit rows improved/regressed versus `fixed first` per (workspace, row), per-intent mean acceptance versus 0.25 (number of the 77 intents below 0.25), block up/down.

Precommitted contrasts, each at all four prefixes and both noise levels, unseen greedy acceptance:

- C1 `failure aware` - `fixed first` (and `uniform random`, expected 0.25)
- C2 `failure aware` - `context free` (prevalence control)
- C3 `failure aware` - `positive only`
- C4 `failure aware` - `baseline policy gradient`
- C5 `failure aware` - `epsilon failure aware`
- C6 `supervised sgd` - `failure aware` and `ridge privileged` - `failure aware` (gap to ceilings)
- C7 prequential: `failure aware` realized reward minus `uniform random` realized reward, cumulative and per window; exploration cost per window.

Sensitivity (reported, never used to select): learning rate x0.25 and x4 for every SGD rule, noise 0 and 0.1.

## Expectations (stated before data; guesses, not thresholds)

Main prediction (the only one graded): **at 1,232 jobs, noise 0, `failure aware` has higher unseen greedy acceptance than both `fixed first` and `context free`, with the paired block interval excluding zero.** If it holds: supported for this cohort and encoder only. If the interval for C1 or C2 includes zero or is negative: not supported. If a gate fails: no verdict.

Other guesses, not graded: (a) `failure aware` leads `positive only` early (a failure still removes one of four actions; early success is only about 1 in 4); (b) noise 0.1 lowers every learner and keeps `failure aware` above `context free`; (c) both privileged ceilings exceed the one-receipt learners at every prefix; (d) prequential reward over the full stream is close to 0.25 for rules that explore heavily, so in-run payback is not guaranteed even if the final policy is good; (e) the majority action is nearly flat in prevalence (about 26%), so context-free gains are small.

## Go / no-go (engineering, not a scientific verdict)

- **Go: scale to a fresh-family prospective test** if all audits A-F and gates pass, C1 and C2 both have intervals above zero at 1,232 and noise 0, and the gain survives noise 0.1 for C2.
- **Go with caveat** if C1 holds but `positive only` or `baseline policy gradient` match the main rule (C3/C4 include zero): the cheaper simple rule is the recommendation, not the failure-aware loss.
- **No-go** for this rule at this stream length if C2 includes zero at 1,232: one bit per job did not beat learning action prevalence.
- **Stop and fix** if audit A fails for a one-receipt learner or passes for a privileged one.
- Cost-benefit note regardless: receipts per job 1 versus 4; report acceptance per charged receipt for the ceilings.

## Outputs

Full artifacts (per-workspace counts, serving states) under `ignored/online_date/`. Committed: only aggregate numbers (per-block counts at prefixes, summary tables, config, pins), no text, no feature tensors, no archive-derived records. Target under 3 MB in git. Constrained to CPU, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, 3 GB, about 35 CPU minutes.

## Commit order

1. this plan; 2. code and frozen constants; (measure); 3. aggregate records; 4. test fixtures; 5. unit tests; 6. reproducibility notes. Tests are run locally before measuring but committed after, as ordered above; the reproducibility commit states this.
