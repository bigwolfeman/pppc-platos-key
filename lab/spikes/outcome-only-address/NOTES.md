# Outcome-only addressing spike

Retrospective CPU spike on closed data, 2026-12-17. Not a confirmation, no hypothesis, no verdict word. A separate prospective trial is owned elsewhere. Question: can a gate learn from **executed outcomes alone** which of two frozen value functions to trust on expressions it never trained on? Related: [activation addressing](../../experiments/results/2026-12-17-activation-addressing/summary.md), [route-repair spike](../route-repair/NOTES.md) (that one used polarity tags; this one does not), [paired-route protocol](../../paired_route/PROTOCOL.md).

## Data (all existing, nothing new is measured)

- `compiled.npz`, `scores.npz`, `routes.npz` and the executor `cost.npz` ([nearby-semantic-changes](../../experiments/results/2026-12-16-nearby-semantic-changes/cost.npz)) are tracked. Costs are SQLite ticks, shape (512 families, 2 worlds, plan 0/1).
- Frozen layer-15 two-view states `audit.pt` (512 × 6 styles × 4096) come from the read-only archive; they stay ignored. The run checks the file SHA-256 against the capture manifest.
- Styles in column order: standard, benign, near, far, explicit, number. Standard and benign read world 0; the other four read world 1. 32 streams of 16 consecutive families, each stream with its own frozen pair of value branches `(positive, negative)`.
- Gate input is the state `x` only. Training label comes from outcomes only. The learner never sees a style id, text, polarity, counterpart state or any test cost.

## Design

```
frozen: for stream s: branch vectors v_pos[s], v_neg[s] (from compiled.npz)
for every job (family i, style j) with state x, world w(j):
    a_pos = [x . v_pos > 0], a_neg = [x . v_neg > 0]           # branch plan choices
    c_pos = cost[i, w, a_pos], c_neg = cost[i, w, a_neg], best = min cost[i, w]
    kind  = agree   if a_pos == a_neg                          # zero information about the branch
          | tie     if a_pos != a_neg and c_pos == c_neg       # zero information (equal ticks)
          | informative otherwise
    label = negative-better if c_neg < c_pos else positive-better      # informative only
    weight_sign = 1 ; weight_cost = |c_neg - c_pos| / best      # fraction of cheaper plan, scale-free
fit_gate(X, label, weight):          # same form as the original gate
    mu_neg, mu_pos = weighted means of states per label
    delta = mu_neg - mu_pos ; mid = (mu_neg + mu_pos) / 2
    route negative iff (x - mid) . delta > 0
    one label class absent -> constant branch; no informative job -> positive branch (counted)
direct classifier: same learner on x, label = cheaper plan, no branches (control)

for every stream s, split its 16 families into halves H0 = first 8, H1 = last 8   (also parity split)
for direction in (H0 -> H1, H1 -> H0):                       # reversed splits, every family tested once
    practice = H_from, test = H_to ; assert disjoint families
    for k in 1, 2, 4, 8:                                     # observed practice jobs per training style
        for draw in fixed seeds (single draw at k = 8):
            paired:   pick k families, use their standard AND near jobs (paired supervision, counted)
            disjoint: pick k families for standard and k other families for near (k <= 4)
            fit sign gate, cost gate, sign/cost direct classifier, best constant, random direction
            score all six styles on the test families
controls: frozen original gate, random direction, direct classifiers, always positive, always negative,
          best constant branch from practice, privileged true-sign routing (style known),
          best-of-branches (per job oracle, lower bound for any gate)
```

Training styles are `standard` (match) and `near` (violate), the styles the original gate and both branches saw. Held-out expressions: `benign` and `explicit` are the primary new styles. `far` and `number` are reported as secondary. Standard and near on test families are held-out families, not new expressions.

## Measures

- Fractional regret = (chosen − best) / best per (family, style); optimal count; both-correct on strict reversals and false switches on stable families, as in `lab/near_scope/score.py`.
- Primary summary: mean regret pooled over benign and explicit. Test composition per style: agree, tie, informative counts, so the share of decisions where any gate can matter is visible.
- Gate accuracy on informative test jobs, against sign-routing accuracy.
- Gains and regressions: cells where the outcome gate has lower or higher regret than a control.
- Intervals: percentile bootstrap, `default_rng(0)`, 10,000 draws, resampling 512 families and (sensitivity) 32 streams. Subset draws report min and max.

## Limits written before measuring

- One cohort, one host, fixed templates, one cost model. The split is within stream: 8 test families per fold, folds reuse the same families in opposite roles, 32 streams share one reader library. Subset draws and k are not independent replicates.
- Paired supervision: in the paired variant each training family contributes standard and near jobs that share one workload. The disjoint variant removes this and stops at k = 4.
- Cost-weighted and sign labels, both gates and the grid are all fixed here before any number is read. No tuning on test scores.
- Archive states are required to rerun; `choices.npz` and `result.json` hold the compact outputs, and the tests replay the metrics from them.

## Files

`run.py` (Hydra entry, `configs/outcome_only_address.yaml`), `learn.py` (pure numpy), `result.json`, `choices.npz`; tests in `tests/unit/test_outcome_only_address.py`.

## Observations, 2026-12-17 UTC

Run once: `python lab/spikes/outcome-only-address/run.py archive=<archive dir>` (47 s, one CPU thread, 20 subset draws below the whole half). The first launch crashed on a shape bug in the frozen-gate control (a per-style flag array was indexed per family) before any number was written; the fix is in the results commit and no setting changed. Frozen parity checks passed: recomputed gate flags, positive branch, switch and sign routing equal the stored decisions on all 3,072 decisions. [Full numbers](result.json) · [per-method plans at k = 8](choices.npz).

**Test composition (512 families per style).** The two branches pick the same plan, so no gate matters, on 199 standard, 224 benign, 223 near, 262 far, 260 explicit, 189 number decisions. Cost ties between disagreeing branches: 0, 0, 2, 1, 3, 3. Informative: 313, 288, 287, 249, 249, 320. Among informative benign jobs 249 favour the positive branch and 39 the negative; among explicit 222 favour the negative and 27 the positive.

**Main numbers, halves split, paired variant, k = 8** (mean fractional regret; benign / explicit / pooled new; optimal of 512 benign / explicit; both-correct of 286 reversals on explicit):

| Method | benign | explicit | pooled new | optimal | both-correct |
|---|---:|---:|---:|---:|---:|
| outcome gate, cost-weighted | 9.7% | 9.2% | 9.46% | 350 / 329 | 89 |
| outcome gate, sign | 10.7% | 10.7% | 10.67% | 350 / 323 | 93 |
| frozen original gate | 8.0% | 12.4% | 10.17% | 366 / 307 | 81 |
| always positive | 2.6% | 15.0% | 8.79% | 402 / 273 | 44 |
| always negative | 28.0% | 0.7% | 14.35% | 192 / 468 | 1 |
| best constant from practice | 13.3% | 9.4% | 11.33% | 324 / 349 | 28 |
| random direction | 15.9% | 7.2% | 11.54% | 297 / 379 | 47 |
| direct action classifier (cost / sign) | 16.0% / 15.3% | 10.3% / 12.4% | 13.17% / 13.86% | 290 / 329, 290 / 319 | 39 / 40 |
| privileged true-sign routing | 2.6% | 0.7% | 1.62% | 402 / 468 | 246 |
| best of the two branches | 1.0% | 0.1% | 0.55% | 441 / 495 | 246 |

- On new expressions the outcome gates are about as good as the frozen original gate (cost-weighted minus frozen −0.70 pp, 95% family interval [−2.26, 0.87]) and **not better than always positive** (+0.67 pp [−0.93, 2.34] cost-weighted; +1.88 pp [0.29, 3.58] sign, worse). The gain on explicit and the loss on benign roughly cancel. The cost-weighted gate beats the direct action classifiers (−3.7 and −4.4 pp, family intervals exclude 0; sign gate −2.5 and −3.2, block interval for the first touches 0) and both gates beat always negative. The cost-weighted gate beats the practice best constant (−1.87 pp [−3.41, −0.37]) and random (−2.08 [−4.14, −0.09]); the sign gate does not clearly beat either.
- Both are far from privileged sign routing (+7.8 to +9.1 pp) and best-of-branches. Both-correct on explicit reversals is 89 and 93 against 246 for sign routing, 81 frozen, 44 always positive. On informative explicit jobs the learned gates pick the cheaper branch only 31 to 33% of the time (always negative: 89%, sign routing: 89%); on benign 68%.
- Sign versus cost weighting: cost-weighted minus sign −1.21 pp [−2.55, 0.07] at k = 8; between −0.3 and −0.4 pp with intervals spanning zero at k = 4 in both variants. Not distinguished.
- k curve, pooled new regret (cost-weighted gate; best constant; random): k = 1 10.16 / 10.52 / 11.63; k = 2 10.63 / 10.87 / 11.51; k = 4 10.24 / 11.00 / 11.35; k = 8 9.46 / 11.33 / 11.54. Positive but small slope; subset-draw ranges at k = 4 are about 9.6 to 11.1. At k = 1 and k = 2 the gate had no direction (one label class absent) on 55% and 28% of fits and fell back to a constant. Disjoint-family variant (no paired supervision), cost-weighted: 10.78, 10.61, 9.97 at k = 1, 2, 4, similar to the paired variant at the same k.
- Trained expressions on held-out families (k = 8, cost-weighted): standard 1.8% and near 2.5% regret, against 0.7% and 2.0% frozen. The gate recovers the match/violate direction from outcomes; it does not transfer well to the two new phrases.
- Parity split (interleaved families) gives the same picture at lower resolution; see `result.json`. `far` and `number` are in the file as secondary columns, unanalysed here.
- Gains and regressions are counted per (family, new style) cell: cost-weighted against always positive 57 / 50 (405 unchanged), against frozen 60 / 41 (411 unchanged).

Reading, with the limits above: from 8 executed jobs per style, an outcome-labelled mean-difference gate learns the trained direction and gives a modest gain over practice-chosen constants and direct classifiers on new phrases, but this run does not show it routes unseen phrases correctly or beats the free baseline of always using the positive branch. These results are tied to one cohort with only 8 test families per fold, one learner and the cross-fit dependence described above, and are not a confirmation.
