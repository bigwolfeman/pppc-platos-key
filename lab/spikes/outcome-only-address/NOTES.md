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
