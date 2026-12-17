# Experiment: Address learning on inherited conventions

Status: planned

Date proposed: 2026-12-17
Algorithm: none — standard method (ridge logistic); world and arms in [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md)
Owner: agent session 8279723e (normalize study)

## Question

When some old expert is always correct for a fresh source but not always the default, does an address learned from verified expert disagreements beat a direct value model trained on the same number of receipts?

## Hypothesis

I think the address-only gate wins at small and middle budgets, because it spends every receipt on the 1 to 3 expert outputs that can matter and carries the expert menu as structure, while the direct model spends receipts on every menu output of fewer records. I expect the gap to shrink as budget grows. The typed table and the experts are the realistic competition: a hint lookup may be enough in this world.

## Predictions

Main prediction (only this one answers the Question). In the `inherited` regime at B=256 receipts, `gate only` has a higher test receipt rate than `direct full` (same receipts, same typed features), with a paired 95% interval over the 32 streams above zero.

Other predictions:

- The gap (`gate only` minus `direct full`) is smaller at B=1024 than at B=128.
- At B=1024 the typed `direct full` beats the `lexical full` control on fresh phrasings (paired interval above zero).

If supported, we treat the address as the first component to update when a correct expert exists and report the gate budget curve. If not supported, a direct value model is the default and the gate needs a different label source.

Gates (broken run, not predictions): the six gates in the protocol.

## Method

```
for each stream (independent hint map, sources, practice pool, test pool):
    build the practice pool (672 records) and the test pool (384 fresh-source records); parse text only
    gate_log  = for each record in fixed order, submit every distinct valid expert output   # 1-3 receipts
    full_log  = for each record in the same order, submit every distinct valid menu output
    for B in {128, 256, 512, 1024}:
        gate_only  = per-expert logistic on disagreement records with >=1 accepted expert (gate_log[:B]); pick best expert output
        direct_full = per-action logistic on all labelled (record, action) pairs of full_log[:B]
        score both on the 384 test records by receipt; strata by exact expert/menu outcome
paired difference per stream, bootstrap over 32 streams; k/n streams positive
```

Protocol, data split, budgets, controls, ceilings and scaffold limits: [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md). Reported next to these arms: `frozen E0`, `menu oracle`, `rule oracle`, `typed table`, `kind table`, `source-id table`, `direct bandit`, `lexical full`, hint-shuffle and flip diagnostics.

## Related

[Protocol](../../normalize/PROTOCOL.md) · sibling experiments `2026-12-17-normalize-residual-beyond-menu`, `2026-12-17-normalize-decomposed-vs-value-all`.
