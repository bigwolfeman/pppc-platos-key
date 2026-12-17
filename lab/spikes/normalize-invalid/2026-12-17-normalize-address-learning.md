> **INVALID RUN.** The preregistered random-receipt gate failed. All interpretations below are withdrawn; retained for audit only. See [scope and cause](NOTES.md).

# Experiment: Address learning on inherited conventions

Status: invalid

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

## Results

Inherited regime, 32 streams, 384 fresh-source test records each (test receipt rate; paired over streams, bootstrap 95%).

| budget | gate only | direct full | typed table | lexical full | frozen E0 |
|---|---|---|---|---|---|
| 128 | 0.844 | 0.838 | 0.790 | 0.796 | 0.625 |
| 256 | 0.887 | 0.882 | 0.869 | 0.855 | 0.625 |
| 512 | 0.901 | 0.901 | 0.895 | 0.882 | 0.625 |
| 1024 | 0.911 | 0.911 | 0.899 | 0.890 | 0.625 |

- Main: gate only minus direct full at B=256: +0.0042 [-0.0028, +0.0113], gate higher in 17/32 streams, lower in 13/32.
- Gap at B=128 +0.0062 [-0.0036, +0.0157]; at B=1024 -0.0001 [-0.0048, +0.0046]. Gap(1024) minus gap(128): -0.0063 [-0.0173, +0.0052], 12/32 positive.
- Typed direct full minus lexical full at B=1024 on fresh phrasings: +0.0206 [+0.0123, +0.0293], 23/32 streams positive.
- Post-hoc, not registered: a no-receipt majority vote of the three experts scored 0.057 [0.040, 0.074] above E0 (28/32 streams). The best hint-blind constant per kind (privileged) scored 0.689; source-id table equals E0 exactly (0.625), so fresh ids carry no shortcut.
- Strata at B=512: of the 62.5% E0-correct records the gate changed 5.5% to wrong; it won 83.0% of the 37.5% where another expert was needed (menu oracle 1.000).
- Hint-shuffled test (diagnostic): gate 0.697 vs 0.901, so the arms do rely on the hint token, as built. Flip pairs (both members right): gate 0.674, direct full 0.699, typed table 0.803 at B=512.

Data: [trial kit](../../experiments/results/2026-12-17-normalize-trial/README.md) · [this question's summary](../../experiments/results/2026-12-17-normalize-address-learning/summary.md).

## Withdrawn interpretation (invalid — not a verdict)

**Not supported.** The gate-only policy was not better than the same-receipt direct value model: +0.0042 with an interval [-0.0028, +0.0113] (17/32 vs 13/32 streams). The interval rules out an advantage above about 1.1 points, so this is a result of no meaningful difference rather than a too-small test. Other predictions: the gap shrinking with budget is **can't tell** (-0.0063 [-0.0173, +0.0052]); typed beating lexical on new phrasings is **supported**. Gates: passed (oracle accepted everywhere, split disjoint, receipts within budget). Gate 5 is an E3 matter, see that file.

## Updated hypothesis

In this world, where an old expert is always right for a fresh source, the expert menu gives no extra learning leverage beyond what a direct value model with the same typed features gets from the same number of receipts, and a hint lookup table (back-off) is within 0.6-1.8 points of both at B>=256. The address mechanism is not shown to be the efficient component; the structure that matters is the typed hint cue. Caveat: the world is a lookup from hint to convention plus noise, which favours tables; direct arms were given the full-information log and a bandit log (bandit scored the same). Next: test where the cue is not a lookup (a hint whose convention depends on record content) before concluding the gate has no value.

## Related

[Protocol](../../normalize/PROTOCOL.md) · sibling experiments `2026-12-17-normalize-residual-beyond-menu`, `2026-12-17-normalize-decomposed-vs-value-all`.
