# Experiment: Residual writes beyond expert menu

Status: planned

Date proposed: 2026-12-17
Algorithm: none — standard method (ridge logistic); world and arms in [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md)
Owner: agent session 8279723e (normalize study)

## Question

When many fresh sources follow a convention that no old expert implements, does a small action-value residual, trained only on records where every expert failed, add accepted records that the address (gate) alone cannot reach?

## Hypothesis

I think a gate alone is capped by the menu oracle (it can only submit an expert output), so in the `novel` regime the decomposed write wins once the detector and residual have seen enough all-fail records. The cost is receipts spent on probes instead of on more records. The residual may need more than 512 receipts to repay that cost.

## Predictions

Main prediction (only this one answers the Question). In the `novel` regime at B=512 receipts, `decomposed` (gate on disagreements + residual on all-fail records) has a higher test receipt rate than `gate only`, paired 95% interval over the 32 streams above zero.

Other predictions:

- At B=1024, `decomposed` exceeds the privileged `menu oracle` (the best the unchanged expert menu could do on each test record), paired interval above zero.
- On the `all fail` test stratum `gate only` is exactly 0 by construction (gate check) and `decomposed` is above 0.

If supported, the residual is the component to update for new conventions; keep the gate for covered ones. If not supported, check the all-fail detector before assuming the residual idea fails; if detection is fine, receipts spent on probes are not repaid at this size.

Gates (broken run, not predictions): the six gates in the protocol.

## Method

```
for each stream in regime novel:
    gate_log  = submit each distinct valid expert output of each record (1-3 receipts)
    dec_log   = same; if all expert outputs failed, submit up to 3 other distinct menu outputs in random order, stop at first accepted
    for B in {128, 256, 512, 1024}:
        gate_only  = gate fitted on gate_log[:B]
        decomposed = gate on dec_log[:B] (disagreement records)
                   + detector p(all expert outputs fail | x) on records with complete expert receipts
                   + residual q(x, a) per action fitted only on all-fail records
        decide(x): if detector(x) > 0.5 and a residual action outside the expert outputs exists: argmax q(x, a)
                   else gate choice
        score on fresh-source test records; menu oracle is the per-record best expert (privileged ceiling)
paired difference per stream, bootstrap over 32 streams; k/n streams positive
```

Protocol and controls: [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md). Reported next to these: `decomposed no residual` (isolates the residual from the changed data allocation), `value all`, `direct full`, `typed table`, `frozen E0`, `rule oracle`.

## Related

[Protocol](../../normalize/PROTOCOL.md) · sibling experiments `2026-12-17-normalize-address-learning`, `2026-12-17-normalize-decomposed-vs-value-all`.
