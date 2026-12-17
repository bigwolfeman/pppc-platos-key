> **INVALID RUN.** The preregistered random-receipt gate failed. All interpretations below are withdrawn; retained for audit only. See [scope and cause](NOTES.md).

# Experiment: Residual writes beyond expert menu

Status: invalid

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

## Results

Novel regime (3 of 6 hints per kind map to an action no expert implements), 32 streams.

| budget | decomposed | gate only | decomposed no residual | direct full | typed table | menu oracle (privileged) | frozen E0 |
|---|---|---|---|---|---|---|---|
| 128 | 0.742 | 0.692 | 0.685 | 0.799 | 0.753 | 0.856 | 0.562 |
| 256 | 0.802 | 0.731 | 0.728 | 0.854 | 0.853 | 0.856 | 0.562 |
| 512 | 0.837 | 0.755 | 0.751 | 0.885 | 0.887 | 0.856 | 0.562 |
| 1024 | 0.866 | 0.769 | 0.765 | 0.902 | 0.889 | 0.856 | 0.562 |

- Main: decomposed minus gate only at B=512: +0.0823 [+0.0710, +0.0931], positive in 32/32 streams.
- Residual isolated from data allocation: decomposed minus decomposed-no-residual at B=512: +0.0864 [+0.0776, +0.0951], 32/32.
- Decomposed minus the privileged menu oracle at B=1024: +0.0102 [-0.0039, +0.0237], positive in 21/32 streams.
- All-fail test stratum (14.4% of test records; no expert correct) at B=512: gate only 0.000 exactly (by construction), decomposed 0.657 [diff +0.657, 32/32]. At B=1024 decomposed 0.750.
- Practice cost: at B=512 the decomposed log covers 275 records, 37 of them all-fail; the gate-only log covers 302 records.
- Not part of the prediction but decisive for use: with the same receipts, direct full (0.902 at B=1024), direct bandit (0.904) and the typed table (0.889) beat decomposed (0.866) in the novel regime.

Data: [trial kit](../../experiments/results/2026-12-17-normalize-trial/README.md) · [this question's summary](../../experiments/results/2026-12-17-normalize-residual-beyond-menu/summary.md).

## Withdrawn interpretation (invalid — not a verdict)

**Supported.** At B=512 the decomposed write beat the address alone by +0.0823 [+0.0710, +0.0931] in 32/32 streams, and the residual accounts for it (+0.0864 against the same log without the residual). Other predictions: the all-fail stratum behaved as stated (gate 0 exactly, decomposed 0.657); exceeding the privileged menu oracle at B=1024 is **not shown** (+0.0102 [-0.0039, +0.0237]). Gates: passed for this question.

## Updated hypothesis

A gate alone is capped by the unchanged menu (0.856 here) and the data show it stalls well under that cap (0.769). A residual trained only on all-fail records recovers most of the reachable gap, so for cases no inherited branch can win, the component to write is an action-value residual, not an address. However, this is not evidence that decomposition is the best way to learn: direct value models with equal receipts and a hint table score 2.3-3.6 points higher at B=1024. The residual's training set is small (about 78 all-fail records at B=1024) and probes spend receipts. Next question: does the decomposed write keep an advantage when the old expert behaviour must not change (E3), or when receipts are costlier than records.

## Related

[Protocol](../../normalize/PROTOCOL.md) · sibling experiments `2026-12-17-normalize-address-learning`, `2026-12-17-normalize-decomposed-vs-value-all`.
