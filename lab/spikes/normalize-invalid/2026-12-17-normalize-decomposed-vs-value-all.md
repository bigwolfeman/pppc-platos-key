> **INVALID RUN.** The preregistered random-receipt gate failed. All interpretations below are withdrawn; retained for audit only. See [scope and cause](NOTES.md).

# Experiment: Decomposed write versus value-all

Status: invalid

Date proposed: 2026-12-17
Algorithm: none — standard method (ridge logistic); world and arms in [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md)
Owner: agent session 8279723e (normalize study)

## Question

On the identical receipt log, does confining the learned write to the failing component (address on disagreements, residual on all-fail cases) cause fewer false changes of correct old-expert behaviour than training one action-value model on every labelled case?

## Hypothesis

I think the decomposed write defaults to the old expert wherever the detector does not fire and the gate has no evidence, so it changes fewer E0-correct records into wrong ones than a value model that scores every action everywhere. Whether it also scores higher overall is open: the value model uses more of the same labels per fit and has no detector to get wrong.

## Predictions

Main prediction (only this one answers the Question). In the `novel` regime at B=512 receipts, on test records where the old expert E0 is correct, `decomposed` has a lower false-change rate than `value all` (both trained on the same decomposed receipt log), paired 95% interval over the 32 streams below zero.

Other predictions:

- At the same budget and regime, `decomposed` has a higher overall test receipt rate than `value all`, paired interval above zero.
- With accept flags permuted across the log, neither shuffled arm is above `frozen E0` (leak check; this is also a protocol gate).

If supported, prefer confined writes where unchanged-behaviour guarantees matter. If not supported, a single value model on the same receipts is simpler and as safe; drop the decomposition.

Gates (broken run, not predictions): the six gates in the protocol.

## Method

```
for each stream in regimes {novel (primary), inherited (reported)}:
    dec_log = expert outputs of each record, then up to 3 probes when every expert output failed  (prefix B)
    decomposed  = gate + all-fail detector + residual, all fitted on dec_log[:B]
    value_all   = per-action logistic on every labelled (record, action) pair of the same dec_log[:B]
    false_change(arm) = fraction of test records with E0 accepted where arm submitted a different, rejected output
    shuffled controls: permute accept flags across dec_log events, refit both
paired difference per stream, bootstrap over 32 streams; k/n streams negative (false change) or positive (receipts)
```

Protocol and controls: [lab/normalize/PROTOCOL.md](../../normalize/PROTOCOL.md). Reported next to these: `gate only`, `direct full`, `typed table`, `direct bandit`, flips, hint-shuffle drop.

### Amendment 2026-12-17 (after smoke, before trial)

The permuted-flag control leaked through log structure in the smoke run (see protocol amendment 5). The leak check in the second other prediction and gate 5 uses the random-receipt null arms (`null decomposed`, `null value all`) instead; the claim (neither is above `frozen E0`) is unchanged. No main prediction changed.

## Results

Both arms fitted on the identical decomposed receipt log, B=512, 32 streams per regime. False change = E0 was correct and the arm submitted a different, rejected output.

| regime | arm | receipt rate | false change | on all-fail records | flip pairs both right |
|---|---|---|---|---|---|
| novel | decomposed | 0.837 | 0.088 | 0.657 | 0.557 |
| novel | value all | 0.862 | 0.120 | 0.946 | 0.617 |
| inherited | decomposed | 0.901 | 0.055 | n/a | 0.674 |
| inherited | value all | 0.898 | 0.062 | n/a | 0.701 |

- Main (novel, B=512): false change decomposed minus value all: -0.0328 [-0.0464, -0.0195]; decomposed lower in 25/32 streams, higher in 4/32, tied in 3.
- Inherited, B=512: -0.0070 [-0.0117, -0.0026] (16/32 lower, 5/32 higher). Receipts: +0.0024 [-0.0013, +0.0062].
- Receipt rate decomposed minus value all, novel, B=512: -0.0251 [-0.0382, -0.0116]; decomposed higher in 10/32, lower in 22/32.
- Flip pairs (novel): decomposed minus value all -0.0599 [-0.1022, -0.0189].
- Random-receipt null arms minus frozen E0 at B=512, novel: null decomposed +0.0297 [+0.0072, +0.0523]; null value all +0.0238 [-0.0010, +0.0493]. Inherited: -0.0707 [-0.0997, -0.0433] and -0.0531 [-0.0815, -0.0268].
- Gate 5 outcome: **failed** for null decomposed in the novel regime (lower bound above 0). Practice receipts are uninformative there by construction, so test information cannot have entered; my hypothesis (not verified) is that the menu structure helps: for date, week and count only one action lies outside the experts, so a random detector firing picks it. Per kind, null decomposed minus E0 in the novel regime: date +3.5, week +5.6, count +4.4 points, amount -1.7 (amount has three outside actions). A post-hoc, unregistered expert majority vote (`lab/normalize/posthoc_majority.py`) is 0.040 below E0 in the novel regime and 0.057 above it in the inherited one, so expert consensus alone does not explain it.

Data: [trial kit](../../experiments/results/2026-12-17-normalize-trial/README.md) · [this question's summary](../../experiments/results/2026-12-17-normalize-decomposed-vs-value-all/summary.md).

## Withdrawn interpretation (invalid — not a verdict)

**Supported, with a failed gate disclosed.** On the same receipts the decomposed write changed fewer E0-correct records into wrong ones than value-all: -0.0328 [-0.0464, -0.0195], 25/32 streams. The registered second prediction (decomposed scores higher overall) is **not supported**: value-all is higher by 2.5 points because it also wins far more of the all-fail records (0.946 vs 0.657). The third prediction (null arms not above E0) is **not supported** for null decomposed in the novel regime, so protocol gate 5 failed. By the protocol a failed gate means a broken run. I judge the main comparison unaffected because it does not use the null arms and no test reward enters training (split gate passed), but that is my judgement, not a re-run; a repeat on a fresh seed was not done.

## Updated hypothesis

Confining writes to failing components buys a modest safety margin (3.3 points fewer false changes in the novel regime, 0.7 in the inherited one) at a larger cost in receipts won (2.5 points overall, 29 points on all-fail cases, 6 points on flip pairs). With equal observations a single value model is the better default when receipts per case matter more than preserving old behaviour; the decomposition is justified only where a false change costs more than the receipts it gives up (here 3.3 points fewer false changes against 2.5 points fewer receipts overall). Next: a version of the residual that trains on all probed cases (or a detector with a graded threshold) and a task where the old expert is protected by a downstream penalty, plus a repeat of the null control with expert-image-balanced menus.

## Related

[Protocol](../../normalize/PROTOCOL.md) · sibling experiments `2026-12-17-normalize-address-learning`, `2026-12-17-normalize-residual-beyond-menu`.
