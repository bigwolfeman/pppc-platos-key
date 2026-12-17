# Is the one-bit log itself sufficient?

2026-12-17 UTC · closed-cohort CPU diagnostic only. The [selective override bound](../exception-coverage/NOTES.md) rules out some interventions with the *existing* scores. It does not tell us whether the underlying **same feedback** contains a better scoring rule. The [earlier one-bit run](../../experiments/successes/2026-12-17-one-bit-intercept.md) confounded optimizer state with access to the correct label when compared with full-information ridge. Test a re-fit that never gets to see an unchosen output. This is offline consolidation, not a new claim of streaming improvement.

```
verify the stored single-view vectors, action and feedback logs and final action records for every block
for 32 blocks and 16 replicas reload eps1_zero (primary source) and eps1 (different source control)
recreate each one-bit training matrix from the log itself: on yes, full one-hot; on no, eliminate only the chosen column
when learning assume the bit is accurate even on the noisy condition; do not use the corruption flag
compare archived online predictions with a closed-form ridge trained on exactly the same observations:
  A: uniform target over surviving actions (yes = one, no = three each 1/3)
  B: ridge per action regressing the chosen outcomes from its own observed examples only
  C: as A but use only yes rows, no inferred rejections
  D: full outcome one-hot ridge on the same inputs (privileged upper reference; charge all four checks)
compile linear scores, save choices before joining to already-exposed test labels
```

Use exactly the archived practice and audit cohorts and paper attribution in `lab/bias_stream/PROTOCOL.md`. One raw state per job, no additional calls. Only training states determine the final center, unit normalization floor `1e−12`. Normalize train and audit by that center after the stream; **this revisits stored states**. Ridge uses centered targets and an unpenalized target-mean intercept, `lambda=0.1` on the unit-length kernel as in `lab/bank_dates/learn.py`. Empty subsets predict a constant 0.25. For B, individual regressions need not sum to one or be calibrated. Charge 616 observations for A–C, 2,464 for D. Exact one-bit log reused; no extra fit on labels of the 616 audit rows. Restore each workspace's permuted training order before pairing. Report all four cells, wins/losses, modal and other counts, and gap to fixed known mode, with whole-block sensitivity. Prove masking by withholding the privileged target from A–C and testing invariance to changes to unchosen alternatives; require primal/dual choice parity on one block, exact hashes, no more rows than the authorized prefix. No policy retuning on this archive.

Interpretation limit: stronger re-fit would demonstrate recoverable signal under the same actions, not that the re-fit would induce an equally useful log if it chose its own actions. A partial-label vector for a negative is **not** an unbiased latent intent label. A gain could reflect using a full-stream normalizer; retain a same-normalization diagnostic by replaying failure-aware SGD on the archived log with the identical final center and steps, no bias, against the actual original causal run. Do not call that batch-centered replay causal.

Before any comparison was graded, the reduced-QR gate failed at FP32 (maximum absolute score difference 3.78e−6). Restore FP64 Gram and QR arithmetic from the BF16 capture, keep FP32 in the historical SGD control, retain the original 1e−8 gate and restart with a new directory.

## Findings · exploratory

[All comparisons](tables.md), [counts per block](result.json) and [pre-score forecast digest](seal). Arrays: 32 × four conditions (balanced, 10% noisy balanced, skewed, 10% noisy skewed) × `[correct, gain, loss, correct_non_modal]` against the named actor. The full-information comparator costs four bits per request; reported identically across noisy and clean because it is privileged clean supervision. `centered` always replays bias-off SGD, so only its `eps1_zero` comparison isolates normalization. The first-block reduced QR checks uniform-target scores in both sources. `check.py ROOT OUT` reads verified public states, ledgers and archived predictions from the one-bit study and requires a new output directory.

On the zero-intercept log, balanced acceptance rose from 34,740 to 42,520 for uniform partial-label ridge (+9.87 pp), whereas using only the final center in SGD gave 34,781. On skewed work, a separate fit per selected action reached 55,022 vs 38,576 online and 51,200 for the mode. It retained 8,013 infrequent hits vs zero for the mode. The uniform partial-target fit achieved 11,398 infrequent hits but fell below the modal rule in total. Neither the best setting per condition nor the full benefit of batch fitting can be assumed prospectively. `chosen` is a regression on observed rewards under an adaptive policy, not an unbiased estimator of a treatment effect. No extra practice outcomes went to A–C, but retaining the 616 practice vectors and revisiting them costs space and compute. No general weight-update or forgetting claim.

## Repeating the exact same update

Closed-data follow-up. Take only `eps1_zero` logs, same final training mean and SGD math as the `centered` comparator. Do **not** recompute chosen actions or request more feedback; these are logged outcomes for the original chosen action, not the new policy's own trajectory. No claim of a new independent study. Compare total passes 1, 2, 4, 8 in original order; repeat with deterministic reshuffling after the first pass (`default_rng([20261730,block,pass_index])`, 1-based). Step 1 throughout. No retraining from the test set. Require first pass parity with the archived centered choices and all outcomes sealed before comparing.

```
for each stream: zero W; for each pass visit all training states with saved (action,bit) exactly once
apply the same failure-aware gradient at current W to the previously observed action; save greedy test choices at checkpoints
compare paired hit counts against the first pass and report rarer-action hits
```

[Results](rehearsal.json) use the same count schema, with `0` original order and `1` reshuffled after pass one, suffix = total passes. First command stopped before fitting on a missing bank initialization; restored both loader calls. Both first passes matched all saved centered decisions. Rerun `rehearse.py ROOT OUT` with the prior sealed `forecast.npz` under `OUT.parent/refit64`.

| Order | Pass | Balanced | Balanced noisy | Skew | Skew noisy | Rare correct, clean skew |
|---|---:|---:|---:|---:|---:|---:|
| Both |1|34,781|31,544|38,649|36,051|10,025|
| Original |2|38,107|33,952|40,771|37,302|11,394|
| Original |4|40,595|35,866|42,424|38,319|12,619|
| Original |8|42,258|37,052|43,313|38,818|13,346|
| Shuffled |2|37,496|34,083|40,869|37,618|11,111|
| Shuffled |4|40,472|36,246|42,708|38,972|12,477|
| Shuffled |8|42,283|37,230|43,940|39,405|13,480|

On balanced assignments the eighth chronological pass fixed 12,743 and spoiled 5,266 decisions vs pass one, +9.48 pp [8.90,10.07] descriptive paired block bootstrap. The result is within 262 decisions of the 42,520 partial-target ridge hits. On clean skew the chronological eighth pass recovered more rare actions than the chosen-action ridge (13,346 vs 8,013), but considerably fewer total (43,313 vs 55,022). Repetition helps without revealing new outcomes. It does not solve the base-rate tradeoff or prove that keeping a full trace is necessary. These trials reuse the same 616 training observations per workspace, a batch mean, and previously scored audit data; they are not 4,928 distinct receipts. This measures replay, not model-generated dreams. It requires retaining task states during consolidation, not at inference.

## Bounded rehearsal vs immediate repetition

Exploratory extension using the old `eps1_zero` log. Change the prior replay's batch center to the **past-only normalization at arrival**, then freeze that vector, not the final mean, for every reuse. Hold the action, bit, loss and exact eight updates per job fixed. No outcome or action resampling. This is an offline simulation on the original log, not a live actor update.

```
for consecutive chunks of size 1,16,64,256 or 616 including the shorter last chunk:
    keep each row's state centered on its own past, chosen action and bit only
    run eight chronological passes within this chunk before moving to the next one
    release chunk; never access it again for updates
require the first pass at size 616 to reproduce the original online weights and all held choices
seal every candidate before evaluating the closed test; compare to immediate repetition and full rehearsal
```

Chunk 1 spends all eight updates on each current record. Larger chunks have the same counts but more spacing. FP32 normalized storage is 16 KiB per retained state per workspace before metadata. This simulation already has the archive in RAM; the *update access* is bounded, not a measurement of peak process memory. The earlier batch-centered 42,258 is a different normalization condition; retain it as a reference, not as the direct baseline. Report all curves and uncertainty conditional on the same 32 mapping blocks.

[Block outcomes](chunks.json) with the [pre-grade seal](chunks.sha); same axes as rehearsal except gains/losses are relative to size 1. Run `chunks.py ROOT OUT`. Original one-pass weights and actions matched for all 32 blocks. Every eight-update arm used 4,928 updates but only 616 logged outcomes per workspace.

| Stored rows | FP32 state payload | Balanced | Balanced noisy | Skewed | Skewed noisy | Skewed rare hits |
|---|---:|---:|---:|---:|---:|---:|
| Once (control) | 16 KiB |34740|31570|38576|35982|10066|
| 1 |16 KiB|32872|29477|35375|32200|10011|
| 16 |256 KiB|33560|30211|36307|32552|10422|
| 64 |1 MiB|35319|31431|37594|33537|10914|
| 256 |4 MiB|37720|33562|39854|35508|11868|
| 616 |9.625 MiB|42124|37007|43128|38525|13595|

In clean balanced jobs, complete vs immediate replay helped 15,496, hurt 6,244, +11.73 pp [10.95,12.46] descriptive block interval. Immediate repetition was **worse** than one update. Complete replay still fell below the dominant-choice baseline on skewed tasks. This comparison varies spacing, chunk boundaries and interleaving of different inputs together. At size 256 the last chunk has only 104 jobs. No claim of an exact optimal memory size or that keeping 616 states is required. The learner used the previous policy's selected actions, not the actions it would have taken itself. **Next discriminator:** recompute the feedback stream online with a bounded replay policy, not just more fits of the same closed log.

## Own-policy rehearsal · closed simulation

Use the same past-only normalizer, schedules, fixed learning rule and common random draws as the one-pass run, but take exactly one **own** action per incoming item. The previously seen corpus is reused; no independent verification claimed.

```
for chunk lengths 1, 64, 256, 616:
    for each new arrival: choose epsilon-greedy before seeing the one simulated bit, then immediately update once
    after each complete or terminal partial chunk: replay its fixed features, chosen actions and bits seven more times in original order, then release
verify first 616-action pass exactly matches old ledger and weights, last full-buffer predictions match closed replay
seal and report true practice and independent-of-fitting held-out accuracy vs once, and rare hits
```

No replay changes the logged label or requests additional information. Full-buffer practice must by construction match the original; smaller buffers can change the subsequent trajectory. No changes to `chunks.py` numerical controls. One actor per replica and condition. No credited win for an imagined alternative.

[Own-policy counts](acting.json) and [seal](acting.sha). `acting.py ROOT OUT` needs the earlier `$OUT/../chunks/choices.npz` for the full-buffer endpoint gate. Same array axes as `chunks.json`, but wins and losses are vs one pass, with true cumulative practice hits added as a fifth field. Practice actors see only the chosen response; the simulator alone knows all outcomes. First-pass actions, receipts and weights matched the original; complete-buffer forecasts matched earlier 616-row rehearsal, as required. Saved activation inputs, not a live deployment. Same reused task set and repeated rotations.

| Chunk | Practice correct (balanced) | Held correct (balanced) | Practice correct (skewed) | Held correct (skewed) | Rare hits (skewed) | Noisy balanced held | Noisy skewed held |
|---|---:|---:|---:|---:|---:|---:|---:|
| No replay |27,204|34,740|32,342|38,576|10,066|31,570|35,982|
| 1 |26,633|33,461|29,911|35,925|11,182|29,830|32,026|
| 64 |28,450|35,621|32,335|37,977|11,812|32,199|33,815|
| 256 |29,237|37,922|33,666|40,301|12,477|33,756|35,594|
| 616 |27,204|42,124|32,342|43,128|13,595|37,007|38,525|

At 256, the learner changed its future practice choices and realized 2,033 extra balanced practice successes. It fixed 11,787 held-out decisions while breaking 8,605 vs no replay. It lost 388 net held decisions under skew with noise. At 616 none of the extra updates preceded a practice choice, hence no practice gain by construction. **Chunk length changes both spacing and when the policy can benefit.** These are distinct costs of deferring or accelerating consolidation. The strongest terminal averages are not evidence that waiting until the end is the right live policy.
