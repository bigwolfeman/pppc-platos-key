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
