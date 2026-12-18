# Portable one-bit rehearsal

**Start here for the latest learning loop.** This is a CPU reproduction of [the closed own-policy rehearsal study](../spikes/matched-bit-refit/NOTES.md) on the [public one-bit cohort](../experiments/successes/2026-12-17-one-bit-intercept.md). This is not a fresh confirmation. Each independent workspace learns a small four-action head from its own choices; no feedback from unchosen actions goes to the learner. The model itself never changes.

```text
observe a 4096-dimensional frozen state; subtract mean of preceding states only, then normalize
select a deadline from learned scores with a 10% uniform exploration probability
ask once: was this date accepted? update only from the chosen action and this bit
save normalized state, chosen action and bit temporarily, up to the configured chunk limit
rehearse each completed chunk seven more times in order; no more requests, then discard it
export only sum/count-derived center and four value vectors; read separately without the replay log
compare observed practice and held-out correct counts with the published result
```

The historical experiment used a fixed public subset of [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) from Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). Source dataset [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the same license applies to this transformed data extract. Changes: selected 616 practice and 616 evaluation requests from the public training partition as described in the linked study; replaced text with its frozen Qwen3.5-9B BF16 input to the vocabulary projection; generated synthetic deadline assignments for the evaluator. The NPZs contain derived representations, **not anonymization**. They are not user conversations, saved credentials or model parameters. Do not substitute private data or publish embeddings from private data. Exposure of this public text during parent pretraining is unknown. Results are not Banking77 leaderboard scores.

## Run in a clean clone

Use Python 3.12 and NumPy (reference: 2.5.5). From the cloned repository root:

```sh
python3 -m venv .portable
. .portable/bin/activate
python -m pip install 'numpy==2.5.5'
python -m lab.portable_rehearsal.demo
# Optional: compare all schedules in one mapping block, or repeat all 32 blocks.
python -m lab.portable_rehearsal.demo --all-sizes
python -m lab.portable_rehearsal.demo --full
```

The default is mapping block zero, not the best run. It simulates 16 independent policies at once (four rotated assignments × clean or noisy × balanced or skewed). A row in default output covers four rotations × 616 held-out requests; `--full` covers 32 such blocks. The **same** public requests recur under different assignments. For the default balanced cell, expect 1,124/2,464 correct with one pass and 1,250 with 256-row rehearsal; the same block's clean skewed cell gets worse. Exact counts can differ with BLAS and platform floating-point behavior. A mismatch fails loudly, not a reason to silently substitute saved predictions. The complete run can take several minutes. Only archive extraction via `extract.py` needs the original PyTorch files. Training and isolated prediction above do not.

To move only this kit, run `git archive --format=zip -o rehearsal.zip HEAD lab/portable_rehearsal` on the research branch. Extract the ZIP and run from the directory containing `lab/`. Neither a Lor account nor an API key is needed. The repository already includes the small objects under `data/` as ordinary Git blobs, not LFS pointers.
