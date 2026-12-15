# Local shadow sidecar

A small local Python interface for ranking verified alternatives from **one** situation. No service, installer, background monitor or network. Use a trusted local directory and an immutable fingerprint of the model, tokenizer, hook, pooling, rendering and action format. A serving worker needs only `Reader.load(path, encoder)` and NumPy. The writer is separate; do not send it to serving. This is not an instruction generator or a policy for taking arbitrary actions.

```
accept batch only from trusted external evaluator in canonical order: receipt sequence == previous + 1
    validate all matrices, actual numeric returns, verification and encoder identity
    accumulate all strict same-event comparisons in a temporary writer, no input rows saved
    persist new moments then atomically switch the writer manifest; stale candidates cannot be promoted
at the chosen publication cadence solve one linear system, stage a small reader and return its digest
run your independent acceptance tests using the staged weights, not the training returns
if approved, activate exactly that digest and retain the old reader as fallback; otherwise keep serving the old reader
```

For a runnable example from the repository root: `python -m lab.stream_voice.demo` (NumPy only, temporary directory, fabricated evidence). `Store.observe` requires a **batch** of `(X, rewards)` events: X is a matrix of the current situation's candidate vectors, in the same order as rewards. A single winning action with no verified alternative supplies no direction. Use actual verified returns on the same situation; never treat an untested alternative, a self-critique or a textual explanation as a negative label. `verified=True` is an assertion by the trusted caller, not authentication. A sequence detects duplicate delivery at the same offset, not the same event maliciously sent at a new offset. Assign offsets upstream. Prefer small batches to avoid rewriting the full statistics for each example. Serving can load a deployed file without acquiring a writer lock; publish a new instance between decisions. If no model has been promoted, retain the original policy.

The on-disk writer has quadratic dimension cost, temporary atomic replacement needs disk headroom, and computing its reader is cubic. At width 4096 the FP64 matrix alone is 128 MiB. Archived readers are immutable files and may accumulate; prune only offline with no users of those files. A normal update deletes the replaced writer checkpoint. Interrupted writes may leave an unreferenced temporary or content-addressed file. Local POSIX `flock` and same-filesystem `replace` are required. This is process-crash isolation, not a distributed transaction or power-loss guarantee. Protect the directory as sensitive data. Rollback only switches the reader; to unlearn bad evidence rebuild the writer from trusted upstream records. No automatic action or promotion is authorized by this code.

## Farm test adapter

`lab/stream_voice/farm.py` uses a detached **linear contextual** reader for the single-intervention test. The input is only the JSON block from the upstream public task prompt, not the full task containing reference data. It uses the same head-1 planner and middle choice, then continues with the original policy. No scorer, training call or reward input. It is intentionally limited to this simulator.

```bash
# Opt-in only, repository root and project environment. Requires CUDA and the exact cached parent.
PYTHONPATH=.:src HF_HUB_OFFLINE=1 python -m lab.stream_voice.farm \
  --reader lab/experiments/results/2026-12-15-incremental-activation-memory/64.npz \
  < public-farm.json > plan.json
```

Use `plan(public_dict, reader, encode)` in a long-running process to reuse `local_encoder()` between decisions. One batched pass over all distinct candidate prompts, not a single sequence for the entire farm. This uses the registered full BF16 9B model, not a quantized substitute. The captured-bank replay and a fresh local GPU invocation are distinct checks: a different batch shape or CUDA environment can change numerical margins. The command is intended for local evaluation; it has not been run on a DGX Spark.

## Replaying captured Qwen cases on CPU

Run `python -m lab.stream_voice.replay` from the project or the unpacked small demo. This uses NumPy only; no model download, engine, GPU or upstream benchmark checkout. It multiplies FP64 checkpoint vectors by archived BF16 activation values and checks that each choice matches the recorded prediction. Only then does it display the already graded profit for that choice. This is a playback test of the reader, not a fresh inference or a generic score on text you enter. The two illustrations are selected after scoring; see the study's full paired results before drawing conclusions.

`Store.observe` now calls `Memory.observe_batch` (256 signed differences per scratch block). This preserves per-event comparisons. On the archived public activation stream, four batches of 16 farms each took [10.10 s including saves](../spikes/batched-preferences/NOTES.md), plus 8.46 s to solve and stage four readers; the earlier single-event timing includes only updates. Batched and single-event readers chose the same action for all 192 held-out tasks at all four shared checkpoints.

## Choosing your feedback contract

`Store` learns a preference sign for each strict pair, discarding ties. `GapStore` instead expects **exactly two** independently verified comparable outcomes per event and learns the numeric difference in units of 1,000; equal returns constrain the difference toward zero. Pick one per directory. The writer rejects mismatched objective metadata. You may not resume learning from a detached reader alone. Signed and numerical policies share the `Reader` format, but not their objective, uncertainty or score units. Scaling the returns differently across events changes the meaning of the fit.

```python
import numpy as np
from tempfile import TemporaryDirectory
from lab.stream_voice.store import GapStore, Reader

# Fabricated example: one feature row per action, one verified payoff per row.
with TemporaryDirectory() as folder:
    memory = GapStore(folder, 'fixture/v1')
    events = [(np.array([[1., 0.], [0., 1.]]), [1100., 1300.])]
    memory.observe(1, events, verified=True)
    candidate = memory.stage()
    shadow = Reader.load(memory.reader_path(candidate=True), 'fixture/v1')
    print(shadow.score(np.eye(2)).argmax())  # 1; nothing promoted
```

If only one outcome was observed, use neither of these paired writers. A logging estimator requires a deliberate randomized policy and its probabilities, not an invented second grade. The separate `lab/one_dream` test uses just such an estimator. The [numerical-gap test checkpoint](../experiments/results/2026-12-15-one-verified-alternative/gap.npz) works with the Farm adapter above in place of `64.npz`; this checkpoint is **not** included in the small demo ZIP.
