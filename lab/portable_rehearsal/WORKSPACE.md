# A local four-choice workspace

This is an opt-in research client, **not an autonomous agent**. It proposes one index, waits for a trusted external yes/no signal, and updates a small separate weight matrix. The demo in `demo.py` uses an evaluator; this client does not. It never sends a message, books a deadline, monitors files or connects to a database. Do not use it to make real commitments. Only use public or synthetic test inputs. It cannot verify that a supplied judgment is accurate. POSIX only for the workspace lock.

```
initialize an empty private folder and bind it to one fixed action contract
with an exclusive lock, reload the current numeric writer checkpoint; fail closed on invalid state
propose one action from one frozen activation, persist the pending observation before returning
consume at most one bit with the matching event identifier; skip instead of inventing evidence
flush completed blocks or explicitly finish a partial block, then discard those examples
export a separate tiny read-only representation with no individual examples or pending observation
```

## Try it without a model

From a clone or the small kit, with Python and NumPy:

```bash
python -m lab.portable_rehearsal.workspace demo
```

The demo uses synthetic vectors, one action per step, local receipts and a scratch directory. To inspect individual steps use the public recorded states by their zero-based row number (0 to 615). The manual command intentionally does **not** tell you if the old workspace would have accepted a row: you define a new convention. This is an interface check, not a way to reproduce study scores. Use the separate `demo` module for that.

```bash
# Start with a path which does not exist. No exploration unless you request it.
python -m lab.portable_rehearsal.workspace init ./my-lab
python -m lab.portable_rehearsal.workspace propose ./my-lab --row 0
python -m lab.portable_rehearsal.workspace status ./my-lab
# Replace EVENT with the id printed by propose. Use 'skip' unless you have a trusted answer.
python -m lab.portable_rehearsal.workspace feedback ./my-lab EVENT yes
python -m lab.portable_rehearsal.workspace flush ./my-lab
python -m lab.portable_rehearsal.workspace export ./my-lab
```

Each action index maps to a fixed delay: 0→1, 1→2, 2→4, 3→7 weekdays. Use a **separate new folder for each policy or feature pipeline**. The supported vector is the 4,096-wide raw final state entering the Qwen3.5-9B output projection, not a layer-15 vector, pooled sentence embedding or model logits. A wrong but finite representation can pass a shape check. Use the pinned revision described in [README](README.md). `--explore` selects uniformly at random 10% of the time as in the study. Default greedy use is a more conservative interface, not the measured exploration policy.

## Persistence and limits

`state.npz` is a local writer checkpoint. It contains the four weights per feature, cumulative feature sum, counters, current unflushed normalized vectors, associated bits and chosen actions, and at most one pending unnormalized state. It contains no original text. **Treat it as private**: neither activations nor trained weights guarantee confidentiality. Never commit your workspace. It is not encrypted. Single-host locks only, one outstanding event per workspace. Use trusted local storage, not a network share. An integrity digest is not authentication. Discarding a pending observation with `skip` makes no update, including to the center. A learning flush is irreversible without your own backup. Don't interpret a single positive demonstration as a promotion gate. Export only when no pending observation or unrehearsed rows remain. The serving NPZ has no receipt or training rows. A clean process can use `serve.predict` on two-dimensional floating-point input. It returns indices, not calibrated probabilities.

## Optional new-text path: local Qwen, no API

This is separate from the NumPy-only demos. The offline capture adapter uses **public or synthetic requests only** and reads the pinned model from your own existing Hugging Face cache. It does not fetch weights, install packages, evaluate a supplied script or use an API. Load a local environment with compatible PyTorch, Transformers, NumPy and the pinned tokenizer/model first. Reference model `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16, reference software Transformers 5.27.0. Use a CUDA device supporting BF16. Budget substantially more memory than the 17 GiB observed for short forward passes. Do not use a quantized, merged, differently templated, or renamed model as though it were the same interface.

```text
render exactly one user message with thinking disabled; reject an unexpected tokenizer fingerprint
load only local, revision-pinned safetensors; verify the frozen parameter hash and output dimensions
observe the final true token entering the vocabulary projection (not logits or layer 15)
remove the hook even on failure and export one 4,096-wide floating-point feature vector
```

Example in a **new private scratch directory**, with the repo root as your current working directory:

```bash
D=$(mktemp -d)
python -m lab.portable_rehearsal.workspace init "$D/demo"
printf '%s\n' 'Please send a copy of the payment receipt.' | python -m lab.portable_rehearsal.capture "$D/request.npy"
python -m lab.portable_rehearsal.workspace propose "$D/demo" --vector "$D/request.npy"
# Use the event ID printed by propose and answer only for your own simulated local convention.
# python -m lab.portable_rehearsal.workspace feedback "$D/demo" EVENT yes
```

A newly initialized model has zero weights. By design the first greedy choice is index zero. A rejected guess only downweights that guess. The user-supplied feedback need not be valid; the code cannot certify it. Never send exploratory actions to a real customer. If you need many public inputs use the Python `LocalEncoder` class once per process and call `encode(text)` repeatedly, rather than reloading the host. The local adapter is tested with a tiny architecture and a pinned tokenizer fixture; it has **not** been run end-to-end on a DGX Spark. Different hardware and package revisions may change features. The full host-hash check costs an additional read of the model parameters. Move only the repository to the next platform, not any local session or cache credentials.

## New text on a CPU: no model needed

You can use a **different**, small hashed-text baseline instead of the Qwen features in a fresh workspace. This is not the Qwen trial. Use a trusted empty parent, a private folder and synthetic cases. Only the user decides what a yes or no means. The program will not read or change email, files or a calendar. The following artificial example assumes the desired first choice is one weekday, so the deliberately cold and greedy index 0 receives `yes`.

```sh
D=$(mktemp -d)
python -m lab.portable_rehearsal.workspace init "$D/demo" --encoder lexical
result=$(printf '%s\n' 'Please correct the total on my invoice.' | python -m lab.portable_rehearsal.workspace propose "$D/demo" --text)
echo "$result"
event=$(printf '%s\n' "$result" | awk '{print $2}')
python -m lab.portable_rehearsal.workspace feedback "$D/demo" "$event" yes
python -m lab.portable_rehearsal.workspace status "$D/demo"
# For the toy demo, finish this one-item block. Normally let the 256-item schedule run.
python -m lab.portable_rehearsal.workspace flush "$D/demo"
python -m lab.portable_rehearsal.workspace export "$D/demo"
printf '%s\n' 'There is a mistake in the bill.' | python -m lab.portable_rehearsal.workspace read "$D/demo"/reader-lexical-*.npz
```

This demonstrates the disk interface only, not adequate training. Flushing after every job amounts to the immediate-repetition control, which did worse in the study. For subsequent exports use the specific filename printed, not a wildcard. Use `no` for a known bad choice, not a missing rating; `skip` drops that pending item. For Qwen checkpoints use `workspace read READER --vector INPUT.npy`. The workspace enforces a schema for proposals, while an exported file carries its convention in its name. Do not rename, mix or trust arbitrary NPZs. A `read` call makes no changes to a writer. The actor records feature summaries and stores a bounded buffer until rehearsal; input-derived features should still be considered sensitive. Never use these synthetic policy weights for actual customer obligations.
