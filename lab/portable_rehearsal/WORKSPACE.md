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
