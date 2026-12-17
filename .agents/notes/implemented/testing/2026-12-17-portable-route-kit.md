# Agent Note: Portable replay kit for the paired route

Status: implemented

## Problem

The [paired route](../../../../lab/paired_route/PROTOCOL.md) results (compiled weights, scores, routes, costs) are committed, but replaying them needs the whole repo, Hydra, torch and the captured host tensors. The platform that produced them can expire. Another platform needs to check the headline counts and push new layer-15 states through the compiled switch with only NumPy and the standard library.

## Decision

[`lab/portable_route/`](../../../../lab/portable_route/README.md) adds new files only; no measured module or result changes.

- `reader.py`: immutable `PortableRoute` reads one unbatched 4096-vector with one of 32 streams, validates shape and finiteness and can force either branch. The streams are separate fitted learners, not an ensemble.
- `replay.py`: NumPy-only recomputation of optimal counts, mean excess, gate accuracy, reversal and false-switch counts, fixes, losses and the forced-negative arm from the committed arrays, checked against both `result.json` files. Bootstrap intervals are not replayed.
- `workload.py`: stdlib `sqlite3` re-measurement of plan costs (informational when SQLite is not 3.45.1).
- `data/`: raw bf16 states of five audit families (480 KiB) with hashes. The families come from a fixed rule on the committed results. `export_states.py` rebuilds them from the scratch capture after verifying the seal.
- `demo.py`: part 1 full committed score replay, part 2 true-state intervention on the five families, part 3 the reader.
- `tests/unit/test_portable_route*.py`: reader contract, equality with committed totals and subset margins, tamper failures, and a run from an empty extracted directory with only that directory on `PYTHONPATH`.

## Alternatives considered

- Ship all 512 families of states: 50 MB, too large to track.
- Reimplement activation extraction: needs the 9B host and a GPU; out of scope.
- Import `lab.paired_route.run.deploy`: ties the kit to Hydra, torch and the whole checkout. A test uses it as a parity reference only.

## Consequences

- Five families are an illustration; the evidence is the committed totals, replayed in full.
- The reader cannot know whether a vector came from the right pipeline; the README lists the assumptions.
- Margins differ from the committed ones by about 2e-13 on this platform; tests allow 1e-7, the tolerance of the original parity assertion.
- A different SQLite version changes tick counts; the tests then skip the re-measure.
