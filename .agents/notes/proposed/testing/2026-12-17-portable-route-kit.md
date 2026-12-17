# Agent Note: Portable replay kit for the paired route

Status: proposed

## Problem

The [paired route](../../../../lab/paired_route/PROTOCOL.md) results (compiled weights, scores, routes, costs) are committed, but replaying them today needs the whole repo, Hydra, torch and the frozen host's captured tensors. The platform that produced them can expire. Another platform needs a way to check the headline counts, and to push new layer-15 states through the compiled switch, with only NumPy and the Python standard library.

## Proposal

Add `lab/portable_route/` (new files only; no edit to any measured module or result):

- `reader.py`: immutable `PortableRoute` that reads one unbatched 4096-vector (the two-order mean of frozen layer-15 states) with one of 32 learned streams. It validates shape and finiteness and can force either value branch. Stream `i` reads families `16i..16i+15`; the 32 streams are separate fitted learners, never averaged.
- `replay.py`: NumPy-only recomputation of per-style optimal counts, mean excess, gate accuracy, reversal and false-switch counts, fixes and losses from `scores.npz`, `routes.npz` and `cost.npz`, compared with the committed `result.json`. No bootstrap intervals are replayed.
- `workload.py`: stdlib `sqlite3` re-measurement of the plan costs for the demo families (informational when the SQLite version differs from 3.45.1).
- `data/`: states for five audit families, stored as raw bf16 bit patterns (both prompt orders, six renderings, 480 KiB), with hashes and provenance. `export_states.py` (needs torch, one-time) rebuilds them from the scratch capture after checking the sealed SHA256.
- `demo.py`: `python -m lab.portable_route.demo`. Three labelled parts: full committed score replay; true-state intervention on the five families (gate, forced opposite branch, true SQLite cost); the reader API.
- Tests in `tests/unit/test_portable_route*.py`, including a run in an empty extracted directory with only that directory on `PYTHONPATH`.

Illustrative families are chosen by a fixed rule written before the states were exported: the lowest family index (not already chosen) satisfying each predicate on the committed results.

1. gate success: `near`, strict reversal, gate fires, switch optimal, always-positive not optimal.
2. regression: `benign`, gate fires wrongly, always-positive optimal, switch not.
3. miss repaired by forcing: `far`, strict reversal, gate silent, forced negative optimal, switch not.
4. forcing hurts: `far`, strict reversal, gate silent, forced negative not optimal, switch optimal.
5. false switch: `near`, stable family, gate fires, always-positive optimal, switch not.

## Alternatives considered

- Ship all 512 families of states: 50 MB, too large to track.
- Reimplement activation extraction: out of scope; it needs the 9B host and a GPU.
- Import `lab.paired_route.run.deploy`: ties the kit to Hydra, torch and the whole checkout. It is used as the reference only.

## Acceptance criteria

- Demo and tests pass on CPU with one thread; the demo also runs from an empty extracted directory.
- Replayed totals equal `result.json` exactly; subset margins equal committed scores within 1e-7.
- Kit tracked size stays small; no model weights, credentials or private data.

## Risks

- A subset of five families is an illustration, not evidence beyond the committed totals.
- A different NumPy/BLAS gives margin differences near 1e-12; tests use a tolerance.
