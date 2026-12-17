# Portable paired-route kit

Replay and reuse the committed [paired route](../paired_route/PROTOCOL.md) results on any Linux CPU with Python 3.11+ and NumPy. No model, GPU, network, Hydra, torch or other package. Decision: [Agent Note](../../.agents/notes/implemented/testing/2026-12-17-portable-route-kit.md). The existing results and `lab/paired_route/run.py` are unchanged; `deploy` there is the reference only.

## Run it

In a clone:

```bash
OMP_NUM_THREADS=1 python -m lab.portable_route.demo                  # all three parts
python -m lab.portable_route.demo --part replay                      # or intervene, reader
python -m lab.portable_route.demo --part intervene --family 36       # one shipped family
```

In an empty directory (about 3 MB, nothing else from the repository is read):

```bash
python -m lab.portable_route.export_kit /path/to/empty     # from a clone; or git archive, see export_kit.py
cd /path/to/empty && PYTHONPATH=. python -m lab.portable_route.demo
```

Exit status is non-zero if any check fails. The demo prints `ALL CHECKS PASSED` last.

## What each part is

| Part | Evidence it uses | What it shows |
|---|---|---|
| 1. Full score replay | Archived margins, gate decisions and true SQLite costs for all 512 audit families × 6 renderings | Counts recomputed and equal to the committed `result.json` for both studies: gate success on `near` (437 vs 235 optimal), regression on `benign` (36 losses), a silent gate on `far` (0/512), and the forced-opposite-branch arm. No activations. Bootstrap intervals are not replayed. |
| 2. True-state intervention | Real frozen layer-15 states for 5 families (`data/`), compiled weights, `sqlite3` | States go through the gate and value pair, the opposite branch is forced, and the true plan costs are re-measured. An illustration of five fixed-rule examples, not new evidence. Margins equal the committed ones to about 2e-13. |
| 3. Reader API | A vector from the subset | `PortableRoute.read` on one unbatched vector, input validation, immutable weights. |

## Reader

```python
from lab.portable_route.reader import PortableRoute

route = PortableRoute.from_npz("lab/experiments/results/2026-12-17-activation-addressing/compiled.npz")
r = route.read(vector, stream=0)  # vector: shape (4096,), finite, real
r = route.read(vector, stream=0, force="negative")  # intervention
r.fires, r.margin, r.margin_positive, r.margin_negative, r.plan  # plan: index (East) if margin > 0 else scan (North)
```

It rejects batched, wrongly sized, non-finite, boolean or complex vectors and bad streams. Weights are read-only copies. `two_order_mean(a, b)` averages the two option orders. The 32 streams are 32 separately fitted learned readers, not an ensemble: read each vector with exactly one stream and never average margins across streams. The committed run read families `16s..16s+15` with stream `s` (`stream_for_family`); that is a property of the run.

## Pipeline assumptions (not checked by the reader)

The reader only checks shape and finiteness. It is valid only for vectors produced exactly as the committed run did; extraction is not reimplemented here and needs the frozen host.

- Host Qwen/Qwen3.5-9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16, hidden size 4096 ([capture seal](../experiments/results/2026-12-16-nearby-semantic-changes/capture-seal.json)).
- State is the last-token output of decoder layer 15 on the chat-formatted prompt, averaged (float64) over the two option orders ([near_scope protocol, "Fixed read path"](../near_scope/PROTOCOL.md), [extractor](../farm_voice/extract.py)).
- Prompts are the six renderings of [`lab/near_scope/build.py`](../near_scope/build.py) over the [query_voice workloads](../query_voice/worlds.py). The gate was fitted on 32 `match` vs `violate` anchors; see [paired_route protocol](../paired_route/PROTOCOL.md).
- The plan costs are SQLite VM progress ticks (step 100) and depend on the SQLite version. The committed observations used 3.45.1; on another version `demo` and the tests skip the tick re-measure and say so.

## Provenance of the shipped states

`data/provenance.json` holds the sealed `audit.pt` SHA256, the bank hashes, the git commit of the capture, the SHA256 of every shipped bf16 row, the prompt of each first-order row, and the fixed selection rule with the chosen families. `data/states.npz` stores raw bf16 bit patterns (both orders, so the float64 mean is exact) for families 1, 36, 8, 19, 13; its hash is verified on load. The selection rule (`replay.RULES`): for each predicate, the lowest family index not already chosen, evaluated on the committed results only. The states come from the public synthetic SQLite cases; no private input or model weight is stored.

To rebuild from the scratch capture (needs torch; the file `/tmp/pppc-near` names the directory):

```bash
python -m lab.portable_route.export_states --source /tmp/pppc-near
```

It refuses to write unless the capture manifest equals the committed seal, the `audit.pt` hash matches, the bank digests match and every exported prompt matches its family, style and order.

## Files

`reader.py` reader · `replay.py` full replay and selection rule · `subset.py` state loading · `workload.py` stdlib SQLite re-measure · `demo.py` · `export_kit.py` · `export_states.py` (torch, one time) · tests in `tests/unit/test_portable_route*.py`.
