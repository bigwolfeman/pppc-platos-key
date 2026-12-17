# Can the public-task result be served without the original examples?

Engineering verification of the [public request study](../../experiments/successes/2026-12-17-public-intent-transfer.md), not a new performance study. The reported computation used the dual for efficient fitting across 128 local policies. This can retain training features at evaluation time. Verify an actual weight-only read in a new isolated process. Do not ship raw customer queries or any individual hidden states. A tiny set of aggregate *learned weights* is different from a model checkpoint or a transcript, and may still encode information about the synthetic task. No claim of privacy guarantees.

```
fix two source representations: final pre-head raw view and two-view mean, 16 practice items per intent
center and unit-normalize using the practice-only mean
compile the old ridge dual for each workspace to one 4096 × 4 matrix and 4-vector bias; verify all decisions at FP64
compare FP32 independently at the same decision threshold and count changed top choices across all 128 settings
export only the first workspace's readouts (fixed before export), including centering and normalization constants
isolate the reader in a new process with only weights and fresh input vectors; never give it the source library, supports, or text
audit against committed study predictions, include degenerate/invalid input tests and a portable synthetic-vector check
```

The setting-specific action map is synthetic and not a real service-level agreement. Attach the source revision, layer, exact prompt semantics, ordinal candidate meanings and original Banking77 attribution. Predeclare one workspace export at both precisions only if needed: if all choices at FP32 match, use FP32; otherwise ship FP64 to preserve source precision and include the FP32 discrepancy. Keep raw activation arrays out of Git. No paid work.

## Results and use

Both single (`raw`) and dual (`head`) views gave **0 changed top choices** between FP32, FP64 and the corresponding sealed dual scores (394,240 per condition; 3,080 test queries reused across local mappings). Exported workspace zero as `raw.npz` and `head.npz`, 82,686 bytes each. Each reproduced all 3,080 choices both batched and individually in a CPU check; the batched check used a separate process supplied only `reader.py`, an inference-only checkpoint and input vectors. This does not imply exact score parity, stability under a different numerical library, or that compressed training evidence is private.

Use `python reader.py raw.npz features.npy` with NumPy. Output 0/1/2/3 means 1/2/4/7 business days. This is **one artificial local preference**, not a rule suitable for banking customers. The inputs must be a 4,096-element float vector or a row-major matrix from Qwen/Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16 last true token **entering the output projection**. Raw means the stripped request passed through the same non-thinking native chat renderer as `lab.voice_transfer.prepare.render`. For `head.npz`, average that state with the corresponding state for `Identify the operation actually requested, distinguishing it from any alternatives that are ruled out.\nRequest: ` followed by the same text. Labels do not enter the prompt. Inputs from another host, tokenizer, prompt layout or layer are not interchangeable. The reader cannot detect a semantic mismatch by tensor shape. Reproduce from the original full archive with `python check.py ROOT` where `ROOT/trial` and `ROOT/gpujob/farm_voice/capture` are populated; `check.py` writes weights next to itself. No raw inputs distributed. Run tests with `python -m pytest tests/unit/test_public_weight_replay.py`.

Derived from Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807) and the [Banking77 release](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); assigned arbitrary deadline outcomes and fit alternative decision weights. [Original full study and caveats](../../experiments/results/2026-12-17-public-intent-transfer/summary.md).
