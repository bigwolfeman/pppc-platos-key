# Compress after writing

Engineering diagnostic, specified during calibration of the width pilot, before loading any registered weights, queries or outcomes. Distinct from compressing the input to the learner. Inspect the archived fast matrices only, not a new GPU trial or a behavioral verdict.

```
for each sealed family and arm, factor the final learned matrix in float64
save the leading two singular components as two float32 factors; reload without the original
measure the Frobenius and operator residual, directional energy and storage cost
compare rank one, rank two, and the rank-two factors after bfloat16 rounding
bound the ideal scalar error for unit evidence and context; never guarantee bit-exact BF16 behavior
```

For evidence e, project feature c and fast weight M, r = eᵀMc. Each ordinary scalar-loss update from zero is a sum of outer products of the form `error * e cᵀ`. All right factors lie in the span of the project keys seen during training. Within this synthetic design the *name is at the beginning* of the prompt, and the causal transformer should produce one fixed key for each of two project names. The same name projection and centering are used everywhere. In exact arithmetic the rank is at most two, even if e has 4,096 components. Actual finite-precision noise or different token boundaries could raise the observed numerical rank. The cutoff of two comes from the task structure, not a search over outcomes. It does not assume that Qwen in real use has just two distinct context vectors.

For unit inputs and reconstructed weights R, |eᵀ(M−R)c| ≤ ||M−R||₂ ≤ ||M−R||F. At gain 2 double that bound for the ideal margin. This covers any future unit inputs, not the rounding of a BF16 head. No probe routing, word mapping or episode memory is used to reconstruct the matrix. Factor payload excludes headers, shared interface, data logs and workspace. Two factors would enlarge a 32×32 matrix only if the factor rank were at least 16; they are especially attractive for tall matrices. Do not count weight compression as a scientific win on semantic transfer.

## Observed

All 256 matrices (eight conditions × 32 independent two-project streams, not 256 independent trials) had numerical rank two at the default PyTorch FP32 tolerance. Full single-view retained a median 80.0% of squared norm at rank one, balanced full 83.4%. After saving and reloading FP32 rank-two factors, the worst relative Frobenius residual over the entire bank was below 9×10⁻⁸. The worst 2× ideal scalar bound was below 1.1×10⁻⁶ across all arms, below 8×10⁻⁷ for the full single and balanced matrices. BF16 factor rounding increases the bound to about 0.046 and 0.042 logits for those two arms. No BF16 equivalence guarantee and no new model calls.

For 4,096×32, the fast-weight FP32 payload is 524,288 bytes; the factor payload is 2(4,096+32) floats or 33,024 bytes (32.25 KiB). The learned 32×32 array is 4,096 bytes, or 512 bytes factored. This reduction concerns only the fast weight payload. It does not reduce the size of the feature extractor or the number of views. With many project keys the rank can grow to 32; then two-factor storage is no saving. A rank-two update can be small to store but still implement the wrong behavior.

Use `PYTHONPATH=.:src python lab/spikes/write-rank/inspect_rank.py /path/to/evidence_width` on the full [archived trial](../../experiments/results/2026-12-14-evidence-width-transfer/summary.md), optionally `--save /new/path.pt` for the serialization check. [Per-matrix bounds](result.json). `tests/unit/test_write_rank.py` also checks cases with too many distinct directions for rank two. Keep the archived tensors immutable.
