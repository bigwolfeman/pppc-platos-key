# AGENTS.md: platokey

Contracts for code in this package. Root orders: [../../AGENTS.md](../../AGENTS.md).

- **State convention.** `state(l)` is the output of decoder layer `l` (0-based), the residual stream after `l+1` blocks. `state(-1)` is the input embedding. `hooks.layer_at_depth(n, f) = round(f*n) - 1`.
- **Writes happen on the prefill only.** `hooks.patch` checks the sequence length (`expect_len`) and returns a fired count. A write that never fired is a bug: assert on the count.
- **Self-replay is the gate.** Writing a model's own states back must change no logit. `tests/unit/test_positions_hooks.py` checks it on a tiny Qwen3.5 hybrid and a dense Llama. Re-check on real models with the smoke run.
- **Aligned positions** pair tokens of two tokenizers that END at the same character (`positions.aligned_positions`). Both models have then read the same prefix.
- **Maps fit in float64** and apply in the input dtype (`align.LinearMap`). Fits are cached by a sha1 of (model ids, layers, anchors, kind) in `frame.cache_dir`.
- **Donors load one at a time** (`evals.common.load_donors` is a generator). Delete the donor at the end of its loop.
- **Outputs** go to the Hydra run folder (`runlog.Run`), never to the repo root. `result.json` carries pins and the full config.
- **Batching is right-padded.** Read the last real token with `batching.last_logits`; per-row writes use `batching.replace_rows`.
