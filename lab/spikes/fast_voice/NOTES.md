# Watching before writing

Engineering spike. No inference benchmark or evidence of generalization. Only tiny random offline models and synthetic labels. This tests a way to prepare modifications, not a production watcher or a replication of Titans.

```
wake: emit native logits with a fixed-size linear side branch on one frozen feedforward projection
    keep an offline receipt for the prefix, prior decision, host and exact sidecar version
    retain no KV, recurrent state or training graph
when independent evidence arrives:
    no verified replacement or stale receipt -> do not write
    otherwise reconstruct the decision, verify it matches, differentiate corrected-token loss w.r.t. the side branch
    optionally remove gradient components along protected prefix features
    propose one norm-bounded update without modifying the deployed branch
    if the projected direction is exhausted or the local loss fails to improve, abstain
    send a proposal to separate review; local improvement is not an admission test
serve: load the selected fixed-size tensors into a fresh matching host, without the writer, receipt or episode
```

The served reader always sees the current activation. No project router, per-case matrix, scope labels, looked-up examples or saved state in the prompt. The external writer must associate evidence with the exact choice; a scalar failure alone does not identify the target token. A candidate remains quarantined unless independent replay establishes transfer, specificity and retention. The prototype accepts a trusted caller's correction; it cannot authenticate that caller. No auto-deployment or real-user monitoring.

At one `mlp.down_proj`, let x be its input, W the frozen projection, P a fixed random compression, and F the fast matrix (initially zero). The read is W x + F(P x); a bias, if present, stays in the original module. This has the same linear map as W + FP, up to floating point. Its fixed random input factor makes it a constrained adapter, not a new class of memory. The branch acts at **every token**, not just an externally selected answer slot. Only F is differentiated. The update uses the gradient of the corrected next-token cross entropy through the frozen suffix. For protected features spanning Q, project G to G - (GQ)Qᵀ before clipping. If all projected inputs of an old prefix lie in Q and upstream features are fixed, that branch contribution cannot change there in exact arithmetic. Not a guarantee on nearby queries; the protected span can fill. P, F, model identity, site and shape suffice for serving. Rebuild protections offline for later writes. The gradient is computed on a fresh replay, not on a production trace. No persistent autograd, KV or recurrent state.

## Checks and limits

`python -m lab.spikes.fast_voice.reset` starts the writer, lets it exit, and starts an independent reader from a deterministic random Qwen3.5-style fixture and the branch checkpoint. The target is fabricated for the mechanics check. The reader gets no training receipt, saved host state, old tokens or KV. The harness checks only that a different query has the same non-native logits with the checkpoint on both sides, and native output is recovered without it. A change on a different query could be a regression. No knowledge-transfer conclusion follows. Unit checks: `python -m pytest tests/unit/test_fast_voice.py -q`.

For Qwen3.5-9B's text MLP (12,288 → 4,096), width 32 implies 131,072 plastic entries, 393,216 fixed entries, 2 MiB total FP32 payload at one site, excluding activations, any writer-only buffers, and metadata. This is a shape calculation, not measured 9B performance. The implementation uses eager Python hooks in a single process, not a concurrent inference backend. The writer replays one greedy next-token decision; it does not support a sampled trajectory, causal attribution to spans, arbitrary multi-token edits, or an asynchronous queue of rebased corrections. Byte-exact receipt replay will intentionally reject nondeterministic scores. Reset normally means clearing episodes from serving; the writer's evidence and rollback trail stay separate and auditable.
