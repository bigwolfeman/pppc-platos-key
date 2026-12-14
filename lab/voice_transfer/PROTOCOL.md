# Persistent activation corrections · methods

One test of two-project learning, not a fact lookup benchmark or a deployed adapter. The plan and its dated lock are in `lab/experiments` under `2026-12-13-persistent-activation-corrections`. Only the synthetic task name identifies which convention applies. Neither an oracle route nor an external example store can be used by the neural branch. Every family starts a new independent stream of two projects. Do not describe 32 streams as one memory for 64 projects.

```
independently validate paired tasks, exact visible identities, label balance, chronology and tokenizer boundaries
commit hashes of practice, smoke, test, text controls and local answer key before any pretrained inference
observe every practice choice from the same pinned frozen host with no side branch
replay only the original errors in sequence; for each, recompute the current branch prediction before writing
save after-A state; protect up to eight directions from native-correct A positions; compare with no projection
save all final branches and a diagnostic readout fingerprint; export the file hashes; terminate the writer
provide ordinary test prompts only after the checkpoint seal; start fresh, never learn from test answers
measure privileged text references separately after sealing neural output; score with local-only ground truth
```

## Learning rule

The [tiny spike](../spikes/fast_voice/NOTES.md) defines the affine branch. It is active at every token of each fresh prefill, `use_cache=False`. At the input x to layer 23's feedforward down projection W, add F(Px) to Wx before the residual add, where P is the same fixed seeded projection and F starts at zero. Each independent stream has one F, not a function of which project's prompts are being read. Parent gradients and updates are prohibited. No switches between modules within a stream. A counterfactual name exchange changes only the user message.

For a native error with verified label y we replay the receipt under the current branch. If still missed, compute G, the gradient with respect to F of full next-token cross entropy. Apply G − (GQᵀ)Q for an orthonormal row basis Q (zero rows for plain writes). Normalize by the Frobenius norm, step in the negative direction, halve on non-improvement. Try 0.1 down through 0.003125 inclusive, take the first strict decrease on the current practice decision only. Abstain on an exhausted projected gradient (norm no more than 10⁻⁶ times the original); crash on nonfinite data. A lower local loss is not a generalization claim. We log decisions with North=0 and East=1, first wins a tie. The gradient sees the full vocabulary, not a renormalized two-action loss.

For B, Q comprises up to eight leading nonzero right singular vectors of all projected features at nonpadding positions in the native-correct A examples. Use FP64 for fitting the basis; judge numerical rank at the source features’ FP32 precision (largest singular value × maximum dimension × machine epsilon); FP32 for the update. These directions can protect common template features instead of the behavior of interest. Protection is approximate. The plain branch uses identical A weights and unprojected B updates. The shuffled branch trains on exchanged project names with the original targets, order and native-error mask. It has its own A protection on that schedule. Record actual writes; abstention rates can differ. The activation checkpoint contains only the pinned site and dimensions, compression, learned matrix and integrity hash. All practice history, labels, optimization state and protected features stay outside it.

## Gates and interpretation

One seed, 32 streams, four additional disjoint smoke streams. Programmatic tests on tiny random fixtures are for engineering only. Sealed answers are joined by id offline. The unit for the interval is an independent family of two projects; 128 switch/stay pairs, 256 individual transfer decisions and 64 unrelated decisions. Primary is the protected minus native both-correct rate, resampled jointly across whole families (seed 0; 10,000 draws; 95% percentile). Protection vs plain measures loss among A decisions correct after A, not all decisions and not just practice. Ignore zero-denominator resamples, report how many remain. Unrelated tasks are a narrow check, not a general safety test. Keep failed examples. Any regression rules out automatic deployment. Uncertainty spanning zero is inconclusive.

A constant-token solver scores no complete pairs, but a project-blind rule that follows just one property can still solve half the pairs on mirrored project twins. Therefore also inspect whether BOTH projects are correct on the same pair, and whether the decision changes on a project-name swap. These are diagnostics, not alternate primaries. Text conditions get the verified criterion explicitly, optionally plus all prior practice examples and outcomes. Their information is intentionally different. The test is only two-choice selection, not open-ended tool use or long-term learning.

## Execution

The registered batch has four independent streams. They occupy separate batch lanes and receive independent steps. Causal right-padding, read the final real position of each row, and discard padding before collecting protection features. Every branch gets a receipt for the current batch's token tensors, lengths, step eligibility, targets and fast weights. The complete host and source hashes are bound in the stage manifest. This is an offline simulation of verified practice, not the autonomous detection or authentication of delayed corrections. The original host controls which positions offer writes. A native decision is taken before the corresponding update; subsequent replays can skip it if the proposal is no longer necessary. The shared checkpoint after A is serialized and reloaded before B. Checkpoint-only neural tests happen after the writer exits. The archive stores checkpoint checksums and separate raw scores. The token cap is 2,048, well above the longest frozen input (640); no truncation.

```
# From repo root, with pinned project environment activated and $PWD/src on PYTHONPATH
python -m pytest -q tests/unit/test_voice*.py tests/unit/test_fast_voice.py
python -m lab.voice_transfer.run mode=check root=ignored/voice-preparation
python -m lab.voice_transfer.run mode=fixture
# After a measured run, verify the compact report or raw archive locally
python -m lab.voice_transfer.run mode=verify root=ignored/voice-transfer
```

The check command emits `smoke.json`, `practice.json`, `questions.json`, `context.json` and `truth.json` separately. Use a new output folder per run. `truth.json` is never copied to the measuring host. On the rental run `mode=smoke` with only smoke data. Confirm both visible-rule labels, >16/32 individual primary decisions correct with the explicit criterion, a finite loss-reducing step, resume and sufficient memory. Reject if 8 times measured smoke compute plus 300 s of overhead exceeds the remaining work deadline. Supply only practice next and run `mode=write`. Copy `write/manifest.json` off the machine before providing the held-out questions. Remove practice, smoke, writer logs and directories from the reader's root, retain the `branches` folder plus a copy of the writer manifest named `writer-seal.json`. Run `mode=read` in a new interpreter with the SHA256 of the sorted JSON manifest in `WRITER_SEAL` and `questions.json`. Compare full-vocabulary logits hashes on a separate diagnostic batch with each saved branch before/after restart. The generating code is public; isolation is by staged data flow, not security sandboxing. Do not call the generator in the GPU phases. Export the neural manifest before restoring practice and providing `context.json` for `mode=references` in another process. Restore original directories for archival. All phases write a new directory once, including on failure. No neural history is passed to a subsequent decision. The third process measures both context references and original practice reconstructions, never updates. Held-out outcomes are scored locally only. Replay checks all archived rows, stage seals and saved results, and checks the actual checkpoint files when present.
