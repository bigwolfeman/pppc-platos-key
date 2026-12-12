# REPORT: H100 run, 2026-12-11

For the separate home-learning experiments, see the [research handoff and findings](HANDOFF.md). This report covers only the original H100 work.

Budget plan B: about $47 of credit. One 2 x H100 VM (3.75 h, about $36, 7.5 GPU-hours), then deleted (`lor vm list` was empty at 07:06 UTC). Four of seven planned experiments were not run. W&B was skipped at the owner's request (runs used `wandb.mode=disabled` or `offline`; nothing was uploaded). At the end of this run the commits were local on the Lor sandbox.

**Evaluation correction (2026-12-11).** The transplant run did not establish generalization. With deterministic streams the old loader selected evaluation documents from the fitting set: 48 of 48 per domain in a synthetic reproduction. The historical run did not record document hashes, so its exact overlap is unknown. The [filing](lab/experiments/refuted/2026-12-10-stronger-donor-state-transplant.md#results) retains the original measurements. The [split fix](.agents/notes/implemented/bug-fix/2026-12-11-document-holdouts.md) does not change them. No rerun is reported here.

## Verdicts

| Experiment | Verdict | Paired number |
|---|---|---|
| [Frame transfer on hybrid host](lab/experiments/successes/2026-12-10-frame-transfer-hybrid-host.md) | supported | rotation minus ridge at host layer 15: +0.029 [+0.005, +0.053], +0.054 [+0.031, +0.077], +0.031 [+0.009, +0.053] on seeds 0, 1, 2; rotation minus random about +0.37 |
| [Stronger donor state transplant](lab/experiments/refuted/2026-12-10-stronger-donor-state-transplant.md) | can't tell (invalid holdout) | web, best layer 15: 27B rotation minus host native +0.016 nats [+0.00, +0.03] (needed below 0) |
| [Stronger reader evidence transfer](lab/experiments/refuted/2026-12-10-stronger-reader-evidence-transfer.md) | can't tell | `donor_rotation` 4 of 56 vs `host_evidence` 2 of 56, +0.036 [0.000, +0.125]; `position_shuffled` 6 of 56 |
| Consensus keys for concept matching | not run | |
| Stronger teacher memory tokens | not run | |
| Memory portability across versions | not run | |
| Fine-tune oracle imitation | not run | |

## The three answers

- **Portability** (a 9B memory moved into a 4B or Qwen3-8B): not tested. The only supporting fact is that a rotation map moves keys between the 27B and the 9B as well as ridge does.
- **Stronger reader**: can't tell, leaning no. Writing translated 27B states over the evidence span at donor layer 31 / host layer 15 moved 4 of 56 screened items against a noise floor of 2 of 56. The shuffled-position control did as well or better (6 of 56), and 3 of 30 already-correct items were lost. A text note plus the evidence was the best arm (7 of 56; 29 of 30 on the harm check). One layer pair, 56 items; the Method amendment in the filing lists every cut.
- **Concept keys** (consensus beats the best single model): not tested.

## What surprised me

- The frame sweep held out positions, not documents. The web-to-web domain check used training pairs. Position-level R² and key swaps favored different maps. Ridge has higher R² than rotation at all 64 layer pairs (0.51 against 0.38 at depth 0.5), yet rotation swaps keys as well or better at 30 to 32 of 36 pairs.
- On the potentially overlapping agent trajectories (SWE-agent), 27B states give lower loss than the host's own at four of five depths (layer 11: -0.755 nats [-0.83, -0.70]). That was not predicted, so it is a post-hoc lead and not a verdict. On web the same transplant loses 0.016 nats at its best layer, and on code 0.06 to 0.31.
- The 27B and sometimes the 9B open raw-text answers with an empty `<think>` block. The harness took the first line as the answer, so `memory_tokens` failed its smoke test and `reader_transfer` would have scored every donor answer as wrong. Both are fixed (`src/platokey/memtok.py`, `src/platokey/evals/reader_transfer.py`, a CPU test). Any other task that parses generations needs the same check.
- The archived `anchor_curve` rows in `frame_sweep` store the held-out count in `n`, not the anchor count.

## What I would run next with the same budget (about $36)

1. Reader transfer at `n_per_dataset=400`, layer pairs 0.25 / 0.375 / 0.5, with fresh predictions, because 4 vs 2 items cannot decide the main question. Note generation is the slow part (about 21 s per note); cap notes at 128 tokens or share notes across layer pairs.
2. Agent-trajectory transplant as a new planned experiment (more documents, a second donor).
3. The unrun wave 1 memory-token and consensus lines, which need the multi-donor models (about 60 GB more downloads). `allenai/Olmo-3-7B` does not exist on Hugging Face (repo not found); fix the id first.

## Gates and caveats

- The real 9B + 27B smoke test failed at `memory_tokens`. Only the isolated retry passed after the fix. Neither a complete real-model smoke pass nor a tiny-model smoke pass is verified. `self_replay` equals native in every run that checks it.
- The best frame-transfer layer was chosen on the same swap pairs it is scored on; seeds resample pairs only.
- Model ids and revisions were verified and pinned for Qwen3.6-27B, Qwen3.5-9B, Qwen3.5-4B, Qwen3-8B and Llama-3.1-8B (`configs/models/*.yaml`). Olmo is unpinned.
- `scripts/gpu_queue.py` was not used (single-job chain scripts instead, since two jobs cannot share 2 GPUs). All 139 CPU tests pass.

## GPU use

- Total: 7.5 GPU-hours (2 GPUs x 3.75 h), about $36.
- Mean utilization over the whole VM life was 25 percent per GPU (sampled every 5 s with nvidia-smi; log in `lab/experiments/results/2026-12-10-frame-transfer-hybrid-host/gpu_util_whole_vm.csv`). That includes model downloads, the smoke test, a compile of `causal-conv1d` and my debugging, so it understates steady-state use. During runs one GPU was usually busy and the other idle: the donor GPU idles in `key_swap`'s swap loop and in `frame_sweep`'s fits, and the host GPU idles during donor-only generation. A second job could not share the GPUs (the 27B takes 54 GB of 80).
- Not implemented: run the map fits on the donor GPU, or batch the state extraction (it runs one document at a time).

### Audit of the agent source (2026-12-11)

Replaying the original prefix selection on the [pinned SWE-agent revision](https://huggingface.co/datasets/nebius/SWE-agent-trajectories/tree/68195a1450865274106246d0d0296a1d6807b88e) gave **48/48** evaluation documents in the 64 fitting documents. The 48 came from **3** issue IDs: `Melevir__cognitive_complexity-15` (22), `Azure__azure-functions-python-worker-890` (15), and `AnalogJ__lexicon-336` (11). The Hub rows endpoint returned this revision with no truncated cells. This reconstructs the selection on a known revision, not the missing historical manifest. The nominal 48-document interval cannot establish performance across new issues. This check did not rerun a model.
