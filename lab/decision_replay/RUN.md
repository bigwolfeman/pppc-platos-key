# First local decisions: operator handoff

**Pilot complete.** Read the [results](PILOT.md) before using this reproduction tutorial. No repeat rental or follow-up authorized. Use source `9f9f690` for exact reproduction. Read [DESIGN.md](DESIGN.md) first. The first two prediction files were committed before the implementation. Do not edit predictions or add seeds, donors, training or probes to fill a budget. Do not upload prompts, raw logs, weights or private data. W&B is disabled. The registered host is a single BF16 Qwen3.5-9B, no donor, no judge, no sampling. This is a first-action simulator, not a claim of real software proficiency.

## 1. Establish the budget and exact checkout

Use the existing `pppc/home-decision-replay` branch on the Lor computer. Keep the same Git SHA, software and machine through all stages. In the repo root:

```bash
git status --short --branch; git rev-parse HEAD
source .venv/bin/activate
export OMP_NUM_THREADS=2 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/verify_template.py
python -m pytest tests -q
python -m lab.decision_replay.run
python -m lab.decision_replay.quote --gpu L40S --minutes 60 --cap 3
```

Activate the venv (a legacy test runs `python` as a subprocess). Preflight must return 12 families, 38 events, 24 ordinary, 24 exception, 12 changed and 12 retained decisions, 48 earlier probes. It needs no model or network. The quote command only reads live Lor offers and balance; it neither reserves capacity nor approves spending. No extra credit should be assumed. Use `lor billing get` to check expiry; no private credentials are required for the experiment. The CPU regression suite exercises the complete control path with scripted scores, not a scientific result.

**Ask for a single pilot ceiling before any rental.** Recommended maximum $3, one L40S 48 GB, 4 vCPU, 32 GiB RAM, 60 minutes total including setup and teardown; $2.35 rounded up at $2.340064/h on Dec 11. One seed (0), 12 families, two projects. Cuts: use the owner's Spark instead, stop after the smoke, or omit E2. No partial E1 verdicts. No automatic retry or extension. If L40S is unavailable, requote and get approval for the alternative. A single H100 with the same CPU and RAM is $4.65 per hour rounded up at the checked rates. Avoid whole-node billing. The CPU smoke below is optional if already verified. No spend on D1–D9 until a separate evidence and budget decision. Treat the rest of the balance as reserved, not a spending target.

## 2. Prepare one machine

**Free CPU plumbing** on the existing sandbox, not a result (use a separate root):

```bash
OMP_NUM_THREADS=3 python -m lab.decision_replay.run stage=smoke models=cpu_qwen35_08b root=ignored/cpu-replay
python -m lab.decision_replay.run --verify ignored/cpu-replay/smoke
```

**Spark:** use a vendor-supported ARM64 CUDA PyTorch environment. Keep its torch build. Check native CUDA and BF16 support and confirm the model fits before running. The exact Spark environment and throughput are untested. The evaluation requires Transformers with per-row `logits_to_keep`; do not replace PyTorch to force the install. If unavailable, stop and report. No custom kernels are required for the short inputs. Do not quantize or switch model to claim a registered result.

**Optional Lor rental, only after approval:** never rent a machine to read docs or write code. In a local shell, make a self-contained bundle first:

```bash
git bundle create /tmp/home-replay.bundle HEAD
git bundle verify /tmp/home-replay.bundle
```

Read the GPU skill, `lor vm limits`, booking and cluster rates again. Use one GPU VM with the quoted shape, expiration no later than 60 minutes, and the default PyTorch image (tested stack target `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel`, not a CUDA-only base). Record its ID and actual expiry. Do not keep a VM running while waiting for a person. `lor vm cp /tmp/home-replay.bundle "$V":/root/home.bundle` transfers the clean source without GitHub credentials. On the machine:

```bash
git clone /root/home.bundle /root/home-replay
cd /root/home-replay
python -m pip list --format=freeze | grep -E '^(torch|torchaudio|torchvision)==' >/tmp/keep-torch.txt
python -m pip install -c /tmp/keep-torch.txt transformers==5.27.0 hydra-core==1.3.8 accelerate==1.16.0 numpy==2.5.5
export PYTHONPATH="$PWD/src" HF_HOME=/root/hf HF_HUB_DISABLE_TELEMETRY=1
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_arch_list()); assert torch.cuda.is_bf16_supported()'
python -m lab.decision_replay.run
git status --short
```

On Spark set an appropriate writable `HF_HOME` instead. There is no editable install on the runner: PyTorch comes from the image; `PYTHONPATH` points at source. Re-export variables in new shells. Never include Git credentials in a bundle or command. Do not run the entire development test suite on a metered card. On a rental, monitor memory/utilization during work (`nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5`) and set an independent cutoff at least 8 minutes before expiration. If setup fails, release immediately. Do not leave a background sleep loop instead of watching the actual process status.

## 3. Climb one stage at a time

Commands below run from the clean repo root on the chosen machine, with `PYTHONPATH` set. Each invocation ends after its stage. Check its exit status, not `pgrep`. Run one writer per output root. The first model download and cold starts count toward wall time. No remote launch is built into these commands.

```bash
python -m lab.decision_replay.run stage=smoke
cat ignored/decision-replay/smoke/result.json
```

**Gate:** 12 replay-only prompts; no audit cases. Confirm model pin, full-bank length, finite scores, batch vs singleton top-action agreement and memory headroom. A failed check is not an outcome. If numerical behavior is batch-sensitive, use `batch_size=1 root=ignored/serial` on *every* stage in a fresh root before seeing any audit metric. Never change the scoring criterion. If the ETA no longer fits, export and delete. Estimate time from `performance.scoring_seconds / performance.new_tokens`; plan conservatively for reloading and overhead. With the pinned tokenizer, E1 has 346 distinct prompts / 50,140 unpadded tokens before the small batch check. E2 adds 96 historical prompts / 10,512 tokens plus up to 192 new one-note reads, many shared. These are input counts, not measured GPU speed.

```bash
python -m lab.decision_replay.run stage=transfer
cat ignored/decision-replay/transfer/summary.md
```

**E1:** [Project decision transfer](../experiments/successes/2026-12-11-project-decision-transfer.md). Complete 432 item-arm rows. Compare `ordinary` → `automatic-none` over **24** choices, **12** paired families, not 432 independent observations. A note can fail to help because it was not found or not used. Check forced vs wrong twin, forced vs automatic, `family_hits`, prompt cost, both twins correct, answer-position skew, exceptions and reversed vs stale separately. A family hit is not proof of currency. The forced note is an addressing diagnostic, not an upper bound on capability. The instruction bank has extra context: compare costs, do not call it token matched.

**Pause:** preserve E1, record the branch reason. Continue to E2 only if authorized, E1 passes integrity checks and notes have a plausible signal (positive net forced vs no memory and vs wrong twin on ordinary cases). Otherwise stop and diagnose before paying for storage experiments. If forced helps but automatic does not, prioritize addressing and label any E2 diagnostic as conditional. Nothing in E2 may be tuned on the E1 audit. Do not wait on an idle VM.

```bash
python -m lab.decision_replay.run stage=selection
cat ignored/decision-replay/selection/summary.md
```

**E2:** [Counterfactual write selection](../experiments/refuted/2026-12-11-counterfactual-write-selection.md). Complete 720 rows including 432 shared controls, 96 past paired reads and 192 budgeted reads. E1 prompt scores are copied and reused, not fresh replications. Only the 96 past reads determine the surprise and uplift rankings. Check that each project has four distinct records per bank, inspect ties and overlap, and compare `ordinary` → `uplift-recency`. A tiny or identical selected set can make the comparison uninformative. No second seed as a remedy. Test on fresh families before a deployment decision.

**Separate selection from retrieval:** read the `ideal_*` diagnostic only after recording the main lexical comparison. For each frozen bank, perfect routing supplies the correct rule if retained and nothing otherwise. Compare `ideal_uplift-ideal_recency` against `uplift-recency`. If ideal routing helps but lexical routing does not, investigate access before changing the writer. If neither helps, do not attribute the failure solely to routing. If lexical wins without an ideal advantage, inspect whether distractors help or harm. `selection.ideal` reports all 245,025 equally likely bank pairs analytically under ideal reads, using the already observed forced and no-memory choices. It is not an increased sample size. Do not tune the bank from it. Inspect `forced-instructions` in E1 for both rescue and damage even at equal net accuracy. Neither a small gap nor an interval covering zero establishes equivalence.

Both stages: report k/n, rescues and losses; 95% paired bootstrap over families (10,000 draws). Positive lower endpoint supports the registered directional prediction, negative upper endpoint contradicts it, overlap with zero is inconclusive. Never pool controls across projects or count duplicated prompts as independent evidence. This is a deliberately small diagnostic pilot. No hypothesis verdict from a failed gate. Log sampling assumptions, targeted exceptions, scope errors, peak memory, tokens, wall time, actual billing and decision in a short report. Follow [filing rules](../experiments/AGENTS.md) with one commit per valid experiment. Do not promote a default or change a prediction without review.

## 4. Copy, reconstruct, release

`manifest.json` binds the fixture, code, config, model and software. `ledger.jsonl` is synthetic. `scores/` holds atomic prompt checkpoints. `rows.jsonl`, `summary.md` and `result.json` are reconstructed from them. `performance` measures this invocation only: include prior attempts in total billing. For an interrupted stage repeat the identical command on the original checkout and machine. A corrupt file or manifest mismatch stops reuse. A completed stage re-verifies without loading a model. Do not mix roots. `--verify` checks reconstruction, not truth of model provenance.

On the machine, verify each completed directory and pack **only** the run outputs, even after failure:

```bash
python -m lab.decision_replay.run --verify ignored/decision-replay/transfer
# also --verify .../selection if completed
tar czf /tmp/home-results.tgz -C ignored decision-replay
sha256sum /tmp/home-results.tgz
```

On Lor computer: `lor vm cp "$V":/tmp/home-results.tgz /tmp/home-results.tgz`, compare hashes and test extraction. Then **delete the specific rented VM immediately** (`lor vm delete --vm-id "$V"`), confirm with `lor vm list` and check the balance. Do this on failure too. Do analysis and filing off GPU. Unpack into a fresh ignored directory and run the same `--verify` on the original code revision. The complete archive remains local. Stop after E2; deliver the branch recommendation before another test.
