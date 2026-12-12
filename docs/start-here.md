# Start here (compute-machine agent)

**Historical H100 procedure.** For the current home-learning work, use the [handoff](../HANDOFF.md). Do not launch these queues as part of that handoff.

Tutorial. You are an agent on a machine with H100 GPUs. This repo was prepared for you by an orchestrator session that cannot run GPUs. Your job: run the experiments, throw many variants at the wall, file honest verdicts, and report back. Follow the steps in order.

## 1. Read (30 minutes, once per context window)

1. [AGENTS.md](../AGENTS.md): standing orders.
2. [docs/constitution.md](constitution.md): what this is for, and the four principles.
3. [docs/reference/pppc-history.md](reference/pppc-history.md): what was already tried. Do not repeat it.
4. [docs/reference/literature.md](reference/literature.md): what shared geometry supports.
5. [lab/experiments/AGENTS.md](../lab/experiments/AGENTS.md): the experiment protocol. Predictions are already written for you in `lab/experiments/planned/`. Do not edit Predictions.
6. [.agents/notes/proposed/architecture/2026-12-10-pppc-v2-writer-format-reader.md](../.agents/notes/proposed/architecture/2026-12-10-pppc-v2-writer-format-reader.md): which experiment tests which part.

## 2. Set up

```sh
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,fla]"          # fla = fast GatedDeltaNet kernels; without it Qwen3.5 runs a slow torch path
huggingface-cli login                   # Llama is gated; everything else is public
wandb login
export PLATOKEY_CACHE=/fast/disk/platokey   # map cache and big artifacts; never inside the repo
python -m pytest tests -q               # CPU tests, includes the self-replay identity gates
python scripts/verify_datasets.py      # every public dataset id loads
```

Then check and pin model ids. Open `configs/models/*.yaml`. The host revision is pinned. Donor ids were written from memory: confirm each exists (`huggingface-cli repo info <id>` or load it), fix wrong ids, and pin a revision for each. Record every fix in a commit.

## 3. Gate: smoke on real models

```sh
bash scripts/smoke.sh                                   # tiny models, proves plumbing (about 10 minutes on CPU)
MODELS=qwen_9b_from_27b bash scripts/smoke.sh           # real host + 27B donor, tiny sizes, 2 GPUs
```

Both must end with `smoke ok`. Look at the smoke result.json files: `self` / `self_replay` must equal native. If not, stop and fix hooks for the real model (see `src/platokey/hooks.py`, `_LAYER_PATHS`).

## 4. Waves

Run each wave with the GPU queue. Each line of a queue file is `<gpus> <command>`.

```sh
python scripts/gpu_queue.py lab/spikes/probe-bank/queue_wave1.txt
```

| Wave | What | Why first |
|---|---|---|
| 1 | Frame sweep, key swap, transplant, consensus, memory tokens on the 9B (and on targets) | Format gates and the cheap premise tests. Results pick the layers and the map family for wave 2. |
| 2 | Reader transfer at the layers wave 1 found; memory portability; fine-tune oracle | The main questions. |
| 3 | Probe bank variants (see [lab/spikes/probe-bank/README.md](../lab/spikes/probe-bank/README.md)) and your own ideas | Throw things at the wall. |

Between waves, write down what you learned before you start the next wave. If wave 1 shows rotation loses to ridge, switch the default (`frame` and task arms) before wave 2, and record the switch as a dated Method amendment in each affected planned file.

## 5. File results

For each planned experiment:

1. Copy result.json, rows.jsonl (if any) and a short `summary.md` into `lab/experiments/results/2026-12-10-<slug>/`. Large files go to `ignored/experiment-artifacts/` with a pointer file.
2. Add Results, Verdict (supported / not supported / can't tell, with the paired number), and Updated hypothesis to the planned file. Move it to `successes/` (supported) or `refuted/` (not supported or can't tell). Set `Status:`.
3. Run `python scripts/verify_template.py`.
4. Commit. One commit per filed experiment.

Spikes (probe-bank runs with no planned file) go in `lab/spikes/probe-bank/results/` with a 3-line note each: what, number, what it changes. A spike that turns out to matter becomes a NEW planned experiment with fresh predictions. Never backfill predictions.

## 6. Report back

Write `REPORT.md` at the repo root when you stop. Keep it short:

- One line per experiment: name, verdict word, the paired number and interval.
- The three answers: portability, stronger reader, concept keys.
- What surprised you. What you would run next with the same budget.
- Total GPU hours used.

## Rules that matter most

- **The host is frozen.** No weight updates of Qwen3.5-9B as a memory. The LoRA in the fine-tune oracle experiment is a teacher and a ceiling only.
- **Public data only.** Do not add private data. Do not upload anything except W&B metrics and configs.
- **No theater.** A failed gate is a broken run: fix and rerun, do not file it as a verdict. A stub is not a result. If something blocks you, say so in REPORT.md.
- **Fill the GPUs.** Run variants in parallel. One big move beats five small ones. Before any probe, write: what number you expect, what anchors it, and what you do differently for each answer ([lab/spikes/probe-bank/README.md](../lab/spikes/probe-bank/README.md)).
- **Escalate to the owner** (in REPORT.md) before you: change a main prediction's meaning, add a non-public dataset, or use a weight update outside the oracle experiment.
