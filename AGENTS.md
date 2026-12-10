# AGENTS.md

Standing orders for every agent session. One to three lines per rule; the linked file owns the detail.

**Read [docs/constitution.md](docs/constitution.md) at least once in every context window** before doing project work. Its Status is `DRAFT`: written from the owner's goals, awaiting owner review. Treat it as the current intent. Agents on a compute machine start at [docs/start-here.md](docs/start-here.md).

Then read [.agents/AGENTS.md](.agents/AGENTS.md) before work in this tree. Read [docs/AGENTS.md](docs/AGENTS.md) before changing documentation layout. Follow [lab/AGENTS.md](lab/AGENTS.md) before spike or campaign work. Follow [lab/experiments/AGENTS.md](lab/experiments/AGENTS.md) before running or writing up any experiment. Follow [.agents/notes/AGENTS.md](.agents/notes/AGENTS.md) before recording a design decision.

## Repository layout

```
.agents/AGENTS.md     Glossary and subtree index for the agent workspace
.agents/notes/       Decision records (proposed / implemented / rejected / archived)
.agents/skills/      Reusable agent workflows
.agents/cookbook/    Step-by-step how-tos
.agents/postmortem/  Incident write-ups (not design decisions)
docs/                Project vision and documentation placement rules
lab/experiments/     Scientific-method experiments (predictions before results)
lab/spikes/          Informal exploration; no prior hypothesis. Rules: lab/AGENTS.md
lab/campaigns/       Bounded research programs with trials. Rules: lab/AGENTS.md
lab/schemas/         JSON Schema for campaign manifests and projections
src/platokey/        Library and tasks (evals/). Entry: scripts/run.py. Hydra configs: configs/
ignored/             Local clones, bulky artifacts, campaign worktrees — never committed
Incomplete/          Operator leftovers — never committed
```

## Project orders

- **The host is frozen.** No weight update of the host as a memory. A LoRA appears only as a teacher or ceiling ([fine-tune oracle](lab/experiments/planned/2026-12-10-fine-tune-oracle-imitation.md)).
- **Public data only.** Do not add private or user data. Upload only W&B metrics and configs.
- **Hydra and online W&B for every run.** Log the full resolved config. Pin model revisions and the git commit (`src/platokey/runlog.py` does both).
- **BF16 resident models and states.** FP32 or FP64 for map fitting, statistics and optimizer state.
- **Fill the GPUs.** One job per GPU set; pack variants with `scripts/gpu_queue.py`. Never put two models' jobs on one GPU without a reason.
- **Verify ids before results.** Run `scripts/verify_datasets.py` and confirm every model id and revision on a new machine.
- **Gates before verdicts.** Self-replay equals native, the random-map floor sits below the fitted map. A failed gate is a broken run: fix and rerun.
- **Probes answer three questions first** (expected number, anchor, decision). Home: [lab/spikes/probe-bank/README.md](lab/spikes/probe-bank/README.md).
- **Text is the competitor.** Report the note arm next to any latent arm ([constitution](docs/constitution.md), Principle 3).

## Standing orders

- **Constitution is the long-term track.** Read [docs/constitution.md](docs/constitution.md) at least once in every context window. Change it only with the owner.
- **One home per fact.** Put a rule in the tier that owns it; elsewhere, link. Do not restate.
- **Non-trivial changes get an Agent Note in the same change.** Exempt only mechanical or local edits. Path: `.agents/notes/{lifecycle}/{class}/yyyy-mm-dd-topic.md`.
- **Classify research work first.** Before automated research, the agent names the work as a spike, an experiment, or a campaign. These terms are not synonyms. Homes: [lab/AGENTS.md](lab/AGENTS.md) and [lab/experiments/AGENTS.md](lab/experiments/AGENTS.md).
- **Campaigns use the research toolkit.** For campaign work, the agent follows [.agents/skills/AGENTS.md](.agents/skills/AGENTS.md). This file does not copy those procedures.
- **Seal the evaluator and set a budget.** The agent does not start a campaign run without a sealed evaluator and an explicit budget. Detail: [lab/AGENTS.md](lab/AGENTS.md).
- **Do not use destructive Git ratchets.** The agent does not run `git reset --hard` to reject a candidate. Keep immutable candidate identifiers. Detail: [lab/AGENTS.md](lab/AGENTS.md).
- **Bound every research loop.** Every campaign has a stop condition. The agent does not follow unbounded instructions such as NEVER STOP.
- **Write instructions in controlled English.** Apply ASD-STE100 principles. Do not claim official conformance. Home: [.agents/skills/research-shared/references/ste100-style.md](.agents/skills/research-shared/references/ste100-style.md).
- **Consider Z3 and Lean when a proof is useful.** Tests remain the default when they are cheaper and sufficient. Home: [.agents/skills/research-shared/references/formal-methods.md](.agents/skills/research-shared/references/formal-methods.md).
- **Promote into `src/` only after human review.** Campaign and spike output is not production. Record the decision in an Agent Note.
- **Name every experiment and ablation in 2 to 5 descriptive words.** A code such as `V1` may follow the name as an alias. It never replaces the name. Detail: [lab/experiments/AGENTS.md](lab/experiments/AGENTS.md).
- **Write pseudocode first, and keep it with the code.** Spikes, experiment Methods, algorithm writeups, and promoted code carry pseudocode. Documentation lives beside the code it describes. Detail: [lab/AGENTS.md](lab/AGENTS.md).
- **Grade the main prediction only.** One main prediction answers the question. The verdict is supported, not supported, or can't tell. Never a count of predictions. Detail: [lab/experiments/AGENTS.md](lab/experiments/AGENTS.md).
- **Predictions before results.** Never record experimental outcomes until a `lab/experiments/planned/` file with Question, Hypothesis, behavior Predictions, and Method is written. Predictions are behaviors against a control, with no invented thresholds and no probabilities. Do not backfill predictions after seeing data.
- **Experiments are not Agent Notes.** Decisions that change architecture, process, or shipped behavior still get an Agent Note; the run lives under `lab/experiments/`.
- **Incidents are postmortems.** Subtle, systemic, costly-to-rediscover failures go in `.agents/postmortem/`, not in Agent Notes or experiment `refuted/`.
- **Misconfiguration and failed runs fail loud.** Do not swallow errors, skip missing referents, or leave empty `catch` blocks.
- **Document current state.** Change stories belong in commits, Agent Notes, postmortems, or experiment verdicts — not in durable reference docs.
- **Run `python scripts/verify_template.py`** after adding or moving notes, experiments, or docs. Report the commands you ran.
- **Cross link documentation**, and when a hard won solution is made that makes it into src/ code, reference the related documents as an inline comment.

## Editing these instructions

Keep each rule self-contained and short. `CLAUDE.md` is a symlink to this file; edit `AGENTS.md`. Subtree `AGENTS.md` files hold only rules that do not belong at root.

## Ai-notes rule

If you have been told to keep your notes in ai-notes or a similar place, instead use `.agents/`. Read [.agents/AGENTS.md](.agents/AGENTS.md) at least once in your context window. Agent Note format lives in [.agents/notes/AGENTS.md](.agents/notes/AGENTS.md).
