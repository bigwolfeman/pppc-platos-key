# normalize_check protocol (locked before any code or measurement of this kit)

Independent CPU confirmation of one question: [all-fail residual at equal receipts](../experiments/successes/2026-12-17-normalize-check-all-fail-residual.md). It **supersedes** the invalid [original trial](../spikes/normalize-invalid/NOTES.md); nothing from that trial's data is reused. NumPy only, one thread, no network, W&B waived, Hydra required.

## What is reused unchanged (imported, hash-recorded)

`lab/normalize/world.py` (streams, records, experts, parser, `apply`) and `lab/normalize/learn.py` (`Decomposed`, `ValueModel`, `Table`, keys, `fit_logreg`, all hyperparameters: l2 1.0, 8 Newton steps, E0 bonus 0.05, detector threshold 0.5, probe cap 3, `MIN_N` 3, `NULL_P` 0.3). Old log builders (`log_gate`, `log_dec`, `log_full`, `log_bandit`) are **not** used: they execute the rest of the last record before slicing, so the physical charge could exceed the budget. World split design is the original one: 12 practice and 12 test sources per stream, 14/8 records per source per kind, H=6 hints, deviation 0.1, inherited and novel regimes, disjoint practice/test templates, labels and source ids.

## Why the original failed, and what changes

1. Gate 5 required `null <= frozen E0`. A learner fitted on random receipts is not chance: it still sees the public valid-output menu, and in `novel` any uncovered action beats E0 on records where E0 is wrong. A random-feedback arm is a **matched architecture**, not a baseline of known value. New: no gate states how the null compares to E0; `null - frozen E0` is reported. Gate 5 instead tests that null receipts and reward-free decisions are **independent of every hidden outcome**.
2. Budget accounting could overcharge before slicing. New: a provider object counts every call; a call beyond budget raises; the log loops check remaining budget before each call.
3. Hidden fields were reachable on the same object as public ones. New: decision code receives only `PublicRec`, built from the record text alone. Only providers and the scorer hold digests.
4. The primary learner is now required to beat its exact random-feedback twin.

## Isolation by construction

- `PublicRec(idx, obs, outs, expert_outs)` is built by `publicize(text)`: `parse(text)`, `apply` per menu action, `expert_action` per expert. `publicize` takes a string; it cannot read truth, digest, true action, source convention or a hint map. Feasible outputs and the expert menu are reconstructed from observed text only.
- `ReceiptProvider(digests, budget)` is the only code that compares an output to a digest. It returns accepted or rejected for one executed output and appends to its ledger. The scorer holds test digests; no arm holds a scorer.
- `RandomReceiptProvider(budget, rng)` takes no digests at all: accept w.p. 0.3 from its own generator.
- Validity: a `None` output is never submitted (the provider raises `InvalidOutput`, uncharged: invalid parses fail for free and are not logged). Submitting the same (record, output) twice raises `DuplicateSubmission`. The policies de-duplicate by output string, as the original did, so one receipt labels every action with that output.
- Privileged references (`rule oracle`, `menu oracle`, `best constant`) are computed by the scorer for reporting only. They never enter a fit, a log or a choice.

## Logs (one provider per log, budget exactly B, nested by construction)

Each (stream, B) builds its own log with its own provider; the loop stops the moment `remaining == 0`, possibly mid-record. Per-record random choices come from `default_rng([seed, stream, tag, record_idx])`, so the log for B is the prefix of the log for any larger B (tested).

- `gate log`: per record, each distinct valid expert output (1 to 3).
- `decomposed log`: same; if every expert output was rejected (all submitted), up to 3 distinct unsubmitted valid menu outputs in random order, stopping at the first accepted.
- `full log`: per record every distinct valid menu output.
- `bandit log`: up to four sweeps, one random not-yet-submitted valid output per record per sweep.
- `null log`: the decomposed policy driven by a `RandomReceiptProvider` (tag 5).

Every log is charged exactly B receipts (gate 4). Arms using the same log share it and are charged once.

## Arms

| arm | log | role |
|---|---|---|
| `gate only` (menu-only: chooses among expert outputs) | gate | primary control |
| `decomposed` (gate + detector + residual) | decomposed | **primary learner** |
| `decomposed no residual` | decomposed | same log, gate part only |
| `value all` | decomposed | same log, per-action value model, no expert prior |
| `direct full` | full | strongest value learner on the full-information log |
| `typed table` | full | strongest typed table (hint, attributes; back-off) |
| `direct bandit` | bandit | one random receipt per record |
| `kind table`, `source-id table` | full | shortcut controls (source-id must equal E0 on fresh ids) |
| `null decomposed`, `null value all` | null | exact architecture on random receipts: tests feedback |
| `frozen E0` | none | literal old default; described, not assumed to be chance |
| `random expert`, `random valid` | none | reward-free input-only policies (uniform valid expert output, uniform valid menu output) |
| `rule oracle`, `menu oracle`, `best constant` | none | privileged references, reporting only |

Budgets B in {128, 256, 512, 1024}. Nulls at every B. **Primary inference at B=512 only.** Other budgets, arms and strata are exploratory.

## Metrics and statistics

Test receipt rate over all 384 test records per stream. Exact strata from the world (scorer side): `e0 ok`, `address` (E0 wrong, some expert right), `all fail` (no expert right; **counted, not assumed absent in `inherited`**), `informative`. False change: E0 correct, arm submitted a different rejected output. Also: per-kind rates, off-menu writes (output not among the expert outputs) and their acceptance, practice all-fail counts in each log. Inference: paired per-stream differences, 10,000-resample stream bootstrap (seed 0), 95% percentile, k/n streams positive. 32 streams per regime. No multiplicity correction: one main comparison, everything else exploratory. Only the fresh trial may carry inferential claims; the smoke (seed 20261450) is a rehearsal.

## Gates (a failed gate quarantines the run; no selective verdict)

1. **Oracle and coverage**: the rule oracle is accepted on every practice and test record; `publicize` round-trips every record; per regime the number of test records with no correct expert is counted and reported.
2. **Public view**: `publicize` output equals the one built from a poisoned copy of the record (truth, digest, true action, source convention replaced by raising sentinels); `PublicRec` has exactly the allowlisted fields.
3. **Split**: no shared source ids, no identical record text between practice and test.
4. **Budget**: for every log, `provider.calls == len(events) == B` exactly, no call after budget, no duplicate or `None` submission, every arm's `receipts == B`; log(B) is a prefix of log(1024).
5. **Receipt independence**: (a) every null log is event-for-event identical when the hidden digests handed to a sibling provider are replaced by poison, i.e. generation never touches a digest; (b) reward-free arms make the same test decisions when every practice and test digest is replaced and never call a provider; (c) positive control: the real gate and decomposed logs **do** change when digests are permuted (so the test can fail).
6. **Provenance**: clean tracked tree, git commit, own and imported file hashes, resolved Hydra config, library versions. The trial refuses a dirty tree.
7. **Seeds**: smoke and trial seed bases differ from each other and from the original 20261217, 20261218, 20261219.
8. **Test isolation**: arm decisions on test records are identical when the hidden test digests are poisoned (only the scorer reads them).

## Pseudocode

```
for regime in {inherited, novel}, stream s in 0..31:
    stream = make_stream(seed, s, regime)               # unchanged world
    P = [publicize(r.obs.text) for r in practice]; T = same for test   # public only
    digests = [r.digest for r in practice]               # held by providers
    for B in budgets:
        log_X = policy_X(P, provider(digests, B), rng_keyed)           # X in gate, dec, full, bandit
        log_null = dec_policy(P, RandomReceiptProvider(B, rng))
        assert provider.calls == len(log) == B
        arms fit on (P, log) ; decide(T) -> outputs
        scorer.count(test_records, outputs)              # strata, per kind, false change
    gates 1-8 evaluated per stream and aggregated; any failure -> quarantine
paired stream bootstrap on rate
```

## Scaffold limits (stated before results)

Hint-to-convention is a lookup, so a typed table can be strong; the 0.1 deviation caps cue-based arms. Experts, featurizer and world share an author; text is templated; test records are decided independently. Supervision is outcome-only but the learner sees public hint tokens, so a local hint lookup is an advantage the null lacks for structural reasons: null vs primary measures the information in receipts given the same code path. Estimates are for this synthetic world only.

## Departures from the original protocol (declared)

Log builders and budget accounting (strict, mid-record stop); per-record keyed random streams; gate 5 replaced; `lexical full`, hint-shuffle and flip-pair diagnostics dropped (not needed for the question); added `random expert`, `random valid`, nulls at every B, off-menu counts. Seeds new. Learners, hyperparameters, world and statistics method unchanged.

## Clarifications made while writing tested code (before any smoke or trial measurement)

- When every expert output is invalid for a record (possible: no expert reading parses), `random expert` and all expert-choosing arms fall back to the E0 output, which is a known failure and uncharged.
- A single learned arm call `decide` on the public view only; the end-to-end report supports one-regime dev runs (registered contrasts need both regimes and B=512).
- Unit tests assert structure and invariants only (budget, poison, independence, verdict rule on synthetic numbers), never arm accuracy.
