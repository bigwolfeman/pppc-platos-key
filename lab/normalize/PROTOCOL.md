# Normalize protocol (locked before any measurement)

Synthetic executable task, not a benchmark. CPU only, standard library plus NumPy. Written 2026-12-17 before any fixture, smoke or trial run.
Predictions live in the three planned experiments (`lab/experiments/planned/2026-12-17-normalize-*.md`); this file owns the world, split, arms, budgets and gates.

## World

A **stream** is one independent family: its own hint codes, hint-to-convention map, sources, practice pool and test pool. The stream is the unit of inference.

A **source** emits text records of four **kinds**. Each kind has a small **action menu**. An action is a deterministic standard-library parse/convert of the record's parsed fields. The hidden **convention** of a source is one true action per kind.

| kind | canonical output | menu (action = one index) |
|---|---|---|
| date | UTC calendar date `YYYY-MM-DD` of a stamped event | order {MDY, DMY} x clock {local stamp, already UTC} (4) |
| week | ISO date of a named weekday in "week N of Y" | week system {ISO Monday, US Sunday week 1 holds Jan 1, Saturday week 1 holds Jan 1} (3) |
| amount | integer minor units (cents) | separator style {US `,`/`.`, EU `.`/`,`} x rounding {half-up, half-even, truncate} (6) |
| count | accepted-item count | {n, total-n, total-void-n, n-void} (4): count versus complement and void handling |

A record is built so that the true action reproduces the canonical truth. Other actions may give another valid output or `None` (invalid parse; known to fail, free). **Receipt**: the downstream checker compares the sha256 of the submitted output to the hidden canonical digest and returns accepted or rejected for that one executed output. The learner never receives the truth, the true action, the hint map or the source convention.

Conventions: a stream has H=6 invented hint codes (`xx-YY`, no real-world meaning). A hint maps to one true action per kind. A source with hint h follows h's action for each kind with probability 0.9 and deviates (a random other legal action) with probability 0.1, independently per kind. Deviation makes the cue imperfect on purpose.

**Old experts** (menu): three evidence-aware convention bundles. E0 (default, old) = (MDY local, ISO week, US half-up, n). E1 = (DMY local, US week, EU half-even, total-n). E2 = (DMY utc, ISO, US half-even, total-void-n). Each expert uses record evidence when it is decisive (day above 12 fixes order; one separator style that parses fixes the separator; a polarity word from the practice lexicon fixes count sense) and otherwise applies its bundle. Experts never read hints. The union of expert outputs does not cover every action: the menu actions outside the experts' images are `date (MDY,utc)`, `week SAT`, `amount (EU,half-up) (US,trunc) (EU,trunc)`, `count n-void`.

**Regimes** (per stream, set in config):

- `inherited`: every hint's true action is in some expert's image. A correct expert always exists for every record.
- `novel`: for each kind, 3 of the 6 hints are assigned an action outside the experts' images, the other 3 an expert action. Deviations may draw from the full menu. Many records have no correct expert.

**Phrasings.** Practice and test use disjoint templates (3 practice, 2 test per kind; 3 practice, 2 test header phrasings) and disjoint count-label words. The typed parser reads every template. The typed lexicon (also the experts' lexicon) knows only practice label words; new words parse as polarity `unk`. Source ids are fresh random tokens, practice and test disjoint.

**Sizes per stream:** 12 practice sources, 12 test sources, 14 practice records per source per kind (672), 8 test records per source per kind (384), 12 flip pairs per kind (48). Each hint appears on 2 practice and 2 test sources.

**Flip pairs.** Same raw body, a different hint token and fresh source id, where the two hints' actions give different valid outputs on that body. The truth of the twin is the deterministic convention applied to the same body. It is a controlled intervention on one token, not a natural record. Deviation is off for pair sources.

## Observation protocol (what the learner sees)

The practice pool is shuffled once per stream (same order for every arm). A learner chooses which **outputs** to submit; each distinct valid output submitted for a record costs one receipt. Outputs that are `None` are failures for free. Because actions are public code, a receipt on an output labels every action that yields that output. No arm sees test records, test receipts, practice truths, true actions or hint maps. Fit uses only practice receipts. Budgets B in {128, 256, 512, 1024} receipts per stream, nested prefixes of one receipt event sequence per log type:

- `gate log`: for each record, submit each distinct valid expert output (1 to 3 receipts).
- `decomposed log`: same, then if every expert output failed, submit up to 3 distinct unsubmitted valid menu outputs in random order, stopping at the first accepted.
- `full log`: for each record, submit every distinct valid menu output.
- `bandit log`: for each record, submit one uniformly random distinct valid menu output.

## Arms

Every learner is per kind. Typed features: bias, hint, parsed attributes (date: order evidence, midnight crossing under local reading, offset sign; week: bucket, weekday; amount: separators present, tail length, last digit class, parity of the digit before; count: polarity class, void zero or not, n over half the total), and hint x attribute crosses. Vocabulary is fitted on the arm's training records only. Ridge logistic, l2=1.0, 8 Newton steps. Untrained actions are never chosen. Ties go to the E0 output.

| arm | receipts used | rule |
|---|---|---|
| `rule oracle` | none | true action. Privileged ceiling. |
| `menu oracle` | none | per record, any expert whose output is accepted. Privileged ceiling of the unchanged menu. |
| `frozen E0` | none | the old default expert. |
| `best constant` | none | per kind, the single action with the best test receipt rate. Privileged ceiling for any hint-blind fixed default. |
| `gate only` | gate log | one logistic per expert on disagreement records where at least one expert is accepted; pick the output with the highest score; E0 gets +0.05. |
| `decomposed` | decomposed log | gate as above (same log) + all-fail detector (logistic on records with complete expert receipts, target: none accepted) + residual (per-action logistic on all-fail records only). At inference, when the detector exceeds 0.5 choose the best residual action whose output is not an expert output; else the gate. |
| `decomposed no residual` | decomposed log | the gate part alone. Isolates the residual. |
| `value all` | decomposed log | per-action logistic on every labelled (record, action) pair of the same log. No expert prior. |
| `direct full` | full log | the same value learner on the full-information log. |
| `direct bandit` | bandit log | the same value learner on one random receipt per record. |
| `typed table` | full log | key = (hint, all attributes) majority; unseen key gives E0. |
| `kind table` | full log | key = kind only. Domain-shortcut control. |
| `lexical full` | full log | value learner on bag of words and character 3-grams of the raw text (source id masked), no typed features. |
| `source-id table` | full log | key = source id; test ids are fresh, so it must equal E0. Shortcut control. |
| `null decomposed`, `null value all` | decomposed log built from random receipts (accept w.p. 0.3, independent of the output) | leakage control at B=512 (see amendment 5). |

## Metrics

Test receipt rate on all 384 test records per stream. Strata (exact, from the world): `e0 ok` (E0 correct), `address` (E0 wrong, some expert correct), `all fail` (no expert correct), and `informative` (menu outputs not all equal). **False change**: E0 was correct and the arm submitted a different, rejected output. Flip: both members of a pair accepted. Hint-shuffle diagnostic: rerun the test with hint codes cyclically permuted within the stream.

Inference: paired differences per stream, 10,000-resample bootstrap over streams (seed 0), 95% percentile interval, and k/n streams with a positive difference. Pooled record counts are reported but are not the unit. 32 streams per regime. No multiplicity correction: each experiment has one main comparison at one pre-declared budget; everything else is exploratory.

## Gates (a failed gate is a broken run)

1. Rule oracle accepted on every practice, test and flip record; parse round-trips on every template combination.
2. Experts and learners consume only parsed text: expert outputs are unchanged when the hidden convention of the source is replaced.
3. Split: no shared source ids, no identical record text, no shared template between practice and test.
4. Each arm's receipts at budget B is at most B and equals the log prefix length.
5. Null arms (random receipts) are not above `frozen E0`: the paired lower bound must not be above zero (see amendment 5).
6. Run provenance written: git commit, tracked-file hashes, resolved Hydra config, library versions; trial refuses a dirty tree.

## Seeds and stages

Seeds are drawn from `numpy.random.default_rng([seed_base, stream, tag])`. Smoke seed 20261218 (2 streams per regime, 2 budgets); trial seed 20261217 (32 streams per regime, run once); bank seed 20261219 (never measured). No hyperparameter or arm is tuned on smoke or trial; a change after any run is an amendment dated in the affected experiment and the run is repeated on a fresh seed.

## Scaffold limits (stated before results)

Hint-to-convention is a lookup the learner must discover, so a typed table can be strong. The 0.1 deviation caps every cue-based arm. Experts and the typed featurizer were written by the same author as the world. Text is templated, not natural language. One record is decided independently; no source-level pooling at test. Amount units (k, thousand) and currency decimals are not modelled. Flip twins are interventions, not natural records.

## Amendments before the first run (dated 2026-12-17, after the protocol commit, before any fixture, smoke or trial)

1. `typed table` uses back-off: finest key (hint + all attributes), then (kind, hint), then kind; a level is used when some valid action has at least 3 labels in the cell, else E0. The first wording (one sparse key, unseen gives E0) would have crippled the control. `kind table` and `source-id table` are single-level.
2. Week truth dates span 2021-2028 (not 2024-2026): ISO, US and Saturday weeks only differ in years whose Jan 1 is Fri, Sat or Sun, and on Sundays. Found by inspecting generated records, no arm was run.
3. Bandit log makes up to four sweeps over the pool so it can reach B=1024 (one sweep has only 672 records). Each later sweep submits an output not yet submitted for that record.
4. Development tests ran the arm code once for structural assertions (receipt count, file output, oracle accepted). Their accuracies were not read.
5. Null control redefined after the smoke run (2 streams per regime, seed 20261218). The first control permuted accept flags across an already built log. In smoke it stayed above `frozen E0` because the log structure still carries information (probes are triggered only by real all-fail records, and the set of submitted actions follows). That is a flaw of the control, not evidence of leakage. Replacement: `null decomposed` and `null value all` are built from a log whose receipts are random (accept w.p. 0.3, independent of the output), so structure and flags are both uninformative. This changes only the control and gate 5; no main arm, budget, metric or prediction changes. Smoke accuracies of the main arms were seen; no main-arm setting was changed in response.
