# Agent Note: Normalize record study

Status: implemented

## Problem

Earlier studies used controlled SQL. We needed an executable language task where an old expert can be right and another expert must be selected, and where fresh situations have no inherited branch that wins, so that "which component to update" (address, action-value residual, or everything) can be tested with receipts and equal observation budgets.

## Decision

Synthetic CPU task in `lab/normalize/`: records from sources whose hidden per-kind conventions (date order and clock, week system, amount separator and rounding, count versus complement and void) are fixed by an invented hint code plus 10% deviation. Actions are standard-library parsers; the receipt is a digest check of one submitted output. Three evidence-aware old experts; inherited and novel regimes; fresh source ids and disjoint phrasings at test; stream is the inference unit. Protocol, arms, gates and amendments: [lab/normalize/PROTOCOL.md](../../../../lab/normalize/PROTOCOL.md). Results: [address learning](../../../../lab/experiments/refuted/2026-12-17-normalize-address-learning.md), [residual beyond menu](../../../../lab/experiments/successes/2026-12-17-normalize-residual-beyond-menu.md), [decomposed versus value-all](../../../../lab/experiments/successes/2026-12-17-normalize-decomposed-vs-value-all.md). A text-only prompt bank for a later frozen-model study sits in `lab/normalize/bank/` with its key apart in `lab/normalize/bank_key/`.

## Alternatives considered

- Real locale codes: rejected, a model's world knowledge would stand in for learning. Invented hints are used.
- Letting the learner see counterfactual outcomes free: rejected, every submitted output costs one receipt; invalid parses are free.
- A permuted-flag null control: tried in smoke, it leaked log structure; replaced by random receipts (amendment 5). The replacement still failed its gate in one cell (see the third experiment).

## Consequences

- With equal receipts, address-only, direct value models and a hint back-off table are within about 1 to 2 points of each other when an expert always exists; the residual gives +8 points over the gate in the novel regime but direct value models and the table remain 2 to 4 points higher at B=1024.
- Confining writes cuts false changes (3.3 points novel) and loses receipts (2.5 points) against value-all.
- The world is a hint lookup with noise, so tables are strong; experts, featurizer and world share an author; text is templated. Findings are about this scaffold, not about open-ended record cleaning.
- Reproduce: `python -m lab.normalize.run --config-name normalize_trial out=<new dir>`; tests `tests/unit/test_normalize*.py`.
