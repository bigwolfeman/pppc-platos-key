# Agent Note: Audit one-receipt learning by poisoning what a learner must not read

Status: implemented

## Problem

A learner trained from one chosen plan and one success bit per job can quietly use more: the sealed receipt table, another column, the true intent, a corpus mean that includes later rows, or the order of jobs. A bug of that kind would look like learning.

## Decision

[Spike plan and results](../../../../lab/spikes/one-pass-public/NOTES.md), code in [lab/online_date/](../../../../lab/online_date/). Learners see `(x)` then `(x, action, bit)` only; a strict provider holds the table and answers one charged bit per selected action, once per job, in order. Tests ([world](../../../../tests/unit/test_online_date_world.py), [learners and audits](../../../../tests/unit/test_online_date_learners.py), [fixtures](../../../../tests/unit/test_online_date_fixtures.py), [records](../../../../tests/unit/test_online_date_records.py)) check:

- poison replay: every unchosen cell replaced by random bits leaves actions and state bit-identical for all one-receipt rules, and **does** change the privileged learner (positive control);
- bit invariance: flipping one returned bit changes nothing before it;
- future invariance: raw rows after job t change no feature, action or state up to t;
- restart identity: save, rebuild from the file, continue, bytes equal; state size does not grow;
- static check that learner modules import no world, provider or archive code, and `update` takes `(x, a, bit)`;
- gradient check of the failure loss `-log(1 - p_a)` against finite differences, batched replicas equal independent runs;
- the published calendar and `score.receipts` are reproduced by an independent implementation;
- committed aggregates replay exactly (bootstrap, counts, charges, pins) with no archive access.

## Alternatives considered

Only reading the code for leaks: misses table access through helper arrays. Poisoning with a fixed wrong table: the replay must keep the chosen cell true, otherwise the trajectory changes for honest reasons. Running tests against the real archive: tests would need the read-only archive and could surface text; fixtures are fabricated instead.

## Consequences

Any new learner added to `lab/online_date/` must pass poison replay and bit/future invariance before its numbers count. The audits show the learner interface is closed; they do not show the feature encoder or the receipts are free of other problems. Tests were run before the measurement and committed after it, as the plan states.
