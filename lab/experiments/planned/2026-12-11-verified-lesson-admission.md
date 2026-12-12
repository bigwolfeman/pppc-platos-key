# Experiment: Verified lesson admission

Status: planned

Date proposed: 2026-12-11
Owner: home follow-up, diagnostic only until reviewed

## Question

Does withholding generated notes that break a previously correct practice decision reduce regressions on later work compared with always showing the parsed note?

## Hypothesis

A writer can repeat a failed attempt as if it were the verified fix. Independent practice replays with and without the candidate, including exceptions, can reveal harmful advice before use.

## Predictions

Main prediction: the admission check reduces the share of future decisions broken relative to the no-memory reader compared with showing every parsed note (paired interval below zero, resampling projects).

Other prediction: the guarded reader still fixes more future choices than it breaks relative to no memory.

If supported, compare the recoveries forgone against the cost of harm before proposing a deployment policy. If not, investigate source attribution or change the representation. An abstain-all policy cannot establish a useful learner.

## Method

```
use new projects under the source gates for scoped lesson extraction
freeze notes before reading practice scores; give each candidate four ordinary and two exceptional past probes
pair unaided with candidate at each prefix, verifying the actual selected operation
quarantine on any broken previously correct decision; if no rescue, hold for review
show an eligible candidate only after a rescue without harm; otherwise use the unaided reader
compare on different later situations with no memory, all parsed notes, raw incidents, and curated rules
report harms, rescues lost, abstentions, coverage and costs separately; bootstrap by project
```

The unit test uses a hand-constructed counterexample, not real replay data. Never estimate admission from the curated rule's practice scores; re-score the actual generated note. A nonnegative replay result is not proof of truth. The threshold is a conservative proposed action rule, not a margin of statistical significance. No run is authorized.
