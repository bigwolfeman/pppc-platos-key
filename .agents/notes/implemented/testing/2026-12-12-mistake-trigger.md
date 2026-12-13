# Agent Note: Detect mistakes before proposing lessons

Status: implemented

## Problem

The [earlier review gate](../../../../lab/lesson_review/admission.py) evaluates an existing proposal on labeled probes. It does not detect a new learning need or identify what evidence was available before acting. The actor can disagree with itself without either view establishing truth.

## Decision

Test a [trusted receipt monitor](../../../../lab/spikes/mistake-detector/NOTES.md) in the lab. Register a falsifiable expectation and a scope before action, then attach delayed, independently measured evidence to the same artifact. Separate failed expectations from failed goals. Use repeated confirmed misses to prioritize rehearsal and propose one conditional risk cue. Preserve successful controls and quarantine harmful alternatives.

## Alternatives considered

Surprise or disagreement alone cannot identify a correct answer. A failing suite alone cannot distinguish a regression from a pre-existing failure. Counting every rerun as an independent mistake rewards repetition. Updating weights or active rules immediately exposes future decisions to an unverified correction.

## Consequences

Evidence generation is task-specific. The trusted controller supplies typed observations, stable scopes, labels for actual interventions and pre-action features. An unobserved outcome remains unverified. The detector ranks extra checks; it never skips mandatory tests or writes into the production model. The spike uses only synthetic code and previously archived synthetic decisions.
