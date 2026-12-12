# Agent Note: Separate reference history from the test stream

Status: implemented

## Problem

The [paired drift spike](../../../../lab/spikes/paired-drift/NOTES.md) used a leave-two-out reference whose label distribution was coupled to the test labels by construction. It cannot show independent transfer. A forced contrast also erases correct stability.

## Decision

Use [independent streams](../../../../lab/local_reference/PROTOCOL.md) with replacement. The history stage compiles a versioned mean score triple for each rule and interface and exits. A separate process requires its externally recorded checksum before drawing the future stream. Retain the complete audit data separately. Test matched probes where the action must either stay or change, and isolate checked computation from raw and native-chat ranking. This extends the [earlier calibration controls](2026-12-11-position-calibration.md), not the original measurement package.

## Alternatives considered

Stratified leave-out estimates can tell the reader about future priors. Class-balanced references use labels and cannot test an unlabeled learner. Fitting a scale or selecting questions after inspection would compromise the primary test. A separate checker and AST validation cover authored operations without executing generated text.

## Consequences

Sampling with replacement permits chance duplicates and naturally skewed histories; report them rather than dropping inconvenient examples. Four examples can encode a real convention, a nuisance bias or noise. An effect at a three-name readout does not justify storing permanent weight changes. Every measured artifact remains tied to its model and renderer.
