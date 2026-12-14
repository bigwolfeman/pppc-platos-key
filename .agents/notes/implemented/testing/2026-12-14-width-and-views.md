# Agent Note: Preserve evidence across views

Status: implemented

## Problem

The [third phrasing study](2026-12-14-third-phrasing.md) found evidence of useful distinctions under a privileged geometric probe. The probe had labeled test anchors and knew the project grouping, so it could not establish an honest width comparison. An ensemble that changes the parent decision can also masquerade as improved fast memory.

## Decision

Use [width and views](../../../../lab/evidence_width/PROTOCOL.md) to separate changing the evidence representation from changing the native parent preference. Control for learned versus random projection, display order versus name binding, and a matched number of complete parent passes. Keep the same original parent margin and the same visible project-name projection in both primary comparisons. Normalize view vectors and undo the effect of label exchange before averaging. Keep output votes diagnostic only.

## Alternatives considered

One adapter per project bypasses the addressing question. A naive mean of swapped labels can subtract the very information the learner needs. Four independent examples change the information budget. Averaging only answer scores never tests representation transfer. A full-width win does not prove that dimensionality alone is causal; it also changes fast storage capacity.

## Consequences

Repeated transformations of one input are not independent examples. Make a claim only for the observed text views and task. This is a paid mechanism pilot with a fixed runtime ceiling; no online deployment or modification of the parent weights. It does not supersede the previous control or the need for an independent test of other modalities.
