# Agent Note: Fail before a repeated offer passes smoke

Status: implemented

## Problem

One identical offer was the sole exception to an otherwise constant decision in both practice and calibration. Separate seeds did not separate visible prompts. The [invalid trial](../../../../lab/spikes/revision-audit/invalid/README.md) stopped correctly on the audit, but the failed validation preceded durable output of the audit choices.

## Decision

Compare actual initial offer strings across stages before loading the host. Save raw measurements before accepting or rejecting the actor. Require both choices to survive deletion of any one distinct offer. Keep the existing frozen input set quarantined; no threshold changes can turn the interrupted attempt into evidence.

## Alternatives considered

Relaxing the gate, removing the failing selector or retrying different wording on the same audit would invalidate the preregistration. New seeds alone cannot fix a small shared input space.

## Consequences

This instrument must acquire a new protocol and inputs before a future run. The [original methods](../testing/2026-12-12-evidence-revision.md) remain the reference for the stopped measurement. Test against the saved practice rows without running inference.
