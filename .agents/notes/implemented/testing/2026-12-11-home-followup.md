# Agent Note: Verify practice before audit

Status: implemented

## Problem

The [first pilot](../../../../lab/decision_replay/PILOT.md) supplied rules and valued them on ordinary decisions. It cannot establish whether a writer extracts useful guidance from past corrections or whether mixed practice helps. Those comparisons need independent data and must not inherit the first pilot's templates as confirmation.

## Decision

Implement the [two comparisons](../../../../lab/home_followup/PROTOCOL.md) in a separate lab directory. Reuse the pinned, frozen host loader and three-label reader. The input inspector only validates structure; the checked-in approved-cohort set is empty. Never treat manifest assertions as licensing or independence proof. The development command uses synthetic cases and the small CPU model, with no inferential intervals. Save sanitized writer decisions before the audit, then verify results from cached notes, token counts and prompt scores. Offline verification detects accidental mixing, not forged provenance.

## Alternatives considered

Reusing the old templates would measure sensitivity on a known pilot. Sampling thousands of prompts from one repo would not increase the independent project count. Training a sidecar now would conflate ability to extract a rule with ability to use it. A model judge could mistake a fluent summary for a useful correction. Use externally checked choices and keep both harm and benefit visible.

## Consequences

No real-data collection until a distinct reviewed change. Exact option accuracy is not end-to-end patch quality. Abort on a broken writer backend. Count an invalid answer as abstention, keep the case, and compare its unaided choice. Writer formatting can reject nonsense but does not check whether a plausible instruction follows from the correction. Review it before any use outside this laboratory.

The development smoke showed that even a formatting example can supply the wrong action. The small model can also copy placeholders verbatim. Describe each line directly without giving any example values. Reject placeholder output, repeated fields and abstention markers inside any field. A missing or malformed note must not silently remove a decision from the denominator.

A well-formed candidate can still invert an exception. [Admission checks](../../../../lab/lesson_review/admission.py) compare the exact candidate and no advice on the same prior decisions, bind them to the candidate and scope with a digest, and reject audit IDs. They do not substitute behavior with curated advice or discard net-positive regressions. No candidate goes live. The regression fixture preserves the generated dial-setting error but explicitly simulates its consequences. The separate CPU command exercises actual candidate reads.

Count A/B/C positions with and without the supplied rule on practice decisions. A constant label across both controls blocks note admission. The Workshop interface uses the native chat template and unprefixed letter tokens because the completion form collapsed on this small model. The separate registered comparisons retain their predeclared interface and stop before audit on collapse. See [position control](../../../../lab/home_followup/PROTOCOL.md#position-collapse-control).
