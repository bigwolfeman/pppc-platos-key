# Experiment: Scoped lesson extraction

Status: planned

Date proposed: 2026-12-11
Owner: home follow-up, not funded

## Question

Can the frozen 9B turn prior verified corrections into short guidance that prevents more future mistakes than showing those same incidents directly?

## Hypothesis

Removing incident-specific details can bring out the trigger, action and exception, but the writer may overgeneralize. Force routing to isolate the writer from retrieval and retention.

## Predictions

Main prediction: on an equal mixture of later ordinary and exception decisions, a generated rule beats the raw incident under the same maximum context allowance, with a paired interval above zero over independent project streams.

Other prediction: the curated reference beats the generated rule on exception decisions.

If supported, compare automatic routing and cost of writing. If not, diagnose missing evidence, overgeneralization and failure to apply correct notes before spending on adaptation. If inconclusive, collect new independent streams, not more copies of the same corrections.

## Method

```
use the frozen pinned Qwen3.5-9B in BF16, seed zero, no other teacher
for each eligible project rule, give only the verified historical incident to the writer
extract a short scope, action and exception; on malformed output abstain and report the failure
freeze writings before seeing audit prompts; never query by gold outcome
on each later ordinary and exceptional case, compare no memory, raw, generated and curated
force the same applicable family, same actions and checker across arms; never drop failed writings
pair on decision, average within project, bootstrap whole independent projects for 95% interval
```

Use the exception-replay source gates and distinct audit items per rule. Cap each visible guidance at 192 host tokens, fail preflight on oversized inputs rather than silently truncating evidence. Count generated and read tokens separately. A reference may disclose knowledge absent from an incident; label the information gap and never call this an equal-information comparison to the curated reference. No verdict from synthetic fixtures, repeated pilot families, unqualified streams or a dry run. No training or paid inference authorized.
