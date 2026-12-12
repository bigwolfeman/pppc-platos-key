# Second home prototype: experimental boundaries

This code implements [exception-aware replay](../experiments/planned/2026-12-11-exception-aware-replay.md) and [scoped lesson extraction](../experiments/planned/2026-12-11-scoped-lesson-extraction.md). The earlier pilot is exploratory evidence only. Never promote its rules or variants as new independent data.

```
qualify timestamped, rights-cleared public streams; lock identity and checker hashes
replay on ordinary vs mixed past cases; freeze equal-sized banks; test both with perfect addressing
independently distill only verified incident text; compare to raw and curated with addressing fixed
count gained and broken decisions by scope and condition; resample whole independent projects
```

Implementation and engineering tests only until explicit sample-size, provenance, budget and checker review. Each stream has at least three rules, divisible by three, and each rule has four ordinary plus two exception practice cases, then one audit case of each kind. Rule evidence predates all its practice. All practice outcomes must be available before any audit, never train on audit feedback. Trusted external adjudication supplies the unique verified action; model output is data, never code. A smoke is not a verdict.

## Analysis and stopping contract

For both comparisons estimate the mean **within-project accuracy change**, with one vote per independent project regardless of its number of decisions. Average ordinary and exception cases equally; each verified family has one audit case of each type. Count raw paired gains and losses as diagnostics; never pool prompt rows across arms as trials. Use a paired 95% percentile bootstrap over project effects, 10,000 draws, seed 0. An interval crossing zero is inconclusive, not equivalence. Never compute an inferential interval for the engineering fixture.

Replay: spend four paired probes per rule per policy. Mixed shares the earliest two ordinary probes and adds the two exception probes; ordinary uses all four ordinary. Surprise uses verified-action NLL among the same three options without a note on the four ordinary probes. Candidate policy costs are accounted as if run separately, even though identical prompts share one score. Use descending priority then latest available rule then stable ID; report ties. In each bank, a missing rule means no context, not the nearest irrelevant note. Every arm sees the same fresh task prefix and options. A fixed seed controls option order independently of the verified action.

Writer: force the family and use only a historical incident to produce a note. Freeze generated notes before scoring audit decisions. Compare raw vs generated at the same 192-token cap, plus no memory and curated controls. Count input and generated tokens, parse status, actual visible lengths and abstentions; do not filter out poor extractions. A generated note over budget counts as abstention. An oversized raw or curated input invalidates the stream before any generation. Never execute suggestions. This is an extraction test, not a fine-tune.

## Planning sensitivity, not a power claim

The first pilot has only one dependent pair of projects and cannot estimate between-project variability. For a transparent planning exercise, suppose a paired project effect has SD s. For a two-sided 5% test at 80% nominal power against change d, the normal approximation needs ceil(((1.96 + 0.842) s / d)^2) independent projects. This is not a guarantee for discrete outcomes or bootstrap coverage.

| Hypothetical SD | Detect 10 percentage points | Detect 5 percentage points |
|---|---:|---:|
| 0.10 | 8 | 32 |
| 0.15 | 18 | 71 |
| 0.20 | 32 | 126 |

Provisional planning case: 32 separate projects for a 10-point effect if s=0.20, at least three rules per project. That is 96 historical rules and 768 distinct decision episodes before adding any replication. The effect is a planning target, **not** a verdict threshold. A real proposal must justify its independent unit, dependence among forks and shared maintainers, detectable effect and cost using separate development data before locking n. If an adequate stream is unavailable, report feasibility only; never substitute repetitions, a synthetic benchmark, or a smaller paid study without a new design.

## Writer development boundary

The CPU fixture exposed parseable but empty advice (a trigger repeated as the action or an abstention inside a field). A concrete format demonstration also leaked unrelated advice into an extracted note. A placeholder template was also copied. Give instructions for each field in prose after the incident; do not supply sample values. Reject nested abstentions, duplicate fields and unfilled bracket placeholders. These are development checks, not evidence of accuracy. The comparison uses a 96-token greedy generation limit, the host's chat template with thinking disabled, and a NONE action to abstain. Only validly parsed guidance is passed on. This definition locks the treatment before any qualifying data: do not optimize the prompt on an audit set. As a separate review before deployment, check whether every proposed action and exception follows from a correction; well-formed output is not a truth guarantee.

## Position-collapse control

On the Workshop CPU smoke the plain completion interface chose the same label with and without the supplied correction throughout practice. Development-only scoring uses the host's native thinking-disabled chat boundary and **bare** A/B/C continuation tokens instead. Check that each full prompt plus its label tokenizes as the prefix plus precisely that token. This was chosen on practice examples to exercise the pipeline; it is not a model comparison. Registered BF16 studies retain the plain, space-prefixed labels from the original pilot. Never pick the interface by audit accuracy. Abort a real study before audit if predictions are constant across all practice pairs despite varied targets. A nonconstant model is not necessarily correct. Report the control histograms and review position sensitivity before approval.
