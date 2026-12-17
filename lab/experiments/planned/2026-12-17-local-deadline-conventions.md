# Experiment: Learning deadline conventions

Status: planned

Date proposed: 2026-12-17 UTC
Owner: PPPC home · semantic transfer

## Question

Can a frozen model learn a *local*, arbitrary convention for unseen paraphrases of the work, with more than one valid action outside the inherited menu and no access to an intent label?

## Hypothesis

An existing language model may already group semantically equivalent work descriptions even when their most informative words do not match. A small learned readout can associate those groups with local operating rules. A simple token or character baseline might explain much of this; a hidden semantic key in the evaluator is not an admissible feature. The [invalid normalization study](../../spikes/normalize-invalid/NOTES.md) showed why every test case here must supply at least two distinct feasible alternatives **outside** the inherited menu.

## Predictions

Main prediction: a pointwise activation classifier predicts more accepted deadlines on held-out paraphrases than a same-feedback word and character feature classifier, paired stream interval above zero.

Other predictions: beyond-menu decisions beat an input-blind spread over the two alternatives even conditional on the correct exit signal; shuffling the correspondence between receipt and work description substantially lowers accuracy.

If supported, contrast a shared semantic representation with the same context stripped or role-reversed. If not, keep the cheaper lexical learner. If inconclusive, measure disagreement and the rate of missed semantics before increasing scale. No new score from accessing answer keys or random token IDs.

## Method

```
generate disjoint human-authored descriptions of operational intents, using several lexical families per intent
assign each simulated workspace its own balanced and counterbalanced mapping from intent to one of four business-day offsets
hold request metadata and options fixed across contrasting intents, recompute four dates using a calendar, require every result distinct
collect paid accept/reject receipts on submitted training outputs, never an explicit intent or formula label
fit pointwise policy, finite-menu gate, outside-option controls and direct lexical comparator on identical feedback
seal held-out dates before execution and count accepted deadlines on new language and fresh dates
```

**Design sketch only**: before measuring, lock an explicit corpus, a publicly auditable source split, date conventions, per-stream randomization and number of independent mapping vs language units, comparison count, typed-oracle ceiling, architecture, seeds and transfer controls. Candidate set is deliberately full; an oracle picking one of two beyond-menu choices is not a learned solution. Never call a repeated prompt a fresh independent unit just because it is rendered with a different date. Compare the stronger nonparametric nearest-match baseline, no-weight control, random-feedback negative control, and public generator without a host. Establish that no token, candidate order, task index, subject identity, ID, or date sequence reveals the answer by construction. If realistic records cannot be sourced, call the study synthetic. No spend or measured outcomes authorized by this sketch alone.

### Execution lock · 2026-12-17 UTC, independent synthetic authors

[Detailed primary and gates](../../deadline/PROTOCOL.md). Sixteen kinds of requests, 96 practice and 96 unseen requests. In each simulated workspace the local mapping is arbitrary and balanced across topics. Test new language, not new semantic categories. Reuse one public activation bank across mappings, not as independent text evidence. One paid capture if qualified. Keep each arm's within-workspace update separate and seal all choices before accessing the hidden audit policy.
