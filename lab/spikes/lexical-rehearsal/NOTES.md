# Does interleaving need a large encoder?

Exploratory comparator on the **closed** [rehearsal-transfer](../../experiments/successes/2026-12-18-rehearsal-transfer.md) set. The question is practical: is a model-free hash of the text competitive when the feedback and update rule are unchanged? A simple bag of n-grams worked well for earlier full-information tests. Do not interpret any apparent advantage as fresh confirmation. All previous Qwen outcomes are already known.

```
verify the public CSV and row hashes against the previously qualified input schedule
transform each raw text independently into a 4096-dimensional signed word and character vector, no fitted vocabulary or future statistics
reuse exactly the mapping permutation, task order, action coins, past-only centering, optimizer and one-bit contract from the main test
run once, immediately repeated, and 256-spaced policies plus controls; seal all choices before joining any archived reference outcomes
compare acceptance counts, gains/losses, streaming rewards and infrequent targets on all four strata
```

No tuning: casefold and collapse whitespace. Word unigrams and adjacent bigrams over Unicode alphanumeric words; character 3, 4 and 5 grams on the full request. In each of the two fixed 2,048-coordinate channels, hash terms with BLAKE2b (8-byte digest little endian), low 11 bits select bucket, next bit selects ± direction. Sum raw counts, normalize channels separately then unit-normalize concatenation. No IDF, no corpus lookahead. Keep the main nonzero center of prior observations and the same SGD rule. Full 32 blocks using no new data. In each arm, log one observed action per request, use all true unobserved outcomes only in the evaluator. Compare both inputs via signed block advantage and 95% block bootstrap sensitivity, no multiplicity or broader claims. Require identical row text digests to the earlier controller, no collision of exact normalized strings across roles, correct charges, exact policy-independent priors, repeatable bit records, and incremental parity at the first chunk and final boundaries. One fixed CPU session, no paid hardware. Smoke on disjoint fake data first. This control evaluates a different decision **policy**, not a matched-log causal effect of feature choice. No private inputs, no upstream text redistributed.

The lightweight online client must make its representation explicit. A hashed workspace rejects a Qwen vector and vice versa. New text is manually supplied from stdin; it does not execute work, monitor applications, use the web or send replies. No claims about protection of personal inputs; hash features can leak input content.
