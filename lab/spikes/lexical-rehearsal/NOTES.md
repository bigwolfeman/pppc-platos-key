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

## Results · exploratory, not a separate confirmation

At `9c03c53` the synthetic smoke passed and 32 full assignment blocks finished. The [independent audit](compare.py) reconstructed all 32 held forecast files, all chosen bits and reported counts, verified the shared first-chunk decisions of once vs spaced within each encoder, and checked identical frequency and fixed control outcomes across encoders. No new oracle calls during replay. The comparison uses 3,080 held rows and 1,232 practice rows reused for 128 local worlds per stratum; uncertainty is over 32 paired blocks, conditional on the texts. No adjustment for multiple looks. See [counts](result.json) and [Qwen minus lexical](comparison.json).

| Final spaced, held out /394,240 | Qwen | Hash | Gap pp [95%] |
|---|---:|---:|---:|
| Nearly balanced clean | 225,491 | 228,299 | −0.71 [−1.34, −0.11] |
| Nearly balanced noisy | 202,180 | 202,433 | −0.06 [−0.77, 0.64] |
| Skewed clean | 229,936 | 227,481 | +0.62 [−0.18, 1.36] |
| Skewed noisy | 205,222 | 202,644 | +0.65 [−0.22, 1.52] |

During balanced clean practice Qwen led 69,829 vs 68,781/157,696. In the final comparison Qwen alone got 70,794 right; lexical alone got 73,602 right. That is **room** for complementary information, not an implementable gate. The lexical schedule improved from 218,637 once to 228,299 spaced (+2.45 pp [2.12,2.78]); eight immediate reached 222,118. Unlike Qwen, immediate repetition helped here. The learned prior still got 256,000 on skew. Do not assume expensive activations win on short, formulaic language or that repeating a correction is intrinsically harmful.

Run `PYTHONPATH=. python lab/spikes/lexical-rehearsal/compare.py` for a NumPy-only archive audit. To regenerate inputs from the [pinned public source](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) (Casanueva et al., 2020; CC BY 4.0; transformed into signed hash features and simulated choices), use the full project environment, a clean checkout and fresh output paths:

```sh
export PYTHONPATH="$PWD:$PWD/src" OPENBLAS_NUM_THREADS=1
ROOT=$(mktemp -d); export FEATURE_STORE="$ROOT/features"
python -m lab.rehearsal_transfer.lexical_control /path/to/banking_data "$FEATURE_STORE"
# Compare feature hashes with ready.json in this folder before running.
bash lab/spikes/lexical-rehearsal/execute.sh "$ROOT" smoke
bash lab/spikes/lexical-rehearsal/execute.sh "$ROOT" trial
```
