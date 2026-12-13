# Compose the writer, source decision and exact lookup

Exploratory analysis after [authority follows evidence](../../experiments/results/2026-12-11-authority-follows-evidence/summary.md). The registered writer arm supplied the incident with a compiled phrase, falling back to the incident on abstention. The registered direct-source diagnostic supplied a reviewed phrase. Neither was an end-to-end writer with a *minimal* source reader. Test that combination on the archived table only. No new inference, new data or hypothesis verdict.

```
reconstruct an index from exact source prompts and raw scores without gold labels
read only the saved writer's extraction from the old review, never the desired criterion index
if no extraction, abstain on the whole pair; do not impute a fresh score
rebuild the short report-selection question from the extraction and current facts
require byte-for-byte match with a recorded prompt, decode one of the two names
use the displayed reading of that name and the present lookup, not the answer key
after prediction, compare to gold and to the same writer with literal word intersection
try using that lexical shortcut first and requesting the direct reader only on ties
```

The simulator enumerated both policies, so either extracted attribute has a lookup. The two readings and integer mapping are structured; execution cannot be assumed exact for free text. The lexical fallback was selected retrospectively. Count calls that would be requested, not confirmed wall-clock savings. Include all abstentions in denominators. Run `PYTHONPATH=. python lab/spikes/compiled-authority/check.py` from the repository root.

## Observation · 2026-12-12

Replayed scores only. Of 128 pairs with the governing criterion supplied, direct source selection plus a table solved 123. Of the five losses, four were on pairs for which the cue writer produced a criterion. The writer returned no criterion for 16 pairs, counted as failures below. Compare with [the registered 9B test](../../experiments/results/2026-12-11-authority-follows-evidence/summary.md), which showed a long history with the written criterion and used the incident as fallback.

| Chain with learned writer | Both /128 | Individually correct /256 | Wrong | Abstained | 9B requests | Input tokens |
|---|---:|---:|---:|---:|---:|---:|
| Exact word overlap, then tool | 85 | 170 | 0 | 86 | 0 | 0 |
| Direct report selection, then tool | 108 | 220 | 4 | 32 | 224 | 20,914 |
| Word overlap first; model resolves ties, then tool | 109 | 221 | 3 | 32 | 54 | 5,188 |

On the 30 policy pairs where overlap abstained with the true criterion, the supplied-criterion model with tool solved 26; the writer plus model and tool solved 24. The writer selected correctly on 112 old records, so all accepted compact prompts matched an already measured text. The code verifies exact lookup, not new inference or generalization. The apparent 170 saved calls are conditional on a lexical heuristic that was **never wrong when it answered here**. Conditions were authored to avoid literal name copying but not adversarial use of the same words. Validate on plausible negated, distractor and paraphrase cases before routing anything automatically. A one-pair edge is not evidence that the cascade is more accurate.
