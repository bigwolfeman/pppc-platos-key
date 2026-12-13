# How often must the latest evidence be right?

Descriptive follow-up only to [reasons across actions](../../experiments/results/2026-12-11-reasons-across-actions/summary.md). No fitting or new model calls. The original evidence and a conflicting alternative were both scored for each request. Do not generalize a break-even frequency to other applications.

```
for each neutral decision, compare the correct and conflicting audit fields separately
on each disagreement, try selecting the larger top-two logit gap (ties retain neutral)
compute the expected rescue/loss ratio for independently corrupted fields of equal cost
for changed-action transfer trials, condition diagnostics on whether the old answer is now a live alternative
for mirror trials, check performance when averaging at fixed value over all equivalent displays
```

The gap choice is a post hoc two-read comparator, not a trained or validated confidence estimator. Corruption independent of request difficulty is hypothetical. The competing action for each source is known ex post. Pooling all 24 displays is expensive and uses the same underlying tasks. These diagnostics have no role in the registered verdicts.

## Can an external writer compile the source without the answer key?

```
provide only the previous two readings, previous lookup and corrected action
invert the old lookup; admit only a unique matching source; withhold ambiguous or absent matches
persist and reload the source pointer; append it to the same earlier feedback
require byte-identical prompt to an already measured arm before reusing its score
also check a fully symbolic reader with the same pointer and the new table
```

This is intentionally narrow engineering, not an independent replication. In this grammar the two-source constraint and lookup are known, and one source always remains authoritative. The old answer and trace encode which source to use; they do not identify *why* the source matters. The pointer must not be exported to an open-ended task as a general lesson. Run from the repo with `PYTHONPATH=. python lab/spikes/evidence-trust/compile_source.py`.

## Results, descriptive only

- With neutral 122/128, correct versus competing text fields net +5 vs −86. Under *independent* corruption with equal value per fix/loss the expected net per 128 is `5p − 86(1−p)` for truth rate p. It crosses zero at 94.5%. The layer-7 full span gives `5p − 81(1−p)` crossing at 94.2%. These depend heavily on the high baseline; they are not acceptance thresholds. The conditional rate may differ exactly where a correction matters. A larger-logit-gap policy retained 4 rescues and 26 losses for text, 3 and 18 for the span. It co-opts a second forward and is exploratory, not calibrated confidence. The four-token tail never moved a decision.
- When the old action was a live but wrong alternative, old answer alone got 59/128, adding the source 84, adding the rationale too 85. When it was the distractor, the same arms got 85, 107, 104. On stable controls correct copying cannot distinguish repetition from transfer.
- For 192 fixed verified value/range/mapping combinations, just 1 was correct under all 24 displays, 1 wrong under all 24, and 190 mixed. Pooling the 24 name scores solved 137/192; repeated displays are not independent samples. Do not correct every high value.
- A structured inverse lookup recovered a unique source from each of 128 old corrections without the active bit or future input. The appended source reproduced all 384 `which` prompts exactly; **191/256 changed answers** right (+49, −2 vs earlier action). A scripted reader following that source and the new table solved 256/256 by construction. Neither establishes extraction from unstructured feedback. The next [criterion-transfer plan](../../experiments/successes/2026-12-11-authority-follows-evidence.md) changes which source satisfies the reason.
