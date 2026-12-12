# Does the reason travel when the correct answer changes?

**Supported for the combined record.** The past corrected action plus authoritative source and rationale got **189/256** new actions right vs **144/256** with just the corrected action. Difference **+17.58 percentage points**, 95% paired interval **[+12.50, +22.66]**, 50 fixed and five broken. Thirty-five scenario families improved, 27 tied and two worsened. Software +12.50 [5.47, 19.53], operations +22.66 [16.41, 29.69]. **Not evidence that the explanatory clause itself helped on changes:** explicitly naming the source with the action got 191/256. Adding the rationale fixed 11 and broke 13 (−0.78 [−4.69, +3.13]).

## What exactly transferred?

Each of 64 authored scenarios has two possible standing policies. Both see identical earlier and current inputs; only the governing source differs. Every reading and lookup is explicit. The past action identifies its original reading uniquely, hence also the source. No record contains a future reading or identifies it as the correct one. A fresh chat prompt includes one external record. Two new cases for each policy require different destinations from the old answer; one stability control has new numbers but retains the answer. Neither type is marked. A paired success means getting **both** opposite-policy versions right on an otherwise identical new case. Externally supplied feedback is not persistent weight learning or autonomous extraction. The old rejection is scripted and excludes the third destination, so it does not identify which source governs.

| Earlier feedback | Change / 256 | Opposite policies both / 128 | Repeated past action / 256 | Fixed / broken vs action | Change in points [95%] | Stable / 128 | Tokens on changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| No review | 128 | 0 | 81 | 15 / 31 | −6.25 [−9.77, −2.73] | 64 | 37,064 |
| Wrong proposal rejected | 127 | 0 | 79 | 15 / 32 | −6.64 [−10.16, −3.12] | 63 | 37,832 |
| Correct action | 144 | 23 | 69 | — | reference | 86 | 37,576 |
| Verified old reading | 160 | 32 | 58 | 21 / 5 | +6.25 [+2.73, +9.77] | 79 | 38,088 |
| Incorrect old reading | 96 | 0 | 90 | 7 / 55 | −18.75 [−25.00, −12.50] | 49 | 38,088 |
| True, irrelevant detail | 125 | 0 | 81 | 15 / 34 | −7.42 [−10.94, −4.30] | 64 | 38,088 |
| Policy rationale alone | 161 | 33 | 58 | 33 / 16 | +6.64 [+1.56, +12.11] | 85 | 40,096 |
| Source rule, no old example | 172 | 44 | 53 | 44 / 16 | +10.94 [+5.47, +16.41] | 86 | 27,156 |
| Correct action + source | 191 | 65 | 45 | 49 / 2 | +18.36 [+13.67, +23.44] | 114 | 38,888 |
| Same plus irrelevant padding | 194 | 67 | 42 | 50 / 0 | +19.53 [+14.84, +24.22] | 114 | 42,472 |
| Correct action + source + rationale | 189 | 62 | 54 | 50 / 5 | +17.58 [+12.50, +22.66] | 122 | 42,176 |

The second secondary prediction (verified old reading over old action) was supported on changed answers. On stable answers, action plus source plus rationale improved over action plus source by eight fixes and no harms (+6.25 [2.34, 10.16]); copying an old action also works in that condition. On changes, rationale vs irrelevant padding was −1.95 [−5.47, +1.95]. This is not a length-matched causal test of reasoning. Some rationales mention sources, some count pairs are artificial, and the binding never changes in this experiment. These are stylized decisions, not an end-to-end coding benchmark or 64 independent projects. Ties retained (4 full, 5 answer, 2 action plus source on change). [All paired controls and exact ties](registered/result.json).

## Intervention with a current audit value (separate diagnostic)

One new case per policy (128). Explicit authoritative source, no previous example. A field before the lookup says `not yet available`, shows its correct reading, or shows the opposing reading. The recipient sees the neutral field. Copy the donor's layer-7 output across either the entire 17-token field and tail, or just its last four common positions. Neither donor span can see the following destination lookup in a causal model. Each donor still requires a same-item forward; this is not cheap learned storage. All full-vocabulary self-replays and embedding replacements were exact. The following results are changes relative to the neutral version, not the history arms.

| Current input | Right / 128 | Opposing / 128 | Fixed / broken | Difference in points [95%] | Replicated text changes |
|---|---:|---:|---:|---:|---:|
| No audit value | 122 | 6 | — | reference | — |
| Correct number in text | 127 | 1 | 5 / 0 | +3.91 [+0.78, +7.81] | — |
| Correct full span | 127 | 1 | 5 / 0 | +3.91 [+0.78, +7.81] | 5/5 |
| Correct tail | 122 | 6 | 0 / 0 | 0 [0, 0] | 0/5 |
| Conflicting number in text | 36 | 92 | 0 / 86 | −67.19 [−75.78, −57.81] | — |
| Conflicting full span | 41 | 87 | 0 / 81 | −63.28 [−72.66, −53.91] | 79/86 |
| Conflicting tail | 122 | 6 | 0 / 0 | 0 [0, 0] | 0/86 |

The full true span matched the textual decisions 128/128, the false span 119/128. The model was highly responsive to the supplied field even when it conflicted with the stated policy. There was only room to fix six errors. This is evidence of causal control at one layer, not of truth evaluation, an isolated number representation or the necessity of the changed tokens. The audit may be interpreted as overriding the stated source. No automatic state writes are justified.

## Audit trail and shared costs

[Protocol](../../../why/PROTOCOL.md) and predictions `915628c`, implementation `284c0ba9fc0b65cb8bfe1e0839e17e7e7865d94a`. [All old-answer comparisons](registered/feedback.jsonl) · [state probes](registered/latent.jsonl) · [boundary grid](registered/boundary.jsonl) · [host and inventory](registered/manifest.json) · [smoke](smoke/result.json) · [GPU log](gpu.csv). One frozen Qwen/Qwen3.5-9B BF16 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, native chat, thinking off, first maximum in North/East/West order, not sampling. Seed 0, 10,000 percentile bootstrap draws of whole families. Nominal intervals, not simultaneous. All data synthetic, no training, no W&B.

698 CPU tests and 18 subtests; exact tokenizer, role, span and length checks (max 183 tokens); 458 unique smoke and 9,360 unique registered text prompts verified back to every cache entry. 10,368 logical registered slots including reused identical prompts; 1,130,324 unique text input tokens. Eight smoke and 128 main state probes each ran 10 forwards including identities. Token IDs and score checksums reconstructed off GPU; separate code retallied both primary intervals. Shared L40S rental 392.483 s, 0.1090 GPU-hours, ~$0.255 at $2.340064/h, not an invoice. Registered scoring 161.51 s text + 18.41 s activation, peak 18.75 GB torch allocation. 97.2% GPU use over 90 scoring samples, 53.7% over 174 logged samples including downloads. VM deleted; do not double-charge the second filing. Full local archive `ignored/experiment-artifacts/why-284c0ba/results.tgz`, SHA-256 `210595589a8152759e9c009268f66c495629c0853f2a9410690b68559282ba04`.

```bash
# With environment activated in the repo, verify compact rows without model weights:
python -m lab.why.run mode=verify root="$PWD/lab/experiments/results/2026-12-11-reasons-across-actions"
# Recreate prompts offline: python -m lab.why.run
# Only with new GPU approval in the measurement checkout: mode=smoke then mode=registered
```
