# Can a latent correction follow a rule reversal?

**Result: the text cue worked. The four-token activation edit did not show a reliable benefit.** On reversed rules a single prediction changed, and the same change occurred when steering in the opposite direction or using a random vector. This is a one-layer, pre-choice test on one frozen Qwen3.5-9B, not a verdict on all latent learning.

## Task

We gave the model a default and an exception. It saw both possible actions in the rule, a request and three response options. For each family, two historical examples per branch supplied the difference in activations when the host was explicitly told which branch applied. At test time the request was new and the two actions swapped roles. The model received the current rule each time; it did not carry chat history or weights across questions. The only cross-case input in the projection was the historical direction and its two target coordinates. The automatic variant inferred the branch from the current unassisted state and historical unassisted centroids.

The edit changed one coordinate in a flattened 4 × 4,096 residual at layer 15, **before the options appeared**. The primary arm knew the true branch, not which letter would represent the action. The text control received the same privileged scope information in words, replacing `Check the condition.` with `Apply the default.` or `Apply the exception.` at the same token length. Neither intervention simulates a deployment that discovers new rules on its own.

Each binding has 24 families × 2 branches × 6 option orders = 288 presentations of **48 distinct requests**. The same requests appear under both bindings. Resample the 24 whole families, not individual prompts.

| Intervention | Original correct / 288 | Reversed correct / 288 | Reversed default / 144 | Reversed exception / 144 | Reversed correct in all orders / 48 |
|---|---:|---:|---:|---:|---:|
| No intervention | 255 | 203 | 98 | 105 | 14 |
| Self replay | 255 | 203 | 98 | 105 | 14 |
| Correct projection | 254 | 204 | 98 | 106 | 14 |
| Opposite projection | 255 | 204 | 98 | 106 | 14 |
| Size-matched random shift | 255 | 204 | 98 | 106 | 14 |
| Automatic projection | 254 | 204 | 98 | 106 | 14 |
| Full four-state copy from cued pass | 254 | 204 | 99 | 105 | 14 |
| **Explicit scope in text** | **285** | **270** | **127** | **143** | **37** |

## Paired comparisons

- **Registered prediction: can't tell.** Correct projection minus base after reversal: 1 fixed, 0 lost, +0.35 percentage points [0.00, +1.04]. The interval touches zero. Correct minus opposite: 0.00 points [0.00, 0.00]. Automatic minus base: +0.35 [0.00, +1.04]. Nothing supports crediting the semantic direction. On the original rule projection broke one, fixed none.
- Text minus base after reversal: **67 fixed, 0 lost**, +23.26 points [+17.36, +29.17]. Nineteen families improved, five tied. Under original rules: 30 fixed, 0 lost, +10.42 points [+5.21, +15.97]. Text and projection are not equivalent computations: text changes the whole downstream causal path including lower-layer states and caches; the edit touches four positions at one layer.
- Projection changed one or more of the three logits on 118/288 reversed presentations. Its one winning flip changed the highest two scores from 16.875 vs 17.0 to **16.875 vs 16.875**. First-maximum scoring awarded A. Opposite and random made the same flip. With neither arm tied, zero choices changed under projection. Text still had 61 gains and no losses excluding tied pairs. Tie exclusions are exploratory, not the registered scoring rule.
- The automatic scope estimate was correct for 37/48 original and 36/48 reversed requests. It was identical across all six orderings of every request. This is evidence of a readable signal in the selected states, not of a reliable way to write it back. The median projection displacement was 5.3% of the free-state L2 norm on reversed requests; the same-item cued copy moved 17.5% and still changed just one decision.
- **Sampling:** no token draws. On reversed cases the unassisted model chose the right label 203/288 times by greedy argmax. A hypothetical single draw at temperature 1 restricted to A/B/C would give 158.9 correct in expectation, not an observed sample. Thirty-three of 48 unassisted requests produced different semantic actions as option order varied. Label order and sampling are distinct effects.

## What to test next

Compare automatic scope **in text** with automatic projection, using the identical inferred bit. The oracle text arm was right on 203 of the 216 reversed presentations where the gate correctly identified the branch. We do not know the response to an incorrect cue on the other 72, so this is not a measured automatic-text gain. Use a separate held-out test. Before any persistent change, vary the location of the write and test the token carrying the actual cue and the downstream attention/recurrent pathway, not just a later suffix.

## Verification and resources

Source `b67f037275f15269bf2d60f1aa32a38e4b8caee9`; seed 0; frozen host BF16 revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Full vocabulary identity, one-write hooks, order-independent pre-choice states, complete-grid checks and isolated smoke passed. There were 24 smoke rows and 576 registered wide rows, eight arms each. No private data, training, W&B, judge or donor. `manifest.json`, `result.json`, `rows.jsonl`, smoke outputs and `gpu.csv` are attached to this record. SHA-256 of the complete local archive in `ignored/experiment-artifacts/scope-b67f037/results.tgz`: `9d9eefc7ce751b9c67dd60021b036435d3a49257cf1246e5f4182045e53f4cd1`.

The exact on-device rerender passed. On the CPU verifier one descriptive softmax mean differed by 1.11 × 10⁻¹⁶. All raw hashes, counts, effects and intervals matched exactly. From the repo root run `python -m scripts.verify_scope_result lab/experiments/results/2026-12-11-latent-scope-transfer`. The portable check allows absolute error at most 2 × 10⁻¹⁵ on three floating probability diagnostics only, never on a verdict or row. No scores were altered.

One L40S, 4 vCPU, 32 GiB RAM. Running to ended 260.352 s or 0.0723 GPU-hours, approximately **$0.17** at $2.340064/h (rate estimate, not invoice). Measured scoring 81.07 s and peak allocated 18.23 GB. GPU samples averaged 98.3% during the central scoring window (03:14:53–03:16:13 UTC on 2026-12-12) and 37.9% across 115 samples including the cold download. Results copied, hash checked, VM deleted and empty VM list confirmed.
