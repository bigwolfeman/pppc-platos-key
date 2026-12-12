# Invariant decision audit · changing a display vs changing the world

**Can't tell.** Balanced and unbalanced each solved **14/192** matched pairs at identical cost. Three gains, three losses, eleven joint successes and 175 joint misses. Difference **0.00 percentage points**, paired family bootstrap 95% **[−2.60, +2.60]**. This is neither evidence for a gain nor a formal equivalence test. The primary prediction was locked before scoring. No control, transformation or later exploration changes it.

The reader saw a Python expression, an input, three disjoint numeric ranges and a separate destination for each. Each pair changed the input so a different destination was required. The two members were **not shown together**. Responses were restricted to three next-token candidates, not sampled. All displays were mapped to the same destination coordinates. B is a seeded three-cycle; U shares its initial order and uses two swaps. Each used exactly 127,188 input tokens. A sixth order was withheld from both and scored separately after their checkpoints.

| Reader | Correct / 384 | Both right / 192 | Changed action / 192 | Input tokens |
|---|---:|---:|---:|---:|
| Initial letter only | 147 | 10 | 24 | 42,396 |
| Balanced B | 153 | 14 | 35 | 127,188 |
| Unbalanced U | 152 | 14 | 36 | 127,188 |
| Direct destination, no letters or option list | 149 | 14 | 32 | 37,788 |
| B only for low first-pass margin | 153 | 14 | 35 | 126,960 |

B fixed 13 individual calls and broke 12 vs U (+0.26 points [−2.08, +2.60]). B vs initial fixed 29 and broke 23. Direct naming fixed 50 and broke 48 vs initial; it changes the prompt as well as the readout. The old median gap of 1.0 triggered extra reads on **383/384** requests (1,150 reads vs 1,152 for always B). Not a useful savings here. Exact top ties were retained: initial 50/384 (first displayed wins), B 13/384, U 16/384 (first canonical wins). This BF16 choice can influence small effects.

## What moved the answer?

- On integers B changed action on only 5/96 pairs (both right 2/96 vs U 1/96). On strings B changed on 30/96 (both right 12/96 vs U 13/96). **157/192** original pairs got the same action twice despite requiring a change.
- **Held display H:** errors on 95/151 requests where the three B decisions disagreed vs 140/233 unanimous (62.9% vs 60.1%; +2.83 points; binary AUROC 0.514). No H mistake reached 90% restricted softmax confidence. A secondary whole-family bootstrap for the error-rate gap, recomputing both denominators on each draw, spans −5.22 to +10.80 points. The small positive observed gap is a weak warning at best; a different presentation of the same task is not a new independent problem.
- Across B and its three wording variants, 213/384 kept the same action throughout; only 86/384 were right throughout. Thus 127 remained consistently wrong. This four-way intersection is descriptive.

| B with one irrelevant change | Same as B / 384 | Correct / 384 | Both / 192 | Fixed / broken vs B | Pair gain in points [95%] |
|---|---:|---:|---:|---:|---:|
| Rename destinations | 315 | 139 | 8 | 18 / 32 | −3.13 [−6.77, +0.52] |
| Reverse clause order | 229 | 155 | 18 | 59 / 57 | +2.08 [−2.08, +6.77] |
| Switch narrator | 313 | 147 | 10 | 21 / 27 | −2.08 [−5.73, +1.56] |

These are deliberately difficult **immediate** decisions. The smoke was a plumbing gate only: even its easy disjoint practice cases got just 4/12 right under B. A model given native chat, intermediate work or a Python interpreter might do much better. No interpreter was provided to the reader; the checker would solve these tasks directly. This is a poor setting for claiming coding ability. It is useful for exposing the difference between stability and correct sensitivity. Repetitive strings, related arithmetic and shared templates limit the independence of the 64 authored families.

## Reproduction and cost shared with portable position correction

[Protocol](../../../invariance/PROTOCOL.md) at precommit `c22cc09`, [implementation](../../../invariance/run.py) and frozen prior at `862cc6128402a5b6eb31479711cca0a95db2b62f`. [Manifest](manifest.json), [all scores](rows.jsonl), [metrics](result.json), [smoke](smoke/result.json), [GPU samples](gpu.csv). Per-phase JSON files seal the raw prompt-score mappings. Frozen Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16, seed 0, batch 8. Intervals resample 64 whole functions 10,000 times with seed 0. No label tuning, gradients, W&B, private data, additional seed or second GPU. No statistical pooling of repeated presentations as independent tasks.

From the repo root with the environment active:

```bash
python -m lab.invariance.run  # offline inventory
python -c 'from pathlib import Path; from lab.invariance.run import verify; p=Path("lab/experiments/results/2026-12-11-invariant-decision-audit"); verify(p/"smoke"); verify(p)'
# New GPU data only after budget approval, in a clean checkout of the measurement commit:
# python -m lab.invariance.run mode=smoke && python -m lab.invariance.run mode=registered
```

CPU gate 430 tests + 18 subtests. All scored label boundaries verified with pinned tokenizer; no truncation (main maximum 130 tokens vs 512 cap). Real smoke 192 prompts, then 6,144 registered on 384 requests (674,880 tokens). Verified all 6,336 cache checksums against the exported rows, both summaries reconstructed exactly off-machine; independent canonical tally matched. SHA-256 of local `ignored/experiment-artifacts/invariance-862cc61/results.tgz`: `eb040b04f4a9ae0c46e485f1a7e27ef690dcbe543fa38d287f9ec57525ac0330`.

One L40S 282.399 s running to deleted (0.0784 GPU-hours, ~$0.184 at $2.340064/h, not an invoice). Registered scoring 92.77 s, ~7,275 prompt tokens/s, peak torch allocation 18.31 GB. Mean GPU utilization 96.4% across 46 two-second samples from 04:11:44 through 04:13:14 UTC on Dec 12, 2026; 37.4% across 125 logged samples including download/loading, not the entire rental. No remaining VM. Cost shared, **not** incurred twice.
