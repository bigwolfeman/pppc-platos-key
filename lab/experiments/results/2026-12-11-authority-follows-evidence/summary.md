# Authority follows evidence · transfer under reassignment

**Supported.** Adding the reviewed criterion to the old incident and selected source solved **37/128** switch/stay pairs, versus **8/128** for the same history plus an irrelevant detail. **29 pairs gained, zero lost**, +22.66 percentage points [14.84, 31.25]. Of 64 scenario families, 22 improved and 42 tied. The positive effect does not make this the best reader: removing the history and retaining only the criterion solved 96/128, and asking just for the source then executing its lookup solved 123/128. The latter two are prespecified diagnostics, not the primary test.

## What changed

32 software and 32 everyday situations. One report used to have both candidate properties. Either criterion was consistent with the previous answer. We then moved exactly one property to another report. One edit requires switching sources, the other retaining the old source. Both cases use the same current numbers, table and presentation order. Exchange the priority and their correct answers reverse. Each scenario thus supplies two policy pairs and four individual decisions. The reader never sees its partner. The main contrast supplies extra information intentionally; it is not a test of explanation style. The archive detail matches word count, not exact tokens. The opposite arm reuses the other policy's exact prompt.

Example from `software/approval_wait`: Oak originally tested beta releases on Jenkins; Lake did neither. In the new situation Oak tests beta on CircleCI and Lake tests stable on Jenkins. The right source depends on whether the policy requires Jenkins (Lake) or beta (Oak). In the paired edit the two properties move the other way. With the complete two-clause review the reader chose the previous destination West in all four cells. With just the criterion, it chose West, North, North, West, all four correct. This example is illustrative, not an independent test.

## Results

All counts below are for the semantic wording. Switch and stay columns each count correct **actions** out of 128. Both requires both actions right for that policy; both policies requires all four actions right for that scenario. Tokens count the 256 logical requests per arm without credit for shared prompts. The direct probe has two candidate names and no numeric lookup in the prompt; its action is obtained by deterministic execution of that choice.

| Record or interface | Switch | Stay | Both / 128 | Both policies / 64 | Ties / 256 | Input tokens |
|---|---:|---:|---:|---:|---:|---:|
| Past answer | 57 | 71 | 11 | 0 | 10 | 33,252 |
| Past incident and answer | 45 | 83 | 7 | 0 | 4 | 48,356 |
| Incident + old source | 44 | 84 | 8 | 0 | 4 | 49,892 |
| Same + archive detail | 44 | 84 | 8 | 0 | 0 | 51,432 |
| Same history + reviewed criterion | 60 | 104 | 37 | 10 | 5 | 51,482 |
| Opposite criterion | 24 | 68 | 1 | 0 | 5 | 51,482 |
| Learned criterion + history, incident fallback | 60 | 101 | 34 | 9 | 7 | 51,098 |
| Original two-clause review + history | 52 | 100 | 28 | 6 | 8 | 54,836 |
| Reviewed criterion alone | 114 | 110 | 96 | 40 | 1 | 33,306 |
| Reviewed criterion + history + false suggestion | 54 | 97 | 25 | 7 | 2 | 53,274 |
| Verified current source, execute via model | 121 | 116 | 109 | 51 | 3 | 33,252 |
| Reviewed criterion, select source, execute in code | 126 | 125 | 123 | 59 | 0 | 23,834 |

- **Secondary predictions:** learned criterion with history vs incident alone 34 vs 7 (+27/−0, +21.09 points [13.28, 28.91]); supplied criterion vs opposite 37 vs 1 (+36/−0, +28.13 [19.53, 37.50]). The latter is a counterfactual reversal, not independent replication. The writer extracted 112/128 criteria and abstained 16 times (14/16 distinct cue pairs covered). The test did not condition on extraction success. See the [CPU audit](../../../authority/CPU.md) and [frozen inputs](prior/registered.json).
- **History vs compact:** removing the old trace while keeping the criterion fixed improved 66 pairs and harmed seven (+46.09 points [33.59, 57.81]). Omitting the old trace changes context and length. This does not identify which token or mechanism caused the difference. The history arm still took the stale source in 68/128 switch cases, compared with 14 for compact. Under the same history, conflicting unverified advice cost 13 pairs and restored one (−9.38 [−15.63, −3.91]).
- **Decomposed decision:** direct source selection plus exact lookup vs compact model routing gained 30 and lost three (+21.09 points [11.72, 31.25]). This changes choice count, instructions, and where the lookup runs, not just reasoning depth. On 30 pairs where the locked word matcher tied, direct solved 26, compact 16, reviewed criterion with incident seven, and unrelated detail two. On the other 98 the counts were 97, 80, 30 and six. These are descriptive slices, mostly everyday tasks in the tied set; not proof that all lexical shortcuts are gone. A program with the structured ground-truth condition dictionary solves all 128 by construction.
- **Literal diagnostic:** presence flags plus reversed report and property order, not an independent cohort. Joint successes /128: answer 11, incident 5, pointer 4, archive 6, criterion 41, opposite 0, writer 36, full 33, compact 88, conflict 32, verified current source 119, direct 126. Criterion vs archive +27.34 [18.75, 35.94]. [All metrics](registered/result.json) include switch/stay counts, stale actions, false switches, ties, tokens, and all locked intervals.

No model was trained as memory. Each stateless native-chat request used an externally supplied note or the control instead. The small writer learned cue polarity from 96 development reviews; it did not infer user intent from a single ambiguous action. The synthetic language, two-report restriction, supplied current evidence, deterministic lookup and 16 shared cue frames limit generalization. This is not independent user-project retention, automatic goal discovery or weight learning.

## Reproduction and runtime

[Prediction](../../successes/2026-12-11-authority-follows-evidence.md) at `646a777`, [protocol](../../../authority/PROTOCOL.md) at `dec4246` with operational details at `142115f`, [writer](../../../authority/writer.py) and [checker](../../../authority/world.py) `142115f`, sealed inputs and measurement `33e744c84db75e58434c01035f72102eafb4fa39`. Original protocol link refers to the prediction's path at registration. [Manifest](registered/manifest.json), [all rows](registered/rows.jsonl), [smoke](smoke/result.json), [prior and prompt hashes](prior/audit.json), [GPU samples](gpu.csv). Frozen Qwen/Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, BF16, seed 0, thinking disabled. Greedy first maximum in canonical name order including ties. Paired 95% percentile intervals resample sorted whole scenario families 10,000 times, seed 0. Nominal intervals, not simultaneous. No reruns, sampling, W&B or private data.

The sealed old memory was copied from the CPU checkout and returned byte-identical. Exact native chat and token checks, disjoint practice, 256 practice and 4,096 unique registered prompt caches verified off-machine. Independent paired retally and bootstrap confirmed primary and secondary results. Registered: 512 repeated requests, 6,144 logical slots, 670,932 unique input tokens, 100.90 seconds of scoring, 18.97 GB peak torch allocation. L40S utilization 96.1% over 51 registered scoring samples; 43.6% over 124 logged samples including setup and download. One L40S, 277.827 seconds running to deletion (0.0772 GPU-hours), ~$0.181 at $2.340064/h, not an invoice. No VM left. Full local cache archive `ignored/experiment-artifacts/authority-33e744c/results.tgz` SHA-256 `ffc3f7a65cd31efe641d9ca08b094489cf7b5556425e3f4fd499083edafb9738`.

```bash
# From the project root, with the Python environment active; no model or GPU needed.
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
D=lab/experiments/results/2026-12-11-authority-follows-evidence
python -m lab.authority.run mode=verify root="$PWD/$D"
python lab/spikes/authority-lexical/check.py "$D/prior"
```
