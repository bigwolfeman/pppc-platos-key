# When familiarity misses a reversal

[Predictions](../../successes/2026-12-16-nearby-semantic-changes.md) · [design](../../../near_scope/PROTOCOL.md) · [all arms](tables.md) · [results](result.json) · [paired predictions](scores.npz) · [actual ticks](cost.npz). 512 fresh families, 286 strict reversals, 223 stable and three tied. Each uses the same two physical workloads under six renderings. Plan cost is SQLite VM work, not CPU speed. Index construction included. Repeated descriptions are not independent outcomes. Here “unsupported” means the format was not in the original nine-template library. Exact, unambiguous matches are constructed with integer percentages and row counts divisible by 100.

| Variant | Accepted /512 | Optimal using previous nearest reader /512 | Mean excess |
|---|---:|---:|---:|
| match |418|471|0.68%|
| satisfy |77|402|2.58%|
| violate |190|235|24.08%|
| different syntax, same excluded percentage |0|286|8.39%|
| do not match |397|273|15.00%|
| match with complementary number |412|460|0.91%|

The corresponding median distance/radius was 0.819, 1.128, 1.028, 9.662, 0.901, 0.813. Rejection can thus be more common for a harmless substitution than for the meaning reversal. On admitted near strict reversals the increase over standard mean excess was 45.20 pp [35.87,55.54]. This is conditional and involves two true states. The unchanged typed plan proxy with a simple explicit verb parser chose the cheaper plan on every task; it remains the rational choice for this specific grammar. The main 95% interval resamples families conditional on frozen weights and templates; a second resampling by 32 whole reader blocks gave [32.42,41.80] pp. No variation across natural users, language tasks, model seeds or anchor draws established.

## Joint replay

Companions: [polarity](../2026-12-17-polarity-bridge/summary.md), [addressing](../2026-12-17-activation-addressing/summary.md). Registered `298a172`, measured `75c4121`; automatic branching registered `b706878`, measured `2b95fe5` before trial capture or outcome access. [Both seals](both.sha), [receipts](receipts/), [case descriptors](tasks.json), [frozen state and gate diagnostics](gate.npz). Primary `lab.near_scope.method.grade` takes cost bank `observations[:,:,:2]`, `accepted` and scores. Python NumPy, no GPU for score replay. SQLite 3.45.1; independent execution reproduced 2,048 plan costs, builds and answers; independent centroid distances exactly reproduced all admissions. Pseudoinverse on the augmented calibration matrix reproduced both alignment choices (max score discrepancy <6.2e−13). Both CPU measurement drivers ran in separate pinned checkouts. A separate smoke preceded full measurement. Primary task names `standard, benign, near, far, explicit, number` are in that order throughout. Prior reader and gate inputs are the captured SQLite fit and previous format study practice tensor, checked against SHA256.

## Resources

[Ledger](resource.json) · [capture](capture-seal.json). One frozen Qwen3.5-9B on an L40S, no training or paid retry. 384 prompts twice on smoke; 6,528 trial prefills (789,298 real tokens), 110.81 s main extraction and 17.28 GiB peak allocation. Mean 91.75% GPU on 63 active samples; 48.84% across 127 trace samples including setup, not full wall time. 290.608 seconds running at $2.340064/hour, ~$0.189 total shared across all three predictions, archive verified and VM deleted. Local archive `ignored/experiment-artifacts/near-75c4121` includes `results.tar`, `trial`, `smoke` and independent audit script. For full offline replay restore tensors under `gpujob/`, and set `SOURCE_WEIGHTS` to original query trial/fit and `KNOWN_BANK` to the old format capture/practice.pt. No public release of model tensors or user data.
