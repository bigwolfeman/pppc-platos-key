# Computing the consequences of inferred facts

[Prediction](../../refuted/2026-12-16-compute-the-interactions.md) · [Protocol](../../../state_math/PROTOCOL.md) · [Shared schedules, outcomes and dollars](../2026-12-16-structured-versus-latent-readouts/summary.md) · [Scores](result.json) · [Choices](choices.json.gz) · [Reconstructed state](resources.json).

Locked `b3df093` during GPU setup, before the new trial capture or scores. Measured `21f00fa`; same 32 streams as the direct test, no new plays or additional GPU calls. `lab/state_math/execute.sh` uses original pinned checkout `32a783b` for the direct comparison. The same checks were run on an isolated CPU fixture, real smoke and new data. All three repeated control rankings agreed on all 512 cases. Jointly sealed before grading. Counts and intervals have the same meanings as the main trial. `common` and `pointwise` use only the visible crop triples and estimated resources with the same eligibility constraints; `exact_action` uses known crop attributes plus ten directly inferred coordinates.

| Reader | Mean relative score | Mean profit | Best /512 | At reference /512 |
|---|---:|---:|---:|---:|
| `parsed` | 0.69607 | 2441.14 | 204 | 49 |
| `common_direct` | 0.69511 | 2435.73 | 210 | 48 |
| `exact_action` | 0.69504 | 2435.91 | 211 | 47 |
| `common` | 0.69409 | 2430.64 | 195 | 48 |
| `pointwise` | 0.69401 | 2429.68 | 195 | 47 |
| `identity` | 0.68704 | 2405.21 | 189 | 45 |
| `legal_floor` | 0.68376 | 2392.25 | 181 | 46 |

| Difference | Mean [95% paired interval] | Better / worse / tied | Streams up / down |
|---|---:|---:|---:|
| `common-common_direct` | -0.00102 [-0.00792, +0.00609] | 20 / 29 / 463 | 5 / 10 |
| `common-exact_action` | -0.00095 [-0.00861, +0.00657] | 20 / 32 / 460 | 6 / 9 |
| `common-identity` | +0.00705 [-0.00197, +0.01673] | 37 / 23 / 452 | 12 / 5 |
| `common-legal_floor` | +0.01033 [+0.00228, +0.01954] | 49 / 15 / 448 | 16 / 3 |
| `common-parsed` | -0.00198 [-0.00833, +0.00452] | 14 / 23 / 475 | 8 / 7 |
| `common-pointwise` | +0.00008 [-0.00301, +0.00327] | 9 / 14 / 489 | 6 / 6 |

Common reconstruction after projection: exact remaining time 87/512 (MAE 2.03 days), cash 3/512 (403.26), free plots 0/512 (7.77), pending proceeds 401/512 (55.02). A policy score near the exact parser does not demonstrate accurate state recovery. Common minus the legal-bound-only control improved 49 and worsened 15 with 448 ties; this secondary contrast is not evidence that an LM should replace a direct parser. The shared result does not isolate the effect of known action attributes from situation-dependent feasibility. For a replay, pass decompressed choices, primary rows, [resources](resources.json) and the original public resource arrays to `lab.state_math.run.summarize`. No independent replication implied.
