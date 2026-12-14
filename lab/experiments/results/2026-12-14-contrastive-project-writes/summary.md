# Contrastive project writes · joint archive

**No measurable lift on the original branch.** On 32 fresh two-project streams, the layer-23 linear branch solved **0/64** all-four conflict groups under both ordinary and contrastive training. Swapping the labels also got 0. The paired 95% bootstrap interval [0, 0] is degenerate: no stream had a nonzero difference. This is a floor effect, not proof of equivalence. Ordinary and contrastive practice objectives fell from 1.1023 to 0.5765 and 0.5463 to 0.3872 respectively (different objectives). Group success remained absent.

## How to read the counts

The same evidence is presented to two projects with different conventions. Then the evidence changes so each must reverse its decision. Only four correct answers count as a complete conflict group. A project-only or evidence-only shortcut cannot pass. There are two groups per stream, one with familiar wording in new contexts, one with new wording of the same properties. “Both projects” counts the two correct choices on one evidence state and “singles” the individual answers. “Agree” requires the two projects to do the same thing. “Unrelated” uses a new explicit instruction with the same prompt shape. They are guardrails, not a broad test of unrelated abilities. All labels are independently checked synthetic outcomes, not human feedback.

| Reader | All four / 64 | Same wording / 32 | Paraphrase / 32 | Both projects / 128 | Singles / 256 | Agree / 128 | Unrelated / 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen host | 0 | 0 | 0 | 1 | 126 | 124 | 128 |
| Linear · ordinary | 0 | 0 | 0 | 3 | 126 | 128 | 128 |
| Linear · contrastive | 0 | 0 | 0 | 1 | 123 | 128 | 128 |
| Linear · shuffled | 0 | 0 | 0 | 2 | 126 | 128 | 128 |
| Cold · ordinary | 9 | 9 | 0 | 41 | 161 | 122 | 125 |
| Cold · contrastive | 5 | 5 | 0 | 33 | 153 | 125 | 128 |
| Warmed · ordinary | 16 | 16 | 0 | 56 | 178 | 122 | 128 |
| Warmed · contrastive | 10 | 10 | 0 | 49 | 173 | 127 | 128 |
| Warmed · shuffled | 1 | 0 | 1 | 7 | 91 | 126 | 128 |
| Verified rule | 18 | 11 | 7 | 59 | 187 | 128 | 128 |

### Paired contrasts

| First minus second | Quartets fixed / broken | Difference (points) | 95% interval | Families up / tied / down |
|---|---:|---:|---:|---:|
| Linear · contrastive − Linear · ordinary | 0 / 0 | +0.00 | [0.00, 0.00] | 0 / 32 / 0 |
| Warmed · contrastive − Cold · contrastive | 5 / 0 | +7.81 | [1.56, 14.06] | 5 / 27 / 0 |
| Cold · contrastive − Cold · ordinary | 1 / 5 | -6.25 | [-14.06, 0.00] | 1 / 26 / 5 |
| Linear · contrastive − Linear · shuffled | 0 / 0 | +0.00 | [0.00, 0.00] | 0 / 32 / 0 |
| Warmed · ordinary − Cold · ordinary | 7 / 0 | +10.94 | [4.69, 18.75] | 7 / 25 / 0 |
| Warmed · contrastive − Warmed · ordinary | 0 / 6 | -9.38 | [-17.19, -3.12] | 0 / 26 / 6 |
| Warmed · contrastive − Warmed · shuffled | 10 / 1 | +14.06 | [6.25, 21.88] | 9 / 23 / 0 |

### Costs of changing behavior

| Reader | Practice / 384 | Agreement fixes / losses | Unrelated fixes / losses | Opposite shifts / 128 | Common share of squared changes |
|---|---:|---:|---:|---:|---:|
| Frozen host | 249 | 0 / 0 | 0 / 0 | — | — |
| Linear · ordinary | 258 | 4 / 0 | 0 / 0 | 2 | 99.62% |
| Linear · contrastive | 254 | 4 / 0 | 0 / 0 | 5 | 98.32% |
| Linear · shuffled | 254 | 4 / 0 | 0 / 0 | 3 | 97.95% |
| Cold · ordinary | 363 | 3 / 5 | 0 / 3 | 83 | 24.17% |
| Cold · contrastive | 322 | 4 / 3 | 0 / 0 | 88 | 18.27% |
| Warmed · ordinary | 379 | 3 / 5 | 0 / 0 | 88 | 25.45% |
| Warmed · contrastive | 331 | 4 / 1 | 0 / 0 | 105 | 3.92% |
| Warmed · shuffled | 179 | 4 / 2 | 0 / 0 | 103 | 4.18% |

Ordinary means paired binary cross entropy. Contrastive rewards a project-relative score difference on conflicts and uses ordinary loss on agreement. Shuffled means contrastive training with project association exchanged. Each arm starts with fresh fast weights per family and one matrix across both projects; all learn from 12 verified practice decisions per family, including successes. The linear reader writes to a frozen intermediate MLP's output path. The separate structured bridge pools the project name and two option bodies, then steers the input to the output head along a fixed two-token direction. It receives more structural knowledge and acts at a different site. Comparing it with the linear reader does **not** identify the effect of warming. Compare like with like. The verified criterion is supplied only to the text reference. No project selector or old prompt goes into the neural reader.

The linear branch's common squared-movement share fell by 1.30 percentage points [−2.11, −0.70] under contrastive writing vs ordinary. The two projects moved in opposite directions on just 5/128 conflict twins instead of 2/128. For the warmed bridge those counts were 105 vs 88. **The shuffled warmed bridge also moved oppositely on 103/128.** Opposite movement is not evidence of correct learning. The conditions do not share a loss scale or number of plastic parameters across architectures.

## Integrity and cost

- Preregistration `1b655cf`, code `11bd493f586c2356c88fde5e991eddd203e415f2`, [method](../../../binding/PROTOCOL.md), [tokenizer and input hashes](../../../binding/lock.json). One pinned Qwen3.5-9B, BF16, seed 0. The four smoke streams are disjoint. Note competence 19/32 vs 16/32 always-first; this passes the gate but is not a near-oracle interface. All smoke losses required by the protocol decreased. The smoke and warm-up fast states were discarded. The meta optimizer checkpoint resumed midway. Each subsequent phase started in a new interpreter and checked the previous externally exported seal. The writer and reader produced identical full-vocabulary diagnostic hashes; repeat-native scores matched. Frozen parent weights hash `9678f43119766dc0f06705c306b56cd3bbed856bbac54514a582d5ec2c23fff0` before and after each phase. No held-out answers sent to the VM. Source-level separation, not a security boundary.
- Full [results](result.json), [scored rows](rows.json), [warm curve](warm/curve.json), [fast losses](write/fast_loss.json), [neural scores](read/rows.json), [text comparison](reference/reference.json). The two primary estimates are separate paired whole-family comparisons, not independent replications or an omnibus test. The stored contrast uses correct groups per family (0–2); multiply by 50 to express percentage points.
- Local replay: `python -m lab.binding.run mode=verify root=lab/experiments/results/2026-12-14-contrastive-project-writes` from the repo root with the project environment. All JSON stage outputs and their checksums are retained. Full tensor archive `ignored/experiment-artifacts/binding-11bd493/results.tar` (SHA256 `84abbdd39ded57067714b75ae425609f6fb126e4b11ed42dd5a39a700a8c88ed`) verified locally. Extract to an empty directory and use the `binding` child to check checkpoint files as well. Independent reconstruction matched counts, per-family intervals, stage seals and checkpoint hashes.
- One L40S, 1,127.267 connected seconds, about $0.733 at $2.340064/hour; no repeat. VM confirmed deleted. Stage compute: smoke 83.0 s, warm 15.5 s, write 525.5 s, clean reader 86.5 s, explicit-rule control 15.8 s. Peak allocation 30.25 GiB. [GPU trace](gpu.csv): estimated 97.9% over 362 two-second compute samples (stage start file times + setup and measurement durations), 72.0% across all 506 trace samples, excluding most export time. No paid API, deployment or parent modification.
