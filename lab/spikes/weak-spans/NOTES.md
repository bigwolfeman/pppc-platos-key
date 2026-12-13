# Which decision was weak?

Engineering spike on the pinned SelfImprove-Bench Farm simulator. **Not** the benchmark agent, task distribution, a leaderboard number, or a test of recursive improvement. No inference on official holdouts. The regular Farm interface takes a whole plan at once. This diagnostic deliberately constrains the policy to isolate credit assignment, giving the evaluator an exact intervention. Use local cached frozen 0.8B CPU only. No external API calls.

```
generate difficulty 3 development tasks at seeds 41000 upward; take three cheapest crops, skip only unaffordable triples
propose one unit each near its last feasible planting day; shuffle crop order and dates with fixed development seed
score the two equal-length possible actions for each offer on the actor's exact input; choose the more likely span
send the combined plan through the original Farm simulator, collecting the profit
ask the same model to review all visible choices and that profit, without the reference plan or any counterfactuals
rank offers by whole-record review, selected-span NLL, small log-odds gap, and pre-choice state similarity to earlier mistakes
only after selection, flip one choice at a time, re-run simulation and measure profit change with all other offers fixed
```

First four development episodes calibrate a **within-model** key only; freeze for eight separate episodes, no training labels from those enter scoring. Known labels for this development key come from extra simulator interventions. Not available in ServeLearnBench; never assume online access to an examiner. If calibration has only one class, record the key unavailable. One predetermined halfway decoder layer. Rank by the difference of cosine similarities to the normalized error and nonerror centroids. This is not evidence of a cross-model rotation or a causal mechanism. For an episode with a profitable edit, count whether the top choice is beneficial and whether it is a best single edit; count false alarms/abstentions when no edit helps. Always report ties, number of episodes, relative costs, fixed last-offer and random anchors. Prettier critiques are not independent evidence. No acceptance threshold or statistical verdict.

## Interface diagnosis after noticing collapse

The little actor kept picking the same phrase, and the step-number prompt kept picking 0. Preserve that result. On the first four calibration episodes only, give the *same* model the full observable trajectory, use an unconstrained short answer rather than a forced single digit, and ask the two questions directly. Do not give it the simulator alternatives. Report whether it names a real missed opportunity; never substitute this for the original readout. Probe a free completion of the first action as a format sanity check. Not a benchmark comparison.

Repeat the unchanged free question on the remaining eight development episodes, no more than 96 generated tokens. Count only an explicit, unambiguous decision index or single crop nomination. A correct generic observation without a nominated opportunity does not localize an error. Assess claim plausibility separately. No edits to the original four-prefix test, beam search, prompt search or new cases.

## Observations · engineering only

CPU Qwen3.5-0.8B `2fc06364715b967f1860aea9cf38778875588b17`, FP32, layer 11 of 24. Four calibration scenarios then eight development scenarios, seeds 41000–41011. [Compact derived scores](diagnostic.json) exclude prompt text and external tasks. Host scored `Plant one` vs `Skip it` (two tokens each) for three independent offers. **It chose Skip it in all 36 decisions.** The constrained policy collapsed. A free completion on the first offer instead began an extended calculation. Do not promote the figures below to an efficacy result, a claim about 9B, or a benchmark score.

| Where to check first | Profitable flip /8 | Best flip /8 | Harmful if flipped /8 |
|---|---:|---:|---:|
| Entire record, forced step number or 0 | 0 | 0 | 0 (8 abstentions) |
| Highest chosen-span NLL | 5 | 1 | 3 |
| Smallest two-action mean log-probability gap | 3 | 2 | 5 |
| Pre-choice error key | 2 | 0 | 6 |
| Last offer | 2 | 0 | 6 |

There were 14 useful edits among 24; selecting uniformly gives 4.67 expected useful edits in eight episodes. All eight had room to improve, so specificity on successful episodes is unknown. No top ties. An eight-case near-random result cannot support selecting a method. No extra model was given simulator ground truth as a prompt. The exact counterfactual changed one buy/skip decision, including its deterministically scheduled plant/harvest/sale. An independent domain rule could calculate the optimal action directly here.

**Free review after the collapse (post hoc).** On the remaining eight, one reply unambiguously named one offer and seven did not. The nomination was step 3 of dev-41004. The actor skipped all three offers. The review proposed checking price volatility; the simulator has fixed prices. The parsnip would mature on day 17, after day 16, so changing its decision would *lose* 20. Planting the first offer would gain 40 and the second 15. A plausible description is not evidence of the actor's prior. Some responses were capped at 96 tokens. The development review saw all offers, decisions, the rules and final profit, not the official full-plan task or reference return. A different answer interface, including giving the model space to compute, needs a new diagnostic.

```bash
# Setup per lab/introspection/PROTOCOL.md. These commands use the cached development model only.
export PYTHONPATH="$PWD:$PWD/src:$PWD/ignored/bench/rsi" OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
python lab/spikes/weak-spans/farm_probe.py --smoke
python lab/spikes/weak-spans/farm_probe.py
python lab/spikes/weak-spans/free_review.py
python lab/spikes/weak-spans/free_review.py --later
python lab/spikes/weak-spans/verify.py  # archived scores, Python stdlib only
```
