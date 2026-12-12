# Latent scope transfer · preregistered mechanism test

A new cross-binding control, **not** the real-project follow-up. The [prediction](../experiments/planned/2026-12-11-latent-scope-transfer.md) concerns Qwen3.5-9B BF16 at `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. CPU fixtures and one extra synthetic smoke family test plumbing only. No personal histories, weight changes, paid judge, W&B or second model.

## What can transfer?

Each family defines a routine policy, a specific exception and three distinct actions. Four earlier requests establish scope (two per branch) under the original binding; two new requests, one per branch, are evaluated under both the original and swapped rule. Swap only which action each branch prescribes; the condition and distractor do not change. Present all six permutations of the exact same three response choices. Prespecify the 24 families before inspecting 9B outputs. Use one fixed clause order per family, alternating across families. No model-generated scoring or sampling. The laboratory rule defines the answer; this is not a test of knowledge of any natural policy.

Use a shared English instruction and the current rule and request, then free or supervised cue and a fixed neutral suffix, all before the choices. The cued version explicitly says whether the exception applies, never which option or action is correct. Logits for the plain `Answer:` continuation restricted to ` A`, ` B`, ` C`. The hooks never read or write the answer tokens. Capture only the same four final suffix tokens; check their token IDs and that encoding the answer options does not retokenize the prefix. Pre-choice vectors for an item must be independent of the order of later options.

## One-step constrained correction

```
for each family separately, flatten the four output residuals from layer 15 into h
c0, c1 = mean practice cued h by branch; v = unit(c1-c0)
free0, free1 = mean uncued h on the same practice cases, grouped by known past branch
for current uncued h:
    projected(h,b) = h + v * dot(c_b - h, v)  # least squared movement along that constraint
    automatic b = nearest free centroid by Euclidean distance (ties ordinary)
    random = h + deterministic unit Gaussian vector per family * norm(projected(h,b_true)-h)
```

Use float32 for vector math then cast to the model's resident dtype; make one activation write during prefill. Use only original-binding historical states to estimate the direction, including on reversed tests. Fit no alpha, classifier, layer or prompt on audit cases. No score-based exclusions. The oracle branch cue is privileged; score text with the same information. Automatic uses only uncued current states plus historical labels. Do not count an oracle rescue as autonomous behavior.

## Arms, endpoints, gates

- `base` = current uncued prompt, `text` = same problem with correct scope explicitly stated. `self` = host's own states from the same uncued prefill. Require exact A/B/C replay identity on every scored batch. `projection`, `opposite`, `random`, `automatic` replace those same four states with the specified values. `cued_copy` copies the complete four cued states from the current request into the uncued pass, a privileged diagnostic. All eight arms retain the same choices. No persistent cache.
- Primary unit is a rule family. For each binding compute accuracy over both branches × six orders per family. Bootstrap 24 paired differences, 10,000 percentile draws, seed 0, 95% interval. Count correct choices out of 288 per binding and robust cases correct on all six orders out of 48. Record flips, label preferences, ties, preserved exceptions, and the gate's own accuracy on 48 requests. A rule-following intervention should not merely force a letter or a stored action. Report all controls even if a control wins. No model-selection claim from the secondary contrasts.
- Abort on incomplete or overlapping cases, ambiguous actions, non-finite states or scores, token-boundary failure, zero contrast, non-firing hook, broken identity, constant baseline letter across the grid or missing permutations. Check distinct practice, smoke, test requests. A valid geometric projection need not change any prediction; do not retune in response to a null. A small gap when baseline is near ceiling is not equivalence. Only a controlled pilot: synthetic families share a task template.
- Run smoke first. Registered run: one seed 0, 24 families, one layer, 576 prompts per arm. Single L40S, 4 CPU, 32 GiB RAM; 60-minute hard VM lifetime, maximum approved pilot ceiling $3. No retries on other hardware. The result describes this interface and task, not a latent world model or continual learning across projects.
