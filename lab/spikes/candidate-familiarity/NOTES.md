# Does the map depend on familiar candidate numbers?

Exploratory sensitivity analysis only. The [new study](../../experiments/successes/2026-12-16-structured-versus-latent-readouts.md) is filed and its test rewards are known. Seeing the same action may matter even if catalogs and rendered text are disjoint. No additional paid work or simulator calls. Fixed CPU algorithm before replay:

```
key each candidate by the three public action numbers only (cost, maturity, gross)
count whether new candidate rows and distinct triples appeared as candidates in translation practice
center all 17 estimates for each triple to its source-only mean prediction (no new or old reward)
for each of five stable SHA256 folds, remove paired source worlds where either candidate has that fold
repeat with the stronger exclusion of any such triple from the source catalog, not just supervised endpoints
for both exclusions fit matched-size random source-world controls (NumPy seeds 0..4)
for each new candidate use only the map corresponding to its triple, including when fitting the eight-label reader
freeze the original downstream ridge schedule, use the exact same rewards, replay archived outcomes
report scores and within-menu factual fidelity, compare all, omitted and matched-size conditions side by side
```

Also retain forms where only the learned first seven or the other ten columns are replaced by their source means at both practice and test. Use zeros plus global mean for unobserved triples. These mean controls intentionally use an explicit lookup keyed by visible action details, not a deployment proposal. The denominator of each is 512. Do not call this independent confirmation. The crop-excluded controls rely on **multiple** maps, so a single ranking can involve several calibrations. Randomly thinning to identical source sizes within each fold is an important control but does not identify all changes to the training distribution. This excludes the triple only from its translator, not the frozen parent or the downstream sparse reader. Historical outcomes are used for grading, never map fitting.

After first replay, the source had only 16 distinct action triples and two new candidates account for 611/5,850 audit rows. The mean control never chose a new triple. Further descriptive split: report results with and without those candidates on the menu. Re-score the original translator without letting it pick those two triples, keeping every other score unchanged; compare with the original and the mean. No refit, no claim of independent evidence or a recommendation to restrict exploration.

## Observations · 2026-12-16 UTC

[Recorded predictions](result.json) · [fallback sensitivity](fallback.json). `check.py OLD NEW OUT` accepts active-voice and state-map scratch roots and an unused output path. Replay replicated exactly after lint cleanup. `check_fallback.py OLD NEW OUT FALLBACK` verifies reference coverage and reports the descriptive menu partitions. No additional training labels or GPU calls. The outcome-selected spike is **not** a new registered verdict.

- 5,239/5,850 actions match one of 16 source action triples. Two more triples (coffee bean, carambola) appear only in the new evaluation as options relative to source **endpoints**; they are not necessarily absent from older catalogs or known to be new to the host.
- Learned full 0.67466, 84 best and 50 reference. Replacing **all** estimates with a crop-specific mean lookup at practice and test gives 0.71577, 196 best and 56 reference (247 better, 57 worse, 208 ties). Freeze only the first seven and keep live interactions and shared state: 0.71409, 225 best, 55 reference. Freeze only contextual fields: 0.68923, 102 best, 51 reference. The action triple lookup has an inductive advantage, unlike the primary reader it uses exact visible candidate identity at evaluation; these aren't fair replacements for the primary method.
- The lookup never picked a novel triple, while live estimates did so 135 times. Simply barring those actions from the original scores gains 0.00495 not 0.04111, helping 96 and hurting 39. Lookup still beats the filtered policy on 178 tasks and loses on 42. On 88 tasks containing neither unseen triple it improves 24 and worsens 7 vs the live reader. This does not reduce to excluding those two actions.
- Withheld as endpoints vs equally many randomly retained worlds: 0.61115 vs 0.65272 (71 wins/282 losses); crop R² within menus falls to 0.688 vs 0.923. Withheld from rendered catalogs vs random: 0.60182 vs 0.62549 (78/199). The latter retain as few as 23 complete worlds in one fold. The former retain 738–1,827. Both also change the action and resource distribution and can introduce coordinate mismatch. No claim that the host memorized names, or that a state is always harmful. This is a good reason to require a held-out action vocabulary *and* paired reversal decisions on new worlds.
