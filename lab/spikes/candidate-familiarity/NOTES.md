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
