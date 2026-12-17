# Where is the new gate worth applying?

Exploratory replay on closed outcomes, after the [return gate](../../experiments/successes/2026-12-17-return-trained-switch.md) and its 16-comparison results. Fixed competency test, no extra paid calls. We know global replacement hurts a different pair of verbs. Can we distinguish the new and old domains without looking at the answers or reading the text? A style detector is not a correctness test. A low learned cost on a grammar that would favor a rule is not a deployment win.

```
load old practice activation pairs used to learn the gate (32 match and 32 violate); verify input manifests
per stream use only the 16 uniformly verified practice states (satisfy / do not match, no class ids)
form fixed simple accept/reject policies and compile a single direction where possible
freeze all acceptance bits over all 3 wording pairs before scoring; apply new gate only if accepted, else old gate
replay physical costs on the archived test jobs; report practiced, prior, transfer, equal mixture separately
```

Conditions: frozen old, unconditional replacement, distance to new centroid ≤ maximum leave-one-out training radius, nearest centroid between the two training domains, and balanced domain ridge classifier trained on all 64 old + 16 new labels for DOMAIN only. Class weights give equal total weight to old and new. Center and fit intercept, penalty .01 times mean centered squared norm, conditional score positive = new. Input density is not outcome. Control shuffled domain tags at same class totals default_rng(stream), plus shuffled expert choices by random independent half coin per test job as a no-data control. The privileged comparison uses new on practiced forms only (retains old for transfer). Analyze the uniform equal mixture of already fixed presentations; don't optimize the mixture, learn templates from test rows or alter gates on grades. No new signals about branch polarity. Terms “prior” and “practiced” denote forms of the same task available now, not old-vs-new lifetime memory. No anti-forgetting inference.
