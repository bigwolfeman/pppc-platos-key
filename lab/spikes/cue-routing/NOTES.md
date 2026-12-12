# Cue routing diagnostics

Post hoc only. No new model calls, statistical verdict, prompt changes or tuning. Source: [self cue](../../self_cue/PROTOCOL.md). The exact six-order pool and inconsistency policy were planned; the three-order comparison, agreement policy and copy concordance were not. Run `python lab/spikes/cue-routing/check.py` from the repo root.

```
for each request, map letters back to actions before checking disagreement
count correctness when the six base choices are unanimous
partition all 20 subsets of three orderings into balanced (each action occupies each letter once) vs other
pool canonical logits over each subset; count pairs of correct outcomes and ties
count agreement of scope estimates, then switch only on agreement in the archived score grid
compare copied states to the self cue specifically where it changes the base action
```

A three-order cycle cancels a fixed additive bias for letter A, B or C when scores are averaged in action coordinates. It cannot cancel every order effect. All subsets share their underlying tasks. Treat the fractions as diagnostics, not hundreds of independent replications. Test with a prespecified cycle on new problems before using it as a cheap proxy for the six-way pool.
