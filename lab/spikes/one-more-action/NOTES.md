# One more action

Exploratory CPU diagnostic on the already measured [activation intervention study](../../farm_voice/PROTOCOL.md). Not a blind confirmation, not a new benchmark. No new inference, simulator calls or external data. Use the original layer-15 linear readout, not a depth chosen from outcomes. The starting routine is known and deterministic. We can replay the intervention data as though only the routine's move and one alternative had been scored at each of 171 practice decisions. Workable where a counterfactual can be checked, not one-feedback learning. Log actual numbers of calls and non-tied updates. The unmodified completion of one farm is the same schedule across its practice forks, so deduplicate this baseline to one observation per farm when quoting practical cost, not when counting option labels.

```
for every practice choice label the original rate-maximizing option as the anchor without looking at its profit
choose one other action before seeing grades: nearest rate runner-up, farthest rate or uniformly random other action
also select the runner-up most different from the anchor in layer-15 vector space (requires all candidate features)
for each policy use only the two exposed returns per fork; skip ties, fit same RMS-scaled ridge on strict pairs
for random, use 32 CPU draws seeds 0..31 in stream order; no best-seed selection or voting
serve the same fixed decision as the original study, no test return until all selections are sealed
report mean outcomes and paired differences versus full feedback and original routine on each difficulty
```

Use row-space dual ridge for efficiency. Require the anchor to be the exact original choice, including tie behavior. Reproduce its full public training schedule profit across each task's forks. Check exact selection against full-feedback rate scores. Count scopes where the same action keys occur with different winners separately in the main study. Describe task and random-draw variation, not inference about a population of training streams. Neither dropping ties nor simulating fewer labels is evidence of being able to observe an unchosen alternative in the real world. First two **additional** deployments to test later are a prospective two-rollout stream and an on-policy one-observation baseline. No selection among arms for the deployed branch.
