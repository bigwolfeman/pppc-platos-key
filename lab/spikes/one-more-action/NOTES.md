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

## Observed

On the already examined 128 hard farms full practice gave 0.74258 mean relative score, the original routine 0.60151. With only one verified random alternative per practice decision the mean was 0.73945 across 32 fixed CPU masks (0.72972–0.74980); 97.8% of the **gain**, not 97.8% accuracy. Mean difference versus full −0.00312 [−0.00822,+0.00178], task resampling after averaging masks. This is not proof of equivalence. Always replaying the runner-up gave 0.64027 (27.5% of gain), the worst rate 0.72914 (90.5%), the farthest hidden state 0.73251 (92.9%, requires all candidate vectors). On d3 random recovered 85.9% of the gain and runner-up underperformed the original routine. The rate-based controls change the exercised crop distribution and coverage as well as difficulty; no general conclusion about hard examples.

One baseline per farm and 171 alternatives are 235 schedules versus the original 953 per-option plays (846 if also merging the original 171 repeated anchors down to 64). These are counterfactual costs: the archived plays already existed. Matching anchor profits were checked. Multiple choices per farm are not a one-extra-per-task test. No additional learning from evaluation tasks. [Frozen choices](choices.json), digest `964bd14790c8ddba7c63f20b813ddcba7baba12f6454583182810dfe22e8bee8`, and [statistics](result.json). For local reproduction with original controller root use `PYTHONPATH=.:src python lab/spikes/one-more-action/check.py ROOT freeze` then `grade DIGEST` instead of `freeze` in a disposable copy.
