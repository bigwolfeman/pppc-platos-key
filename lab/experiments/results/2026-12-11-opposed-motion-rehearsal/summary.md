# Opposed motion rehearsal · fresh-world validation

256 new independent worlds. Each has two learners, 64 measured experiences and 128 later contexts. Each learner is tested on nine command interventions per context before scoring its choice. No hidden coefficients or new simulator outcomes at night. The shared condition starts the temporary reconstruction at the population mean. The personal sensitivity check starts it at the learner's biased prior. Both fit the same waking observations. These are paired conditions, not independent replications.

| Method | Shared: MSE | Goals / 65,536 | Fixed vs base | Broken vs base | Personal: MSE | Goals / 65,536 |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | .030285 | 29,130 | 0 | 0 | .030285 | 29,130 |
| Eight largest discrepancies | .018444 | 34,128 | 10,795 | 5,797 | .018051 | 34,536 |
| Four largest twice | .019812 | 33,173 | 9,956 | 5,913 | .019365 | 33,583 |
| Four largest + four random | .007755 | 41,804 | 13,974 | 1,300 | .008144 | 41,498 |
| Eight random | .008178 | 41,690 | 13,059 | 499 | .008714 | 41,198 |
| Four random + opposites | .007688 | 42,187 | 13,396 | 339 | .008245 | 41,641 |
| Four largest + opposites | .006631 | 43,251 | 15,363 | 1,242 | .007073 | 42,805 |
| Direct fit on all 64 observations | .000422 | 50,781 | 21,678 | 27 | .000422 | 50,781 |
| Temporary reconstruction itself | .000191 | 51,018 | 21,958 | 70 | .000260 | 50,957 |
| True simulator planner | 0 | 51,200 | — | — | 0 | 51,200 |

**Primary comparison:** opposed minus top-eight MSE −.011813 [−.012676, −.010966] over 256 whole worlds. 64.05% lower MSE; not a 64% improvement in task success. The action difference is +9,123/65,536 or +13.92 percentage points. With the same pairing applied to randomly chosen scenes, targeting adds 1,064 successes and breaks more previous successes. MSE difference vs uniform opposed −.001057 [−.001672, −.000463]. With personal reconstruction, opposed minus top-eight −.010978 [−.011742, −.010224].

**Exploratory heterogeneity.** With the main reconstruction, targeted vs random reflection: for a movement bias 12,635 vs 13,779 hits out of 21,760, for an incoming-motion bias 16,112 vs 15,786 out of 22,528, and for an interaction bias 14,504 vs 12,622 out of 21,248. Never report these subgroups as preregistered. This test is deliberately smooth with known coordinates, strong identifiable mistakes, and reliable intermediate observations. It does not establish that motion reversal is generally optimal, that introspection is necessary, or that these effects hold for a language model.

Reproduce in a fresh checkout of the `git` in `result.json` with `OPENBLAS_NUM_THREADS=1 python -m lab.reflective_replay.opposed mode=registered`. The default invocation uses a separate three-world smoke. Each arm in `rows.jsonl` contains MSE, correct choices, gains and losses. Use only 256 independent units per comparison, not the 1,024 learner-condition rows.
