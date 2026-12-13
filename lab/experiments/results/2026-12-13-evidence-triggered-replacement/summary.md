# Evidence triggered replacement

**Not supported.** The change-aware filter lost narrowly to the simpler global unpenalized record: 1,114,923 vs 1,117,045 correct of 1,179,648, 24,550 fixed and 26,672 broken, −0.18 percentage points [−0.34, −0.01]. Across 256 fresh independent worlds, 113 improved, 142 regressed and one tied. These intervals describe those simulated worlds, not an external agent or independent individual decision trials.

## What helped and what hurt

When feedback arrives from project A, the filter mixes 1/64 uniform probability into A's stored probabilities, then asks which of three possible governing rules could explain the result. It assumes a 15% chance that the recorded bit is misleading. Other projects are not updated. On each decision the filter uses the most probable rule. The sticky variant demands odds of at least four to one against the incumbent before switching. The static comparator omits the mixing step. The global control decays signed evidence on every task without requiring a minimum margin to continue using a rule. See the [preregistered method](../../refuted/2026-12-13-evidence-triggered-replacement.md).

| Second half | Tests | Global | Static | Filter | Sticky | Filter fixed / broke vs global |
|---|---:|---:|---:|---:|---:|---:|
| Never changes | 589,824 | 577,298 | 589,824 | 584,038 | 586,474 | 10,586 / 3,846 |
| Pending change | 61,158 | 57,200 | 61,114 | 60,942 | 61,008 | 3,760 / 18 |
| Already changed | 528,666 | 482,547 | 191,996 | 469,943 | 457,078 | 10,204 / 22,808 |
| All | 1,179,648 | 1,117,045 | 842,934 | 1,114,923 | 1,104,560 | 24,550 / 26,672 |

The filter gained 6,740 stable decisions and 3,742 pending vs the global control but lost 12,604 after changes. The registered secondary contrasts favored the change model over static on already changed projects (+52.58 [51.88, 53.25] points), and the sticky model over the change filter on stable ones (+0.41 [0.35, 0.48]). The latter gain cost 12,865 correct post-change decisions vs the ordinary filter. Unpenalized local decay got 1,109,250 overall. A stable-only score would reward an agent unable to revise.

| Schedule and feedback | Global / 196,608 | Filter / 196,608 | Difference, points |
|---|---:|---:|---:|
| Calendar, clean | 187,854 | 185,491 | −1.20 |
| Calendar, independent noise | 182,032 | 182,594 | +0.29 |
| Calendar, bursts | 180,125 | 178,169 | −0.99 |
| Project, clean | 193,497 | 192,051 | −0.74 |
| Project, independent noise | 187,661 | 190,606 | +1.50 |
| Project, bursts | 185,876 | 186,012 | +0.07 |

Scores are post-block probes of every project, not arrival-weighted task outcomes. Test permutations are one-to-one, so equality of selected and true signals is exact. All arms see identical uniformly randomized logged choices. Results need not transfer to learning from one's own chosen actions, discovering project boundaries, high-stakes decisions or actual usage frequencies. No trainer learns its own update rule here.

**Reproduction.** Prediction `1103a6e`, implementation `e225832`, no GPU. [World bootstrap and all cell counts](result.json). `filters.npz` holds 128 checkpoints in the order given by `manifest.json`. Control streams matched the archived generator on two separate smoke worlds and a scalar probability-space replay checked 400 updates. Use `python -m lab.scoped_retirement.replacement mode=verify root=lab/experiments/results/2026-12-13-evidence-triggered-replacement`. [Earlier clock comparison](../2026-12-13-scoped-evidence-retirement/summary.md) used different worlds.
