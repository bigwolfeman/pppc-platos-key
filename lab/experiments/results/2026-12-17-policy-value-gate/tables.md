# Paired layouts

| Method | Optimal /4,608 | Total ticks | Mean excess | Old | Practiced | Novel | Reordered old | Reordered practiced | Reordered novel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `domain` | 3243 | 2,373,458 | 7.85% | 1.30% | 2.91% | 4.18% | 10.51% | 10.72% | 17.50% |
| `new` | 3062 | 2,393,099 | 9.88% | 12.24% | 2.91% | 8.11% | 14.68% | 8.28% | 13.09% |
| `old` | 2998 | 2,417,569 | 10.51% | 1.30% | 9.96% | 4.13% | 10.23% | 17.59% | 19.86% |
| `refit` | 3250 | 2,379,206 | 8.09% | 1.30% | 2.23% | 4.06% | 10.51% | 13.18% | 17.27% |
| `shuffled` | 3236 | 2,374,460 | 7.92% | 1.30% | 2.97% | 4.56% | 10.51% | 10.76% | 17.41% |
| `unchecked` | 3157 | 2,364,194 | 7.46% | 6.26% | 2.79% | 4.94% | 10.78% | 7.20% | 12.76% |
| `validation` | 3214 | 2,377,858 | 8.06% | 1.30% | 3.04% | 4.33% | 10.51% | 11.06% | 18.12% |
| `value` | 3223 | 2,371,896 | 7.61% | 1.30% | 2.79% | 3.95% | 10.51% | 9.75% | 17.37% |

Each column after mean excess is excess work in that expression/layout combination, 768 presentations. Same physical inputs throughout. Test jobs are paired; inferences resample 32 streams, not individual renderings.

## all

| Saved vs | Mean [95%], pp | Better / worse | Streams up / down |
|---|---:|---:|---:|
| `domain` | +0.24 [+0.07,+0.41] | 47 / 67 | 22 / 9 |
| `new` | +2.27 [+1.21,+3.37] | 555 / 394 | 25 / 7 |
| `old` | +2.90 [+2.26,+3.55] | 393 / 168 | 31 / 1 |
| `refit` | +0.48 [+0.04,+0.97] | 178 / 205 | 18 / 14 |
| `shuffled` | +0.31 [+0.12,+0.49] | 57 / 70 | 23 / 9 |
| `unchecked` | -0.15 [-1.00,+0.73] | 338 / 272 | 15 / 17 |
| `validation` | +0.45 [+0.19,+0.74] | 85 / 76 | 22 / 9 |
| `value` | +0.00 [+0.00,+0.00] | 0 / 0 | 0 / 0 |
