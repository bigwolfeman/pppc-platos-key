# A conservative coverage check on the closed format archive

Post hoc, motivated by the cost of applying a format correction outside the eight represented styles. No new trials, costs or claims of prospectively verified error rates. Can we tell that an exact template is missing in this highly regular data? This concerns known templates, not trust/correctness of any query.

```
for each renderer build a centroid from its 32 ungraded calibration pairs of prompt vectors, after averaging label views
radius = maximum leave-one-anchor-out distance from that anchor to its other 31 members
for each new case and style find nearest center with and without coverage, Euclidean metric as in blind_bridge
accept only when distance <= that center's radius; use unadapted translated choice when not accepted
compare false accepts and missed covered cases; also show fallback to the task's explicit fixed formula
```

No fitting on any saved payoffs or changing radius after observing misses. The proxy is privileged: it knows the exact quantities. This is not a calibrated probability or a guarantee on noisy speech, mixtures or continuous language. Passing this gate still says nothing about the available expert's utility.

[Observed sensitivity](result.json): accepted 3,451/3,584 covered and 0/3,584 uncovered presentations. Covered excess went from 3.57% to 3.71% (18 fewer optimal) as the gate rejected 133 in-domain inputs. On the artificially held-out formats, abstention reverted to unadapted 11.16% instead of nearest's 21.98%. The largest covered distance ratio was 1.854, the smallest absent 2.288. The styles are fixed and differ by many tokens, making this an unusually easy open-set test. **Do not choose a cutoff in that gap retrospectively**. A near-duplicate template changing a single unit, polarity or binding is the important counterexample to test next. No proof of safety or generalization to arbitrary language. Typed proxy still dominates.
