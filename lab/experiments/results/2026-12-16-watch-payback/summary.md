# Did the verification buy enough improvement?

[Locked design](../../refuted/2026-12-16-watch-payback.md). Measured `a37b415`, 32 independent streams of 100 practice and 1,200 held-out jobs. All 41,600 keys distinct and verified disjoint from the previous recorded smoke and trial and new smoke. The amended verifier was frozen before drawing outcomes. Original reference prior selected the cheaper alternative 8,308/8,320 times across practice and audit. Metrics are SQLite VM work in units of 10 instructions on this build. No GPU or private input. Early trial CPU-bound gate was already removed before these outcomes. Each receipt includes a comparison, and verification separately executes both schedules again. No receipt replay failures in the watcher arm. All planned checks passed.

| Policy | Improved / worse than frozen, of 38,400 | Gross saved | Rival | Replay | Net per stream [95%] | Repaid |
|---|---:|---:|---:|---:|---:|---:|
| Watcher |7,048 / 1,623|415,203|135,988|260,513|18,701 [−45,663,77,941]|19/32|
| Random verification |10,267 / 2,764|581,987|145,485|272,557|163,944 [104,388,210,425]|30/32|
| No promotion gate |9,864 / 1,878|592,455|143,857|270,500|178,098 [137,134,212,614]|31/32|
| Hand expert, no practice |9,100 / 1,869|626,441|0|0|626,441 [615,916,636,151]|32/32|

[Full accounting](payback.json) supersedes the “net” column of the [rival-only report](paired.md). The original report also contains CPU timings from a single observation per plan, not the decision criterion. After the run, the reporting code was corrected to charge `expert_cal` and `table` for the watcher's shared observations rather than zero; no scores or decisions changed, and the four reported rows matched exactly. Comparisons beyond the primary are descriptive. The ungated policy still pays for gate samples and for replay; it is a diagnostic, not a recommendation to skip validation. CPU tick wins are not wall-clock wins. Hardware, model, storage, Python, fitting and application integration costs are not included. Neither full cost nor marginal savings was inferred by multiplying a 60-job trial.

[Compressed public jobs](tasks.json.gz), [measurements](costs.json.gz), [decisions and selected receipt identifiers](result.json.gz). To replay, gzip-decompress those files into a new temporary directory, preserving `.json`, then run `python -m lab.sql_watch.payback DIRECTORY`. Independent saved-log audit re-summed chosen costs and both sides of all selected comparisons against the reported incremental rival charges; the original online ledger accumulates those charges from the actions taken at collection time. No claim to independent replication on another platform.
