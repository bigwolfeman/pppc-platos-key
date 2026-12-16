# One extra verified attempt on real files

Separate experiment, locked before codec outcomes. Measure **acquisition and generalization**, not forgetting. Use the same [paired numerical writer](../stream_voice/STORE.md) as the sparse intervention pilot with an entirely different representation. Neither Farm weights nor language-model embeddings are used. No GPU, hosted API, private files, archive extraction to a file system or running code from the corpus. W&B waived. One CPU stream, seed 0, up to 10 minutes after separate end-to-end invented smoke. No tuning on held-out sizes.

```
select real files from one pinned public tar archive with one content hash per file
learn default and size buckets from the first 128 calibration files only
for each later practice file, compute the candidate encodings for the assigned two-action arms only
verify exact decode; use negative encoded bytes per thousand input bytes as the return
fit separate content, size, constant and sign-inverted readouts; compare directed vs uniform rivals
export staged reader weights and exit, with a manifest recording their checksums
in a separate process choose from the three methods using only file features and frozen weights
seal those decisions externally, then execute all three and verify lossless round trips for evaluation
```

## Inputs and separation

[CPython 3.12.8 source distribution](https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tar.xz), SHA256 `c909157bb25ec114e5869124cc2a9c4a4d4c1e957ca4ff553f1edc692101154e` matched to the published [Sigstore digest](https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tar.xz.sigstore), not a cryptographic verification of its certificate. CPython license in the archive. Store hashes and numeric outcomes, not corpus text. Stream only regular members, 64 B to 1 MiB inclusive. `Lib/*.py` recursively with no `test` substring in any component after Lib for training, `Lib/test/**/*.py` including direct files as secondary evaluation, `Doc/**/*.rst` as primary evaluation. Within these roles in that order sort by SHA256 of `0|` plus relative POSIX path, and keep the first file per SHA256 of bytes across all roles. Take first 128 training files as calibration, all remaining training files as practice; no filtering by difficulty or result. Record counts. Group evaluation by section/top package below `Doc`/`Lib/test`, subdirectory when present, except `library` and direct files where grouping takes the stem before first dot (remove leading `test_` on direct test files). Prefix group by domain. Group sampling is sensitivity within a release, not inference over publishers.

## Comparator budget

`zlib` level 9, `bz2` level 9, `xz` preset 6 in that order; each payload includes one byte for the codec. Shortest wins, allow ties; lowest index breaks choice ties. Check every decode byte for byte. Length alone is the objective, report time separately, not a claim of net speed. Include all 3 real encodings on 128 shared calibration files (384 calls). `fixed`: smallest mean encoded fraction in calibration. `binned`: same within floor log2 input bytes clamped to [5,18], default global order in empty bins. All practice methods observe the same fixed global winner as anchor. `runner` observes the first non-anchor in the frozen bucket ranking. The alternative for `content`, `size`, `action` and `inverted` is drawn uniformly from the two non-anchors via `Random(int(sha256('0|rival|'+id),16)).randrange(2)`, id the input byte digest. Lock assignments before practice scoring. Deduplicate shared encodes (union of each study arm's allowed actions); never fit an arm on another rival's scores. Calibration is **not** training data for learned weights. One additional compression per practice file per policy, report total including calibration. Only one compression needed to use a frozen policy; the examiner executes all after freezing to establish counterfactuals.

## Fixed features and estimator

Block-diagonal action interactions: three disjoint copies of the same state features (identity matrix Kronecker row). Action-only has just an intercept. Size adds log2 length /10 clipped [0,2], 14 bucket indicators and fractional log2 position. Content adds first 4096 bytes: normalized entropy and symbol count, whitespace, newline, digits, lower/upper case, punctuation and high byte frequencies, adjacent repeats, fractions of unique bi/trigrams, line length mean and spread capped at 128 then scaled. No source path, group, future result or trial compression in features. Same defaults as `GapStore`: differences on the two chosen arms, including ties, FP64 ridge with trace/count penalty and target `(return_j-return_i)/1000`. No extra prior or gain. Stage one reader per arm (inverted uses negated returns) and load without moments or practice records. No automatic promotion. Store the 3 fixed codecs and the hindsight minimum as evaluation controls. A size-bin rule trained with all three choices on calibration is a strong deployable competitor.

## Reporting

Main paired savings = mean over documentation files of (bytes from size-only minus bytes from content) / uncompressed bytes. 95% percentile interval on 10,000 whole group draws with replacement, ratio of summed file-level differences to drawn count, sorted groups and NumPy default_rng(0) restarted per domain. Strictly positive supports, strictly negative contrary, overlap inconclusive. Report wins/losses/ties, actual total bytes including envelope, exact-best counts, reversals and all three encoder floors. Do not confuse a file-weighted improvement with saving total bytes. Diagnostic reversal pairs selected after grading: within each domain, match opposite unique global winners per codec pair by sorted id; overlapping pairs not independent. Require source identity, same signed records, role disjointness, checksummed readers, exact full round trips and no reward in serving. Invalid gates stop measurement. No revision on negative results.
