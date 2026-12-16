# Priced compression choice: protocol

Sealed 2026-12-16 UTC before any real-file measurement. Experiment: [priced compression choice](../experiments/planned/2026-12-16-tool-worlds-priced-choice.md). Not an official benchmark. Public inputs only, CPU only, 1 thread, 2 GB, no network, no archive extraction to disk, no execution of corpus contents. Hydra and W&B are waived for this local study; `configs/tool_worlds.yaml` holds the parameters and receipts hold the digests.

## Actions (same six in every world)

`store`, `zlib_sized` (level 9, window sized to the file), `zlib_w9` (512 byte window), `bz2_1`, `xz_sized` (preset 6, dictionary sized to the file), `xz_4k` (dictionary 4096). One tag byte then the encoding. Every encoding is decoded twice and compared to the input digest. See [`actions.py`](actions.py).

## Resources and price (no clock)

`shipped` = encoded bytes including the tag. `memory` = peak decoder memory in KiB. For zlib and xz it is the `tracemalloc` peak of a streaming decode (the C libraries allocate through the traced raw allocator, input fed 64 bytes at a time, output 256 bytes at a time). For bzip2 the Python module is not traced, so it is the formula in the bzip2 manual, `100000 + 4 * 100000 * level` bytes, read from the stream header. Repeated decodes must give identical numbers (gate). World cost is `shipped + price * memory`, price in bytes per KiB. Reported cost is divided by `n + 1`, so `store` costs exactly 1 in every world. CPU work is **not** priced; only memory is. That is a limitation, not a claim about CPU.

Training prices `0, 0.03, 0.3, 3, 30`. Test prices `0.01, 0.1, 1, 10, 100`: all unseen, and the last lies beyond the training range. Price `0` doubles as the regression world (the old bytes-only objective); it is not in the primary statistic.

## Data and split

Archives, read as data only and checked against SHA-256: Python 3.12.8, Django 5.1.4, Go 1.23.4 sources (the same pinned files as [codec_choice](../codec_choice/corpus.py) and [codec_transfer](../codec_transfer/PROTOCOL.md)). Files of 64 B to 64 KiB. Classes are chosen by path rules in [`corpus.py`](corpus.py) that exclude every class used by earlier codec studies, and any content digest found in earlier studies' manifests is skipped (7,001 digests loaded; zero overlap with the sealed manifest). Within a family keep the smallest `sha256("tw1|" + relative path)` after content deduplication.

| Role | Family | Files | Units |
|---|---|---:|---:|
| calibrate | CPython `.c` in Modules, Objects, Python | 200 | 15 dirs |
| calibrate | CPython `.h` in Include, Modules, Objects, Python | 200 | 19 dirs |
| calibrate | Django `.html .js .css .svg` | 200 | 9 dirs |
| calibrate | Go binary-like test data (`.png .zip .tar .obj`, ...) | 150 | 10 dirs |
| test | Django `.po` gettext text | 300 | 93 languages |
| test | Django `.mo` compiled gettext (binary) | 300 | 96 languages |
| test | Go assembly `.s` | 300 | 50 dirs |
| test | Go `test/*.go` programs | 300 | 82 groups |

Test families are never calibration families and no calibration group name is a test group. Unit of independence: group (language for gettext files, directory for the rest; fixedbugs files by issue number thousand, top-level test files by two-letter stem prefix). Files from one language or app are correlated; the unit is imperfect and groups are not claimed to be independent samples of projects. Only three observed projects exist.

Smoke (disjoint families, run before the trial): CPython `Tools/*.py` and `PCbuild` project files calibrate, Go `src/**/*.txt` tests, 50 files each. Smoke checks gates only and is never combined with the trial.

## Choosers (fit on calibration outcomes only; all see the same 750 files x 6 actions)

See the pseudocode in [`policies.py`](policies.py). The fixed script controls are six constant actions, `price_only` (best single action per world, estimated from calibration at that price), `freq_table` (price-blind winner frequency by size bin) and `size_table` (per size bin, mean bytes and mean memory per action, priced at the test price: the strongest cheap equal-budget control, using exact accounting). Learned readers: `decomposed` (ridge predicts encoded fraction of each action from size and byte statistics of the first 4 KiB; memory from calibration bin means), `decomposed_size` (size columns only), `decomposed_perm` (content columns shuffled across calibration files), `gap_world` (conditional gap ridge on features x world price terms, fitted at training prices only). `oracle` is hindsight and not deployable. No serve-time encoder call is allowed.

Ridge penalty from `{0.1, 1, 10, 100}` by 5-fold whole-group calibration CV. Seed 0.

## Statistics

Per file `d = mean over the 5 test prices of (cost_control - cost_treatment) / (n + 1)`. Interval: 10,000 draws of whole groups, sorted group names, `default_rng(0)`, statistic = sum of drawn group sums / sum of drawn group counts, 2.5 and 97.5 percentiles. Strictly above zero supports the treatment; strictly below opposes; otherwise it includes zero. Also reported: wins / losses / ties over file x price pairs, priced totals per price, count of pairs where the pick equals an optimal action, verified reversals (optimal sets at price 0.01 and 100 share no action), both-correct and false-reversal counts, per-family means, a calibration-budget curve (first 50, 100, 200, 400 of the order-sorted calibration files; descriptive), the regression world.

## Gates (a failed gate is a broken run; nothing is graded then)

1. Archive hashes match; calibration and test share no digest, no group, no family, no price.
2. Every file x action encodes, decodes to the input digest, and repeats identical memory accounting.
3. `store` costs exactly 1 at every price and oracle is never worse than any policy.
4. Pick file digest in the `choose` receipt equals the file read by `grade`; test files are encoded only in `grade`.
5. At least one verified reversal file exists among the test files; otherwise the study cannot answer the question and the verdict is can't tell.
6. The report re-scores the primary and all paired means from the portable rows with an independent pure-Python loop (tolerance 1e-12).
7. Unit tests and the existing codec tests pass; `scripts/verify_template.py` is clean.

Smoke amendment rule (declared now): if the smoke test contains no verified reversal file, multiply both price grids by one power of ten (10 or 0.1, the direction that moves the extreme winners apart) in a dated amendment before the trial. No other change after smoke.

## Stop rule

One trial, no revision after grading. A follow-up is allowed only if the main verdict is not supported or can't tell, and must be a new planned file.

## Sealed manifests

Committed before any encoding: `results/2026-12-16-tool-worlds-trial/manifest.json.gz` (1,950 rows: digest, family, role, group, size, path hash; no path, no bytes), prepare digest `046dd06b83c6baacb46529e84eb21f7cc70f6849350ae77b380de5cb66248663`, and the smoke manifest, digest `6ce0b819c6fab4a2621176efecde164689bd56a86c47b0a77fcd1992478bdb35`. The prepare stage only lists and hashes members; it calls no encoder. Run order: `lab/tool_worlds/execute.sh ARCHIVES ROOT smoke`, then `trial`.

## Smoke record (before the trial)

Smoke ran on the disjoint smoke families (100 calibration, 50 test files, 7 groups): every gate passed, 46 of 50 test files were verified reversals, all six actions encoded and decoded, and no price amendment was needed. Smoke outcomes are not evidence for the question and no chooser, price or rule changed after seeing them. Receipts and the portable smoke rows are in `results/2026-12-16-tool-worlds-smoke/`.

## Follow-up (registered after the trial verdict, before any follow-up encoding)

Question and predictions: [fresh families, fresh prices](../experiments/planned/2026-12-16-tool-worlds-fresh-prices.md). Same code, same 750 calibration files (the run refuses to start if they differ from the trial's), same choosers, same statistic, same gates. Changes: new test families that no earlier study or this study's trial and smoke measured (content digests of the trial and smoke manifests are excluded in addition to the 7,001 older ones, and a test group may not hold calibration files), a different test price grid, and one extra chooser.

| Role | Family | Files | Units |
|---|---|---:|---:|
| test | Django `tests/**/*.py` | 300 | 116 dirs |
| test | CPython `Lib/**/*.decTest` | 100 | 26 prefixes |
| test | Go `src/**` golden, input, expect, sng, json, md and similar fixtures | 200 | 29 dirs |

Test prices `0.005, 0.05, 0.5, 5, 50, 500` (training prices unchanged, so every follow-up test price is unseen and 500 lies far beyond training). Extra chooser `gap_world_scaled`: `gap_world` with each regression target clipped to [-1, 1]; nothing else changes. Sealed manifest digest `5b33a56dadfaaf63564a085a197b48f5d650eaf8a03ea543fc561881af59f006` (600 test and 750 calibration rows; no paths, no bytes). Smoke is not rerun because no gate-relevant code changed besides the new chooser and price table, which unit tests cover. Run: `lab/tool_worlds/execute.sh ARCHIVES ROOT followup`.

**Interpretation note after both trials, 2026-12-16 UTC.** “Exact accounting” describes applying the explicit price to a recorded decoder-memory metric; it is not exact total process memory. Traced allocation peaks can include incidental buffers and miss untraced allocations. The bz2 number is an estimate. At decision time the table and decomposed policy use calibration-bin means, not test decoder measurements. Neither compression time nor the cost of gathering features is represented in this objective.
