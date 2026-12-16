# Coverage before difficulty

**Exploratory replay after all three projects were measured**, not a new confirmatory study. The deterministic second-choice policy in `lab/codec_choice` observed only one non-anchor per occupied size bin; the uniform policy saw both in 12 of 13. The rival counts also differed (364 vs 174 for deterministic; 272 vs 266 uniform). Can exposure within sizes matter even at exactly the same overall frequency? Fix the frozen code, same 538 practice files, same numerical labels, same size-only representation and same held-out files. No refitting on any evaluation file. Use previously recorded sizes and complete only the missing *practice* encodings; verify every new decode, never feed the full table to any individual learner.

```
freeze the following allocation masks using only practice ids, size buckets and prior runner assignments
retain original deterministic assignment, counts, anchor and calibration
for each seed 0..63:
    shuffle the same rival choices globally without replacement
    pair shuffled positions of differing original rivals; swap one, four, sixteen and sixty-four pairs
    compare with within-bin shuffle as a no-op check because original bins have only one rival
seal all allocation masks before any missing practice executions
run missing paid-in-CPU-only practice codecs and check their decoded bytes
fit one size-only gap reader per mask on one anchor plus one assigned rival per file
freeze predictions without opening the archived score table in this process
score on previously examined CPython tests, CPython docs, Django source and docs, Go source and tests separately
report true counts, mean and range across draws, fractions beating deterministic and byte totals
```

Use NumPy default_rng(seed); first permute the full original assignment, then independently permute file positions of each rival using the same RNG and swap the first k pairs, keeping total usage fixed. Endpoints are comparisons of policies, not a zero-cost way to produce extra counterfactuals. Repetitions share files and practice targets. The range is sensitivity across allocation draws, not a confidence interval for independent training or deployment projects. The earlier measurements and costs are untouched. No GPU or network.

Implementation check: the first attempt stopped on the original-weight gate before any predictions because the independent replay omitted the writer’s division by 1,000. Restore that factor with the original masks unchanged. The missing practice sizes had not been persisted so they must be recomputed; count both passes in execution cost.

## First replay and follow-up lock

The uniform policy and the calibrated-next-rival policy are not just two ways of choosing likely winners: they differ in which actions have been observed in each context. Of 538 practice files, the deterministic assignment put bzip2 on 364 and xz on 174. No occupied size bin saw both in practice. A single exchange gives two bins both actions while keeping the counts fixed. The 64 sampled one-exchange masks all improved mean file fraction and total bytes on all six measured file groups. They were distinct but **not** independent evidence. More exchanges sometimes increased total size (Go tests). [Replay](result.json). Completing the 276 missing practice outcomes cost two passes due to the validation failure above. No test labels trained the resulting readers.

Before checking any other exchanges, enumerate the entire 364 × 174 set. This is an exact finite sensitivity calculation for one observed dataset, not a new hypothesis test. Do not tune or deploy any exchange selected on the audit values.

```
construct each pair of one bz2-assigned and one xz-assigned practice file
start with unchanged normal equations for the size-only deterministic policy
subtract both old action differences' moment contributions, then add the two reassigned ones
keep penalty fixed: squared feature difference is independent of rival for this block encoding
solve in bounded chunks; verify sampled weights' exact choices against the original 64 masks
count improved, tied and worse mean fractions and total bytes on each domain
independently check the original and selected masks via actual GapMemory.observe_batch
```

Only previously stored trial sizes, zero new corpus calls, single CPU thread. No repeated fitting on evaluation labels; they are used only for counting, after the swap rule was fixed.

## Enumeration result

[Exhaustive result](exhaustive.json): 63,215/63,336 possible one-exchange assignments improved the file-weighted mean fraction in all six file groups; 62,283 improved the total byte count in all six. On Go source the mean change over exchanges was 0.3691 percentage points saved; on CPython docs 0.2423 pp. The method agreed on every choice with the 64 earlier randomized one-exchange policies. Per-group byte totals and per-file averages are different objectives. This is a finite, retrospective calculation, not 63,336 independent tests. It starts at a specific policy that systematically omits one rival in every size range. It does not establish that a specific alternative is safe or that all real tasks are similar.

## Check in a second task before interpreting

Post hoc on the archived [Farm one-alternative comparison](../one-more-action/NOTES.md). Its previously scored cohort and the runner-up's loss to uniform are known. No new benchmark or model calls.

```
use same 171 forks, original anchor, same layer 15 and prior runner-up tie ordering
for every two different farms' training forks whose runner-up crops differ:
    swap these two crop identities if both are available in the other fork and neither is its anchor
    keep all other assignments; verify histogram exactly and never use grades to decide eligibility
fit independently using sign with tie skipping and gap/1000 with ties retained
also try 32 uniform masks (same choices as original seeds 0..31) and a coverage policy:
    process practice forks in order, choose least-tried rival for this anchor, breaking ties uniformly
    count exposure whether or not the feedback is tied; never inspect the outcome to select a rival
use the exact scaled ridge objective via Gram matrices; check direct fit, original and 32 uniform sign readers
seal test choices and then count outcome changes separately at d3 and d5
```

Report number of feasible swaps, improved/tied/worse mean returns vs runner-up, fraction of gap recovered, and distinct ordered comparisons. Changes in action counts are forbidden within the swap test but allowed for coverage-first and uniform. This is a falsification check on the proposed explanation, not a new confirmation of a known preferred method.

## Farm result and an identification limit

There were **zero feasible exchanges**. The first grade call assumed the set would be nonempty and stopped computing an empty range. It was corrected to return a count of zero and no estimate; choices were not changed (SHA256 `97f3253785837d82b65d23e31e10cf684cae1a1cfb3df2967c4852432264ae93`). Every crop has a single rate, with alphabetic tie-break. With the anchor fixed, the runner-up is the highest-ranked remaining eligible crop. For two different rivals, the lower-ranked one's farm cannot accept the higher-ranked one as a legal non-anchor replacement: otherwise it would already have selected that rival. The same reasoning rules out a nontrivial cycle conserving all counts. This means there is no direct fixed-frequency Farm test, not that it yielded a zero effect.

[Replay comparisons](farm.json) on the previously scored frozen 9B features, 171 practice decisions, same sign and numeric-gap objective definitions. All 32 archived uniform sign choices and the runner-up sign choices were reproduced. The rate runner-up covered 24 ordered anchor/rival pairs. Uniform covered 48.4 on average; least-tried rival per anchor covered 56.1. Both exploratory policies beat the runner-up in mean score in every one of the 32 draws on each difficulty and each objective. This comparison does not match rival counts or training-data difficulty.

| Cohort and loss | Runner-up | Uniform mean | Least tried mean | Least tried beat uniform, same seed |
|---|---:|---:|---:|---:|
| d3 sign | 0.78942 | 0.96181 | 0.96093 | 17/32 |
| d3 difference | 0.79121 | 0.96681 | 0.97391 | 27/32 |
| d5 sign | 0.64027 | 0.73945 | 0.73928 | 16/32 |
| d5 difference | 0.62351 | 0.74385 | 0.74598 | 23/32 |

No reliable broad advantage of least-tried over uniform is established. These are overlapping replays, not independent benchmark samples. More observed pair types need not mean higher returns. Try **avoiding systematic exclusion**, not maximizing raw variety as an end in itself. A new experiment would need to lock its candidate sets and coverage rule before scoring.

## Try a general acquisition rule, locked before applying it

Given the same action shortlist, can we choose the next verified comparison without domain labels or a coverage table? Try one fixed rule on these already exposed archives. This is a spike, not an independent verdict. Use the **direction** of a possible feature change, not its length, to avoid automatically choosing the most dissimilar action.

```
initialize inverse coverage to I
for each event, before observing feedback:
    form unit vectors q = (alternative - anchor)/norm for every eligible alternative; keep zero as zero
    select the greatest q' inverse_coverage q (tie within 1e-10: first displayed eligible option)
    count the attempted direction even if outcomes later tie; update with this q only
    inverse_coverage -= (inverse_coverage q)(inverse_coverage q)' / (1 + q' inverse_coverage q)
fit the unchanged score model with only the selected returns, not normalized inputs, then seal choices
```

The implementation may use a candidate Gram matrix as long as future rows cannot affect prior choices. Match against a direct inverse on invented features and compare prefixes. One pass in original order, no gain, initialization or seed sweep. On codecs use the 538 calibration-excluded practice events, length map only, original zlib anchor and alphabetic-by-index order of rivals. Use same 32 NumPy seeds for a uniform baseline, one mask per draw, on the completed practice table. On Farm use the same 171 events and the original 32 ordered uniform draws. Use gap labels on both and additionally the original sign feedback on Farm. Check the new reader against the mean of individual randomized readers (never an outcome-informed selection or voting ensemble). Report performance versus the original runner-up and uniform baseline separately. No new simulator, compression or GPU calls. Unlike blind random assignment, this policy needs *features for all alternatives* even though only one alternative is verified. The dense Gram computation is an offline diagnostic, not the production cost of online acquisition.

## Direction diagnostic

[Results](direction.json), fixed choice digest `a4b2eebd5356bbaf12e96d360a53502270f33415e66249eace8807f3812c9bf9`. Compared to 32 uniform draws, normalized direction coverage improved mean file-weighted size on CPython tests and both Go groups, lost on CPython docs and both Django groups. It beat always choosing the runner-up on all six. On the harder Farm tasks, mean relative score was 0.74065 vs uniform 0.73945 using preference signs, but 0.74042 vs 0.74385 on numeric gaps. On standard Farm, 0.97329 vs 0.96181 (sign), 0.96398 vs 0.96681 (gap). Neither explicit direction diversity nor least-tried selection earned a general recommendation over uniform sampling. A cheap randomly chosen eligible rival remains the comparator to beat. More expensive information acquisition is particularly questionable if you need to prefill all possible rivals before deciding which to test.

For reproduction the two controller workspaces are the original public-codec experiment and the earlier activation study. `check.py` takes the codec root then `masks`, `fit MASK_DIGEST`, `grade PRED_DIGEST`. `all_swaps.py` takes the same root. `farm.py` takes `freeze FARM_ROOT OUT` then `grade FARM_ROOT OUT SHA`. `direction.py` takes `freeze CODEC_ROOT FARM_ROOT` then `grade CODEC_ROOT FARM_ROOT SHA`. Use `PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` with the project Python and a disposable copy. `ignored/experiment-artifacts/codec-ee3980b/` retains the control files and sealed choices. Both complete outcome tables were previously inspected, not blind test sets.
