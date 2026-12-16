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
