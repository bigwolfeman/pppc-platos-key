# Experiment: Lexical binding control

Status: refuted

Date proposed: 2026-12-14
Owner: PPPC home · offline challenge on the same paired pilot

## Question

On reworded conflicts, is the warmed neural correction more useful than adding a bag-of-words correction to the same native Qwen decision margins?

## Hypothesis

A structured reader can exploit repeated terms without understanding what they mean. Qwen's internal features may support paraphrases where token matching fails. The simpler [zero-prior exploratory control](../../spikes/word-binding/NOTES.md) succeeded at familiar phrasing and struggled with rewording, but it threw away the host's prior.

## Predictions

Main prediction: on the reworded conflict group of each family, the warmed contrastive correction plus the native margin solves more complete quartets than the lexical contrastive correction plus the same native margin, with a positive paired family interval.

Other prediction: the difference is larger for reworded than repeated properties.

If supported, require transfer to new styles and arbitrary answer tokens on independent streams. If not, prefer the cheaper explicit term representation for this narrow test. If inconclusive, increase independently sampled families, not vocabulary overlap on these cases.

## Method

```
run offline on the exact held-back study outputs, with no new parent calls
for each project family fit one two-column real weight matrix from zero on the same 12 practice choices
use exact project identity as orthogonal column keys; use lower-case word counts for option bodies
normalize East minus North count vector; unknown query words count in the norm, have zero weight
train additive scalar correction to the frozen native margin by the same contrastive objective
compare on unseen inputs using native margin plus each FP32 correction, before BF16 rounding
require all four conflict decisions correct; also report actual BF16 bridge, agreement and unrelated controls
```

Added while the registered write process was running. At specification time the four-stream smoke, training-only warm loss and zero-prior word results were known; the registered test reader and reference had not been run. Not a new independent replication or a replacement for either locked primary. No weights tuned from held-out decisions. Use [the paired study](../../binding/PROTOCOL.md) cohort, split, targets, losses, seed, eight gradient steps at learning rate 16 and answer convention. Use exact literal name equality (not a supplied rule map) and two independent orthogonal unit keys rather than the centered single signed key of the zero-prior baseline, to allow same-answer predictions. The two methods differ in representation and auxiliary training, not just optimization. No external annotations or data at inference. Frozen native practice and test logits are used as features, not gold. The bridge score here is its logged ideal increment plus the native BF16 margin, distinct from main study's actual frozen-head score. Paired means over 32 complete streams, 10,000 family bootstrap draws with seed 0, 95% percentile. Strictly positive lower limit supports, strictly negative upper contradicts, otherwise inconclusive. Inspect familiar/novel separately, not the best arm. No GPU or data recollection.

## Results

[Full archived comparison](../results/2026-12-14-lexical-binding-control/summary.md). Both ideal neural and lexical corrections added to native margins solved 0/32 paraphrased quartets. On familiar wording, the lexical arm solved 19/32 vs 11/32 ideal neural, 10/32 realized neural. The difference of differences favored paraphrases only because of a deficit on familiar wording.

## Verdict

can't tell: 0.00 points [0.00, 0.00], 32 tied families at the floor. There is no evidence that the neural correction beat the lexical correction on reworded groups. The degenerate bootstrap does not prove equivalence.

## Updated hypothesis

Strong performance on repeated property wording can reflect surface matching. Test [new-wording consolidation](../planned/2026-12-14-new-wording-consolidation.md) on independently generated variants that require transporting a relation to new words.
