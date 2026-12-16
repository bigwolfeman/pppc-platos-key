# Experiment: Lossless tool routing

Status: refuted

Date proposed: 2026-12-16 UTC
Owner: PPPC home · verified work

## Question

After practice with one verified alternative per source file, can a small sidecar use a bounded sample of a new document to select a lossless encoder better than a learner with just the file size?

## Hypothesis

In the [sparse Farm test](../successes/2026-12-15-one-verified-alternative.md), exploring beyond the familiar rival helped, but the situation readout lost to an identity preference. In a different, directly verifiable job, every input permits exactly the same actions. File length matters because overhead is fixed, while repetition and symbol frequencies could change which tool wins on similarly sized files.

## Predictions

Main prediction: the content-aware numeric gap reader reduces mean encoded fraction on previously unseen documentation versus a size-only reader trained on the same comparisons, paired group interval above zero for savings.

Other predictions: the content reader improves over a single calibrated codec on documentation; uniform exploration beats training on the best calibrated rival per size bin on documentation.

If supported, test the same reader without refitting on a genuinely different publisher. If not, use the simpler policy for this task and inspect the available incremental savings before expanding. If inconclusive, measure how often choices actually change and use disjoint publishers rather than treating more files from one release as independent replications.

## Method

```
verify a pinned public release; split real source, tests and documentation without executing them
calibrate global and size-binned codec preferences on a separate source prefix
on remaining source files choose one rival before evaluating either result; verify both round trips
update a fixed-size GapStore from the encoded fraction difference, not identity of a winning program
restart, export a reader and freeze all choices without access to test compression results
compress and decode every evaluation alternative only after sealing to measure exact realized sizes and opportunity
compare within-file changes and resample whole file families within each domain
```

[Exact protocol and gates](../../codec_choice/PROTOCOL.md). This is a bounded CPU experiment on real public data. No performance claim for an LLM. No cross-stream retention objective. The earlier proposed cross-domain retention experiment remains unrun and is not the question tested here.

## Results

[Counts, byte totals and paired intervals](../results/2026-12-16-lossless-tool-routing/summary.md). On 503 unseen documentation files, content selected a smallest codec 397 times and length alone 412. Content saved +0.8782 percentage points [0.6423, 1.2111] versus calibrated zlib and +0.3907 [0.3008, 0.4789] over the same representation trained on runner-up comparisons. Adding content increased the mean encoded fraction on CPython test files too, despite reducing aggregate bytes by 680 there.

## Verdict

not supported: content versus size-only saved −0.0573 percentage points [−0.1086, −0.0124] on documentation. 45 smaller, 70 larger and 388 ties. The additional features cost 10,595 bytes in total.

## Updated hypothesis

The decision boundary between these codecs is strongly tied to length. The extra features may not generalize across file types, and the same regularization recipe changes scale with feature width. Use a matched-label table before attributing value to the learned parameters.
