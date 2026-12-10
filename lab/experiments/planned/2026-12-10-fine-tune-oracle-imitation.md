# Experiment: Fine-tune oracle imitation

Status: planned

Date proposed: 2026-12-10
Owner: compute-machine agent session
Task: `task=ft_oracle` ([src/platokey/evals/ft_oracle.py](../../../src/platokey/evals/ft_oracle.py))

## Question

The goal says "as if fine-tuned on the project". A LoRA fine-tune of the host on the project corpus is an oracle for that phrase: it defines the target behavior. Without touching the host's weights, which frozen-host carrier recovers more of the oracle's closed-book gain: memory tokens distilled with the oracle as teacher, or Ariadne-style mean activation deltas added to the residual stream?

## Hypothesis

The oracle has absorbed the corpus, so as a teacher it shows project knowledge with no context at all. This bypasses the teacher limit (the host-with-evidence teacher). Memory tokens are a flexible input-side carrier; a mean delta per layer is one fixed direction and can only shift behavior coarsely (Master Key: deltas elicit behaviors the target already has). So the distilled memory recovers more.

## Predictions

Main prediction (only this one answers the Question):

- Closed book, `memory_oracle_teacher` scores above the best `mean_delta` arm (paired interval above 0, clustered by document). Anchors: `base` = 0 recovered, `oracle` = 1 recovered.

Other predictions (at most two):

- `memory_oracle_teacher` scores above `memory_host_teacher` (paired interval above 0).
- The best `mean_delta` arm is the same as `base` (paired interval includes 0).

If supported, we do: a fine-tuned oracle is a usable teacher for a frozen-host memory. Ask the owner whether an oracle trained only as a teacher fits the no-weight-updates rule for the deployed system (it does not change the deployed host).

If not supported, we do: neither carrier captures fine-tune knowledge closed book. The "as if fine-tuned" goal needs context-time content (retrieval or notes), and memory tokens stay a prior carrier for behavior and gist only.

Gates (the run is broken if one fails; gates are not predictions):

- The oracle beats base closed book (paired interval above 0). The task stops with "gate failed" otherwise. Knowledge injection by plain LoRA on article text is known to be weak; raise epochs or add paraphrased corpus copies until this gate passes.

## Method

```
corpus = 30 QuALITY articles (the "project"); test = their MCQ questions, closed book
oracle = LoRA r=32 on all linear layers, 6 epochs over 1024-token chunks of the corpus (used ONLY as teacher and ceiling)
deltas  D_l = mean over corpus tokens of (state_oracle(l) - state_base(l)) at depths 0.25 and 0.5
arms on the frozen base host:
    base | mean_delta(alpha in 0.5, 1, 2) | memory_oracle_teacher (64 tokens, teacher = oracle, no context) |
    memory_host_teacher (64 tokens, teacher = host with the chunk) | oracle (ceiling)
recovered(arm) = (acc(arm) - acc(base)) / (acc(oracle) - acc(base))
```

- The alpha for `mean_delta` is picked on the test items, which favors the competitor; the main prediction is therefore conservative.
- Throw at the wall (probe bank): oracle trained on synthetic Q&A about the corpus ("active reading") instead of raw text; per-layer deltas at all 32 layers with a small alpha; memory tokens at m = 512.

## Related

- [docs/reference/papers/shared-dictionaries-and-master-key.md](../../../docs/reference/papers/shared-dictionaries-and-master-key.md) (Ariadne, Master Key)
- [Stronger teacher memory tokens](2026-12-10-stronger-teacher-memory-tokens.md)
