# Portable one-bit rehearsal

**Start here for the latest learning loop.** This is a CPU reproduction of [the closed own-policy rehearsal study](../spikes/matched-bit-refit/NOTES.md) on the [public one-bit cohort](../experiments/successes/2026-12-17-one-bit-intercept.md). This is not a fresh confirmation. Each independent workspace learns a small four-action head from its own choices; no feedback from unchosen actions goes to the learner. The model itself never changes.

```text
observe a 4096-dimensional frozen state; subtract mean of preceding states only, then normalize
select a deadline from learned scores with a 10% uniform exploration probability
ask once: was this date accepted? update only from the chosen action and this bit
save normalized state, chosen action and bit temporarily, up to the configured chunk limit
rehearse each completed chunk seven more times in order; no more requests, then discard it
export only sum/count-derived center and four value vectors; read separately without the replay log
compare observed practice and held-out correct counts with the published result
```

The historical experiment used a fixed public subset of [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) from Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). Source dataset [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the same license applies to this transformed data extract. Changes: selected 616 practice and 616 evaluation requests from the public training partition as described in the linked study; replaced text with its frozen Qwen3.5-9B BF16 input to the vocabulary projection; generated synthetic deadline assignments for the evaluator. The NPZs contain derived representations, **not anonymization**. They are not user conversations, saved credentials or model parameters. Do not substitute private data or publish embeddings from private data. Exposure of this public text during parent pretraining is unknown. Results are not Banking77 leaderboard scores.
