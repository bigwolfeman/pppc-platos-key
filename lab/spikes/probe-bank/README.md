# Probe bank

Spikes: quick variants with no planned file. Throw them at the wall, fill the GPUs, and keep only what changes a decision. Rules: [lab/AGENTS.md](../../AGENTS.md). A spike never becomes an experiment by adding predictions afterward; a spike that matters seeds a NEW planned experiment.

Before any probe, answer three questions in one line each. If any answer is "I don't know", skip the probe and take the bolder step.

1. What number do I expect, and why?
2. Does the metric have a fixed anchor (0, chance, native NLL, self-swap, oracle)?
3. What do I do differently if the answer is A versus B?

Record each probe in `results/<yyyy-mm-dd>-<slug>.md`: the three answers (written before the run), the command, the number, the decision.

## The bank

Each row has its three answers filled in already. Add rows freely.

| Probe | Command sketch | Expect / anchor | Decision it drives |
|---|---|---|---|
| GatedDeltaNet vs attention write layer | `task=transplant_loss task.depths=[every layer 0.03..0.75]` | recovery per layer; anchors native=1, mean=0. Expect attention layers no better than neighbors | if attention layers stand out, writes go there only |
| Anchor count | `task=frame_sweep` (anchor curve) | held-out R² vs N; anchor: R² of the full fit. Expect a plateau near 1-5k pairs | sets frame.per_doc and anchor_mix for every run |
| Anchor domain | `frame.anchor_mix={web:250,code:0,agent:0}` vs default, then key_swap and reader_transfer | coverage law says web-only loses on agent text | keep or drop in-domain anchors |
| PCA truncation | `frame.pca_dims=256` on key_swap | Plato's Key: 256 PCs keep 74% | if near full, store frame states at 256 dims (8-16x smaller store) |
| Scale mode | `frame.scale=lstsq` and `none` on key_swap | Plato's Key: lstsq never helps | confirms "keep the receiver's spread" |
| Chain composition | memory_portability with `task.via` | chains keep 99% in Plato's Key | upgrade path through intermediate versions |
| Non-Qwen donor reader | reader_transfer with OLMo or Llama as donor | anchor: same items, host_evidence = 0 | does the frame carry across families for reading |
| Weaker donor as control | reader_transfer with Qwen3.5-4B as donor | expect no gain (weaker reader) | separates "stronger reader" from "any extra states" |
| Partial evidence write | reader_transfer, write only the last 25% of evidence positions | if gain survives, the store can keep a fraction of positions | store size |
| Question-only write | donor reads evidence+question; write its states only at the question positions | anchor: host_evidence | a compact "latent answer hint" carrier |
| Placeholder write | drop evidence text; host reads N placeholder tokens whose states are donor states | anchor: host with no evidence | latent note as a context replacement |
| Mix ratio | transplant with alpha*donor + (1-alpha)*host | anchor native | soft writes for the prior bank |
| Memory size | memory_tokens `task.m=16,64,256,512` | carrier-ceiling run: 512 > 64 on transcripts | carrier budget for the prior bank |
| PPPC-gated targets | memory_tokens keeping only targets where the 27B is confident and the host without context is wrong | anchor own:donor ungated | first test of the PPPC gate on public data |
| Writer = donor | memory_tokens `task.writer=donor` | anchor own:donor with host writer | is question quality part of the teacher limit |
| SharedSAE key | attach the 9B to a public shared dictionary, keys = sparse codes, PAWS AUROC | anchor 0.5; compare consensus | concept keys without model averaging |
| Stale vs current | synthetic records "X is in A" then later "X is in B"; do frame keys keep order | anchor: native keys | whether time must stay outside geometry |
| Refit drift | Procrustes between memories refit on overlapping data | anchor: identical refit = rotation identity | whether memory differences are content or rotation |
| Master Key CoT delta | mean (CoT - no CoT) delta in the 27B, mapped into the 9B, on GSM8K | anchor 9B no-CoT and 9B CoT prompt | coarse behavior priors transfer cheaply |

## Queues

- [queue_wave1.txt](queue_wave1.txt): format gates and premise tests.
- [queue_wave2.txt](queue_wave2.txt): main questions. Edit layer pairs from wave 1 results before running.
- [queue_wave3_probes.txt](queue_wave3_probes.txt): a starter set of probes from the table.
