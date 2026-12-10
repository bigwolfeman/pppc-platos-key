# Experiment: Stronger reader evidence transfer

Status: planned

Date proposed: 2026-12-10
Algorithm: [Frame maps between models](../algorithms/2026-12-10-frame-maps.md)
Owner: compute-machine agent session
Task: `task=reader_transfer` ([src/platokey/evals/reader_transfer.py](../../../src/platokey/evals/reader_transfer.py))

## Question

The PPPC teacher limit: the 9B host often fails to use evidence that sits in its own context. If a stronger model reads the same evidence and its translated states replace the host's states over the evidence span, does the host then answer items it fails with that evidence in its own context? This is the main question of the repo.

## Hypothesis

The host fails these items because its own lower layers do not compute the right representation of a long, noisy evidence span (aggregation, multi-hop links). The 27B computes it. Its states, written into the host's residual stream over the evidence span through the shared frame, give the host's upper layers the computed representation, so the host's answer improves.

## Predictions

Main prediction (only this one answers the Question):

- On screened items (donor right with evidence, host wrong with evidence, host wrong without), `donor_rotation` at the best layer pair scores above `host_evidence` (paired interval above 0, clustered by dataset). Fixed anchor: host_evidence = 0 on screened items by construction.

Other predictions (at most two):

- `donor_rotation` scores above `position_shuffled` (paired interval above 0): the gain comes from the content at each position, not from a generic shift.
- On the harm-check items (host right with evidence), `donor_rotation` is the same as `host_evidence` (paired interval includes 0).

If supported, we do: the stronger-reader route is real. Build the PPPC v2 writer around a strong model: compress its states into a small prior bank (latent note), and test it against the text note on the owner's private benchmark.

If not supported, we do: latent transfer cannot pass the teacher limit at this scale. Compare to `donor_note`: if the text note wins, the program's writer emits text notes and activation space is the compression and portability layer only.

Gates (the run is broken if one fails; gates are not predictions):

- `self_replay` equals `host_evidence` on every item (the patch path is clean).
- The screen keeps at least 40 items. If fewer, add BABILong 32k/64k configs or more HotpotQA rows before running arms.
- `random_rotation` does not score above `host_evidence` on screened items.

## Method

```
datasets: BABILong qa2 / qa3 at 16k (facts hidden in long noise), HotpotQA distractor (multi-hop), QuALITY (long MCQ)
screen: donor(evidence) right AND host(evidence) wrong AND host(no evidence) wrong   -> screened set
        plus 100 items the host gets right with evidence                              -> harm check
prompt = "Read the document and answer..." + Document: <evidence> + Question (+ options)
for (donor depth, host depth) in (0.125, 0.125), (0.25, 0.25), (0.375, 0.375), (0.5, 0.5):
    P = aligned positions inside the evidence span; D = donor state_ld over the same prompt text (early exit)
    arms: host_evidence (control) | self_replay (gate) | donor_rotation | donor_ridge | random_rotation |
          position_shuffled | donor_note (host reads the donor's notes, no evidence) | evidence_plus_note
    answer: greedy, first line, gold string match (MCQ: letter argmax)
```

- One donor per run (`models=qwen_9b_from_27b`). Repeat with a non-Qwen donor in the probe bank.
- Report per dataset; screened and harm-check subsets separately; the donor's own accuracy on harm-check items as context.
- Note: the screen picks items where the host is wrong, so some gain on any arm can be regression to the mean from greedy decoding noise. `random_rotation` and `position_shuffled` measure that floor.
- Throw at the wall (probe bank): write at several layers at once; write only the last 25% of evidence positions; write donor states into the QUESTION positions only (the donor read evidence + question); drop the evidence tokens and give the host only translated states at placeholder positions.

## Related

- [docs/reference/pppc-history.md](../../../docs/reference/pppc-history.md) (the teacher limit)
- [Stronger donor state transplant](2026-12-10-stronger-donor-state-transplant.md)
