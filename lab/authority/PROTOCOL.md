# Authority follows evidence · prospective methods

[Original plan at 646a777](../experiments/planned/2026-12-11-authority-follows-evidence.md). One synthetic conditional transfer experiment, not deployment. Test a **relation that can move**, not an instruction to switch.

## Unit and chronology

64 authored scenarios (32 software, 32 daily decisions), two sources, two independent properties. Originally one report has both, the other neither. The old answer, observations, source and lookup are the same in both possible policy worlds. One stated reason gives priority to property A; the other to B. Each identifies a different valid ongoing goal. Only a reviewed criterion distinguishes the policies. No label in the visible future situation identifies which goal matters.

```
fit a small cue reader on separate development reviews, never test data
read two review clauses and extract the name of the prioritized property or abstain
seal development fit, old evidence and compiled memory before constructing scored queries
restart, load the identical sealed payload and verify its digest
for each fresh case, move A alone to the other source; alternatively move B alone
use identical numbers, lookup, wording and order for the two edits, never mark switch vs stay
repeat for each governing criterion and two renderings; require both edited decisions right
resample the 64 scenario means, never the repeated phrasings or the four policies/layouts independently
```

Two renderings per family: semantic descriptions of presence and absence (primary), and literal name/present or absent (diagnostic). The second also reverses source and attribute order. Each has two policies and two current configurations. The **primary denominator is 128 paired decisions** across 64 families, 256 decisions considered singly. The literal control uses another 128 pairs and is never pooled into the primary. On each pair one edit requires changing source, the other requires retaining it. Current values are distinct fresh two-digit integers, mapped to different destinations with a third distractor. The two current sources, not old labels, determine success. The two trajectories are seen separately. A fixed source, a fixed action and indiscriminate switching each solve zero pairs. Opposite-policy twins share the same visible current prompts except for feedback. Balance which source originally had both properties, display order, cue precedence, and whether the original action still maps to that source. Rotate the two report names and shuffle the numeric lookup with fixed seed 0. Counterbalance table order across families rather than searching outcomes. The exercise measures synthetic instruction following after externally supplied replay, not autonomous discovery of hidden goals.

## Arms

- **Primary:** identical previous incident, corrected action and previously used source; add a short required criterion versus a comparably formatted irrelevant filing detail. The control is shared across policy twins and contains no clue to priority. The extra information is intentional. Match archive detail by word count of the criterion phrase; report actual subword costs. Do not infer a pure style effect.
- **Secondary:** a learned writer's compact criterion versus the old incident alone; original criterion versus explicitly exchanging the two criteria. The writer consumes only the old review string. Freeze its development fit, old reviews and output pointers outside the evaluation process. An abstention uses the bare incident, and an incorrect choice is applied as written. Never remove failures. Clause order is randomized independently of which property is relevant. The two-clause grammar is fixed: a priority cue and an attribute, and a distractor cue and the other attribute. The writer is a small explicit classifier, not language-model training. Report correct, wrong and abstained, and a deterministic route that consumes the extracted criterion and structured current evidence; abstentions fail this ceiling.
- **Controls:** previous answer alone, previous incident and answer, explicit source pointer, full original review, criterion without history, and criterion plus a conflicting unverified recommendation. The conflict is generated with access to the correct source; it is diagnostic, not deployable. For an input-only diagnostic ask directly which of the two sources qualifies, before the numeric lookup, using the compact criterion. Also supply the true current source separately as a privileged execution diagnostic. A trusted symbolic checker has direct access to the structured state. Report source selection separately from the downstream action. Include paired gains/losses, stale choices, switch and stability accuracy, blind controls, ties and token totals. No inferences about reasons from correct choices alone.

## Inference and decision

One frozen BF16 Qwen/Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, native chat with thinking off. One prompt per decision and no cross-case state, no sampling. Score the next-token logits of North, East, West (and two bare report names on the direct probe) using the pinned tokenizer; first canonical maximum wins, including ties. At most 512 tokens, no truncation. Order whole families by key; percentile 95% paired difference, 10,000 bootstrap draws seed 0. Strictly positive lower bound supports the main prediction; negative upper bound contradicts; otherwise can't tell. The primary outcome is **joint** success (both switch and stay) of the supplied criterion minus unrelated detail in semantic rendering. Same endpoint for both secondary predictions. Approximate two-sided 80%-power sensitivity with family difference SD .30 or .45 is 10.5 or 15.8 points. These are planning assumptions, not pass thresholds. Shared templates limit independence. Every secondary and diagnostic interval is nominal and cannot change the verdict.

## Gate sequence

Development-only test inputs for writer and software checks. Freeze the writer code, exact test cue inventory and method in a clean commit before running it on the test histories. Freeze the resulting external payload before scoring any future prompts, and lock prompt fingerprint before model calls. Check transcript parsing independently against state transitions, reversibility under exchanged criterion, nonleakage, unique readings, wrong/stable controls, all token boundaries, native chat, disjoint practice cases, exact scores and offline reconstruction. No model verdict from CPU fixtures, symbolic results or failed gates. A model trial needs fresh budget approval: one L40S, 4 CPU, 32 GiB RAM, 60 minutes at most, $3 ceiling, no second rental, weights unchanged, no W&B, no personal or private data. No automatic launch or remote push.
