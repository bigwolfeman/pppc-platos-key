# Third wording transfer

One frozen host, two registered tests. See the [previous paired experiment](../binding/PROTOCOL.md) for the pretrained interface. This is a single bounded mechanism pilot, not a language-model leaderboard, unstructured tasks or deployed learning.

```
seal new domains, paired practice, allowable paraphrase choices, unseen prompts and separate answer key
read the parent on fixed practice examples A; ask it to propose replacements B for each observed fact
accept a phrase only if an independent external mapping verifies the same property and polarity
rehearse from the same independently verified outcomes; preserve all successes, failures and rejected writes
fit a global read-strength rule only on held-out queries of separate calibration families, then freeze it
write one 32 by 32 fast matrix shared across two projects of each new family, save, restart and remove history
score C expressed in a third way; fresh familiar, same-answer and unrelated controls stay separate
```

## Data and outcomes

Four banks of 11 independent synthetic domains (software, facilities, travel, media), two binary properties each. Three distinct natural phrasings for each positive and negative state and a separately stated criterion. One family per domain with new project names. Seed 0, shuffle domains within bank: eight audit, two calibration and one smoke family per bank. Before exposure lock an external meaning dictionary, check rendered labels, and independently inspect phrase equivalence blinded to the test outcomes and A/B/C assignments. The semantic ground truth is synthetic; natural wording can be ambiguous even with a deterministic key. No exact property statement in C may occur in practice or the proposal menu in its family. This is not a zero shared word split; measure lexical overlap. Repetition of an entire property statement is allowed only for the familiar control.

One project prefers the first property and another the second, never told which unless the verified-note reference is used. A conflict twin is the same two options under two names, opposite required answers. Two twins with the properties exchanged form a quartet: all four answers must be right. Agreement has both properties on one option. Unrelated instructions explicitly require matching another field; the same layout and branch remain active. No label, partner evidence, named rule or membership bit enters ordinary inference. New names may appear in the ordinary task. Both answer labels occur equally on every quartet. One independent shared branch per family, not 64 projects in a single memory.

Each family gets 12 wake decisions in wording A (two conflict quartets and one agreement quartet). The matched rehearsal has the same logical facts and labels with fresh incidental tags, clause and option order. No additional correction labels. Test: 8 conflicts on unseen C (two distinct layouts with fresh incidental values, 2 quartets), 4 fresh A conflicts, 4 C agreement decisions, 4 unrelated decisions. In each of 32 families the two novel layouts share the underlying properties; perform uncertainty calculations over families, not layouts. One lexical inventory per property, wording assignments randomized and counterbalanced. Use per-family exact matching of normalized text to verify proposals. Always retain failed proposals and the family; never select a subset by later scores.

## Proposal and rehearsal

For each of the four observed property/polarity meanings, ask the *same* pinned Qwen to propose an equivalent rewording, constrained to two candidates in B: intended meaning and same-property opposite. Obtain both listing orders, with answer labels exchanged. Require the same candidate both times and a positive difference from the rival in both views. The independent checker accepts only a meaning match; a tie, disagreement or invalid choice falls back to A. Do not show the project or any downstream test example in this operation. Call this **constrained proposal**, not creation of free-form data. Proposal computation is shared and charged to both matched conditions; the sham discards all edits. The oracle always uses the verified B; never use C in a write. Independent of the selected wording, the checker must certify the same practice answer.

The shared interface is the exact archived `interface.pt` from prior fit `11bd493` (SHA256 `3c02689b34c5ce5f234a16413adac4e449aa9d906866f918d31dbf0248e98df9`). Only the warmed projections and mean are used; no learned fast memories. Zero 32×32 M per stream, 8 full-batch steps, learning rate 16, mean paired ordinary binary cross entropy on 24 observations per stream (12 original + 12 rehearsal); the original replay repeats the same 12 twice. Ordinary was strongest on the prior complete-group test, not selected using the new cohort. Never supply a project-specific adapter, label frequentist shortcut, hand-specified property map or the earlier text at test time. Frozen Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a` BF16 non-thinking chat; North/East action scores, ties North. Apply the FP32 scalar correction along the difference of the frozen head's two output vectors divided by its squared norm, then actually project through the frozen BF16 vocabulary head. Measure ideal and realized outputs separately. Retain all pre-threshold corrections.

| Key | What differs |
|---|---|
| native / repeat | No write; repeat at identical padding |
| wake | Exact replay only |
| sham | Incidental edits, same original phrases |
| rewrite | Same incidental edits plus verified proposals |
| oracle | All proposed meanings rendered correctly in B |
| swapped | Rewrite but exchange project outcomes across the twins |
| lexical | Rewrite with exact-name orthogonal columns and normalized word-count differences, same parent margins, step and loss; CPU diagnostic, ideal addition |
| meaning / literal | Rewrite, but change how each option's evidence is encoded, both in practice and at test |
| four / gate | Rewrite at uniform fourfold gain vs calibrated amplitude |
| note | Explicit privileged criterion in context, no neural memory |

## How to read the meaning

Regular context: mean residual at zero-based layer 15 over the ordinary name span c; e is the difference of corresponding option-body means. For meaning and literal replace e only: split options at semicolons, include all three clauses, independently encode each using the same base in non-thinking chat, and take the layer-15 residual at the last input position before generation. Take East minus North of the two option averages. The meaning prompt requests a paraphrase; the literal prompt requests a copy. No tokens generated; encoding a prompt is not proof of comprehension. No practice string lookup. Identical padding and logical clause counts in both arms. Deduplicate repeated strings inside an evaluation stage for cost only. Auxiliary encoders receive only the current clause, not the test partner, project, rule, vocabulary bank or prior text. The projections were previously warmed on the original contextual method, not on these two auxiliary views, so the two tests are controls for each other, not an optimized upper bound.

## Arbitration, gates and scoring

Calibration uses eight disjoint families. Use *only* their future decisions after adaptation, not their practice accuracy, to fit a two-bin gain on absolute native margin. Consider thresholds at distinct observed magnitudes plus an unsplit policy and gains {0, 1, 2, 4} independently below/above the cutoff. Maximize overall calibration correct choices, ties prefer fewer changes from native, smaller sum of gains, smaller lower-bin then upper-bin gain, then smaller cutoff. Use ideal arithmetic to fit; evaluate the fixed gate and gain 4 through the actual frozen head. Report only one locked gate on the audit. No deployment if any old or unrelated correctness is lost.

First primary: rewrite minus sham on entirely correct novel quartets (64). Secondary: rewrite vs lexical there, gate minus four on regression rate among native-correct unrelated singles. Second primary: meaning minus literal on correctly directed project differences (128 novel opposite twins). For each twin, let Δ be actual East-minus-North margin after minus before. Correct iff (2yA−1)(ΔA−ΔB)>0, tie counts as miss. Secondaries compare meaning vs literal on complete groups and meaning vs rewrite on direction. Additional comparisons, margins and lexical overlap are descriptive. Percentile 95% intervals, 10,000 paired whole-family resamples (seed 0). Strict positive lower endpoint supports a positive prediction; negative upper contradicts it; overlap or all-zero floor is inconclusive. Never pool primary outcomes or use a directional win as proof of action success.

CPU checks and a tiny model before inference. One L40S, 4 vCPUs, 32 GiB, one hour maximum including setup and $2.35 ceiling; no model API, W&B or repeats. Live smoke uses four disjoint families. Require both action labels and explicit-criterion novel accuracy above always-first, real loss decrease on the ordinary rewrite, save/resume, frozen parent hashes, exact zero and repeated native scores, finite activations, valid masks, memory and runtime headroom. Calibration seal copied off-host before audit practice; freeze write before exposure to test prompts. New model processes for neural inference and then note reference. Scoring is local only. No threshold tuning or data changes after the lock.
