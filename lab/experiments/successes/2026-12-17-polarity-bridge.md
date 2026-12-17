# Experiment: Reward-free polarity correction

Status: success

Date proposed: 2026-12-17 UTC
Owner: PPPC · meaning and scope

## Question

When a nearby phrase reverses the meaning of a number, can 32 reward-free paired observations recover a decision boundary without modifying the policy itself?

## Hypothesis

A nearest known rendering will keep reading the numeric value in the old units. An affine correction estimated from examples with the same meaning, not just the same displayed numbers, can invert and align operational variables. There may be no need for new reward labels if the old policy already handles the restatement correctly.

## Predictions

Main prediction: on the new `violate` rendering, correct semantic pairing gives lower all-case mean excess instructions than pairing by identical displayed number, paired family interval wholly above zero for savings.

Other predictions: correct pairing beats using the original unchanged map on that style; a pooled map without an explicit style label improves over the unchanged model across both positive and negative phrasing.

If supported, test whether the correction can be acquired when the only evidence is observed payoff. If not, test whether variation remains decodable with an explicit typed reference. If inconclusive, inspect the control and canonical reference first rather than tune an adapter on these jobs.

## Method

```
freeze the prior decision reader and projection; give no new rewards during adaptation
render the same 32 calibration cases in both senses and in an explicit numeric restatement
compare alignment using equivalent events to alignment using the identical displayed quantity
seal all margins before executing any fresh test world and verify both plans
```

[Shared protocol](../../near_scope/PROTOCOL.md). The pairing signal itself supplies semantics; no claim of automatic discovery. This is the same data as the registered scope challenge, not independent replication.

## Results

[Paired estimates and controls](../results/2026-12-17-polarity-bridge/summary.md). Correct correspondence restored 454/512 optimal decisions vs 225 for same-number pairs and 235 unchanged. For 286 strict reversals this meant 239 pairs both right vs six and nine. It increased false switches on 223 stable families to 50 vs 17 and 12. True typed quantities beat every learned arm.

## Verdict

supported — using equivalent-event targets instead of the identical number saved 24.11 pp of excess work [20.13,28.48], improving 263 decisions, hurting 34 and tying 215. This establishes the value of a **supplied** correspondence, not autonomous discovery from mere co-occurrence.

## Updated hypothesis

To learn cheaply from work, obtain correspondences from independently checkable equivalences rather than from surface similarity. Test whether outcome feedback alone recovers the same polarity when no correct reformulation is provided.
