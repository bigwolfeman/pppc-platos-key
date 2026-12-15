# Visible Farm arithmetic

CPU diagnostic specified after the field trial was launched but before any model results or holdout simulations. It is not a change to the sealed primary, nor a way to give the neural branch an answer. When a deterministic planner sells every harvested crop on the first ripe day and never plants too late to harvest, the net at the end is exactly the sum of unit profits on all plantings. Different inventories, waste, uncertain yields and arbitrary agents break this shortcut. Do not assume the plans are actually valid or treat this sum as the official evaluator.

```
after sealing the neural choices but before playing holdout plans:
    read only the same visible two-choice questions; no JSON plan access
    parse seeds, growing days, returns and planting days and quantities
    for every planting subtract seed costs and add gross returns only if ready by the end
    freeze the choice with the higher implied net and the two predicted profits; River on ties
after the upstream scorer runs:
    compare all predicted profits to actuals and count choices reaching the better available reward
    distinguish reaching the best offered plan from reaching the benchmark reference
```

No fitting. This is an explicit domain-informed text program. Run `python lab/spikes/visible-farm-arithmetic/check.py choose <root>` then `... verify <root>` after grading. No model process receives the output.
