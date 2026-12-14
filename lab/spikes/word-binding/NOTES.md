# Word binding control

Exploratory CPU baseline for the two-project pilot, specified before GPU results. No additional model pass. Avoid reading strong structured-bridge performance as proof that a large neural representation was required.

```
for each independent family, extract the same visible project name and option bodies the bridge pools
map a name to a centered one-hot vector and each option to a lower-case bag of words with integer counts
normalize East minus North counts and the centered project vector; no pretrained knowledge or base margin
write the two-label action matrix by the bridge's eight SGD steps on the same twelve choices
score each fresh example from its own text alone; words unseen during practice get no learned weight
count conflict quartets, concordant choices and paraphrases; never use this baseline to choose GPU settings
```

This gives the baseline an explicit two-name index and project centering from its own practice, rather than a general-purpose hidden-state reader. It is a diagnostic for lexical repetition, not a matched model or a proposed deployment. Unknown words contribute to the normalization but not to the score. A matched word-count win does not answer the warmed-minus-cold or difference-minus-ordinary comparisons. The baseline has no text comprehension and no Qwen prior for unrelated tasks. No API or paid compute.
