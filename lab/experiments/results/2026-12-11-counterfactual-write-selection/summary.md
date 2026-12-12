# Decision replay counts

Correct choices only. See result.json for token costs, family deltas and all paired contrasts. A check is not a verdict.

## exception

|Policy|Correct|Both twins right|Prompt tokens|
|---|---:|---:|---:|
|automatic|18/24|7/12|2852|
|forced|18/24|7/12|2852|
|instructions|18/24|8/12|8066|
|none|8/24|4/12|2474|
|random|10/24|3/12|2626|
|raw|6/24|2/12|2854|
|recency|11/24|4/12|2662|
|recent|9/24|3/12|2834|
|surprise|12/24|4/12|2685|
|uplift|11/24|3/12|2646|
|wrong_twin|17/24|6/12|2852|

- automatic-none: gained 11, lost 1 of 24; paired change +41.7% [+12.5%, +70.8%].
- forced-none: gained 11, lost 1 of 24; paired change +41.7% [+12.5%, +70.8%].
- forced-wrong_twin: gained 5, lost 4 of 24; paired change +4.2% [+0.0%, +12.5%].
- forced-automatic: gained 0, lost 0 of 24; paired change +0.0% [+0.0%, +0.0%].
- automatic-raw: gained 13, lost 1 of 24; paired change +50.0% [+25.0%, +75.0%].
- automatic-instructions: gained 2, lost 2 of 24; paired change +0.0% [-16.7%, +16.7%].
- forced-instructions: gained 2, lost 2 of 24; paired change +0.0% [-16.7%, +16.7%].
- instructions-none: gained 11, lost 1 of 24; paired change +41.7% [+12.5%, +70.8%].
- raw-none: gained 1, lost 3 of 24; paired change -8.3% [-29.2%, +8.3%].
- recent-none: gained 2, lost 1 of 24; paired change +4.2% [-8.3%, +16.7%].
- uplift-recency: gained 1, lost 1 of 24; paired change +0.0% [-12.5%, +12.5%].
- uplift-random: gained 2, lost 1 of 24; paired change +4.2% [+0.0%, +12.5%].
- uplift-surprise: gained 1, lost 2 of 24; paired change -4.2% [-16.7%, +8.3%].

## ordinary

|Policy|Correct|Both twins right|Prompt tokens|
|---|---:|---:|---:|
|automatic|18/24|7/12|2808|
|forced|17/24|7/12|2824|
|instructions|20/24|8/12|8038|
|none|9/24|0/12|2446|
|random|13/24|3/12|2569|
|raw|18/24|6/12|2812|
|recency|12/24|2/12|2571|
|recent|11/24|1/12|2806|
|surprise|14/24|3/12|2625|
|uplift|13/24|3/12|2585|
|wrong_twin|3/24|0/12|2824|

- automatic-none: gained 10, lost 1 of 24; paired change +37.5% [+16.7%, +58.3%].
- forced-none: gained 10, lost 2 of 24; paired change +33.3% [+8.3%, +58.3%].
- forced-wrong_twin: gained 15, lost 1 of 24; paired change +58.3% [+25.0%, +87.5%].
- forced-automatic: gained 0, lost 1 of 24; paired change -4.2% [-12.5%, +0.0%].
- automatic-raw: gained 3, lost 3 of 24; paired change +0.0% [-20.8%, +20.8%].
- automatic-instructions: gained 2, lost 4 of 24; paired change -8.3% [-25.0%, +8.3%].
- forced-instructions: gained 1, lost 4 of 24; paired change -12.5% [-29.2%, +4.2%].
- instructions-none: gained 12, lost 1 of 24; paired change +45.8% [+29.2%, +62.5%].
- raw-none: gained 9, lost 0 of 24; paired change +37.5% [+20.8%, +54.2%].
- recent-none: gained 2, lost 0 of 24; paired change +8.3% [+0.0%, +20.8%].
- uplift-recency: gained 3, lost 2 of 24; paired change +4.2% [-16.7%, +29.2%].
- uplift-random: gained 2, lost 2 of 24; paired change +0.0% [-16.7%, +16.7%].
- uplift-surprise: gained 1, lost 2 of 24; paired change -4.2% [-16.7%, +8.3%].

## past

|Policy|Correct|Both twins right|Prompt tokens|
|---|---:|---:|---:|
|forced|34/48|13/24|5634|
|none|20/48|1/24|4878|

- forced-none: gained 16, lost 2 of 48; paired change +29.2% [+12.5%, +43.8%].

## retained

|Policy|Correct|Both twins right|Prompt tokens|
|---|---:|---:|---:|
|automatic|10/12|5/6|1415|
|forced|10/12|5/6|1416|
|none|6/12|0/6|1224|
|stale|10/12|5/6|1415|

- automatic-none: gained 5, lost 1 of 12; paired change +33.3% [+0.0%, +50.0%].
- forced-none: gained 5, lost 1 of 12; paired change +33.3% [+0.0%, +50.0%].
- forced-automatic: gained 0, lost 0 of 12; paired change +0.0% [+0.0%, +0.0%].
- automatic-stale: gained 0, lost 0 of 12; paired change +0.0% [+0.0%, +0.0%].

## reversed

|Policy|Correct|Both twins right|Prompt tokens|
|---|---:|---:|---:|
|automatic|8/12|4/6|1414|
|forced|8/12|4/6|1414|
|none|4/12|0/6|1228|
|stale|1/12|0/6|1415|

- automatic-none: gained 5, lost 1 of 12; paired change +33.3% [-8.3%, +66.7%].
- forced-none: gained 5, lost 1 of 12; paired change +33.3% [-8.3%, +66.7%].
- forced-automatic: gained 0, lost 0 of 12; paired change +0.0% [+0.0%, +0.0%].
- automatic-stale: gained 8, lost 1 of 12; paired change +58.3% [+8.3%, +100.0%].

Intervals condition on these banks, not new streams. Overlap with uplift (slots):

{"Cedar": {"random": 2, "recency": 2, "surprise": 2, "uplift": 4}, "Slate": {"random": 2, "recency": 3, "surprise": 2, "uplift": 4}}

## Diagnostic only: perfect routing within the retained bank

Use the forced rule if retained, otherwise no memory. No new calls or independent observations.

### ordinary

- ideal_random: 13/24; perfect vs lexical gained 0, lost 0.
- ideal_recency: 11/24; perfect vs lexical gained 0, lost 1.
- ideal_surprise: 14/24; perfect vs lexical gained 0, lost 0.
- ideal_uplift: 13/24; perfect vs lexical gained 0, lost 0.
- Replay vs recency with perfect routing: gained 4, lost 2.
- Replay vs random with perfect routing: gained 2, lost 2.
- Replay vs surprise with perfect routing: gained 1, lost 2.

Replay beat 173015/245025 possible uniform bank pairs, tied 45930, lost to 26080. Conditional reference, not a p-value.

### exception

- ideal_random: 10/24; perfect vs lexical gained 0, lost 0.
- ideal_recency: 11/24; perfect vs lexical gained 0, lost 0.
- ideal_surprise: 11/24; perfect vs lexical gained 0, lost 1.
- ideal_uplift: 10/24; perfect vs lexical gained 0, lost 1.
- Replay vs recency with perfect routing: gained 1, lost 2.
- Replay vs random with perfect routing: gained 2, lost 2.
- Replay vs surprise with perfect routing: gained 1, lost 2.

Replay beat 21750/245025 possible uniform bank pairs, tied 44250, lost to 179025. Conditional reference, not a p-value.
