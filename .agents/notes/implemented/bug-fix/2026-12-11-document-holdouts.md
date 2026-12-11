# Agent Note: Split documents before extracting states

Status: implemented

## Problem

`data.texts` shuffles a stream prefix. Two seeds change the order, not the documents. The [transplant correction](../../../../lab/experiments/refuted/2026-12-10-stronger-donor-state-transplant.md#results) explains the effect. A split of positions also lets a map see other positions from its test documents. The web-to-web frame diagnostic even scored its fitting pairs.

## Decision

[The loader](../../../../src/platokey/data.py) assigns each source issue, or the clipped document when there is no issue, to a fixed SHA-256 bucket before sampling. One bucket of three supplies holdout candidates. The other two supply fitting candidates. Each task sets its own counts. The loader takes at most one trajectory per issue and removes exact duplicate clipped texts across domains. It stops on insufficient data or an unknown SWE-agent issue schema. A corpus can specify `group_field` explicitly.

[Transplant](../../../../src/platokey/evals/transplant_loss.py) and [frame sweep](../../../../src/platokey/evals/frame_sweep.py) check for matching token prefixes across partitions for each model at the shorter token limit. They write ordered document and group hashes and selection counts to `result.json` under `document_split`. The frame sweep reserves one tenth of each domain, rounded down with a minimum of one document. It fits the web map only on training web documents. The anchor curve stores fitting pair count in `n` and test pair count in `n_holdout`.

## Alternatives considered

Changing only the shuffle seed cannot separate overlapping prefixes. Holding out random positions answers a different question. Changing the legacy anchor loader for key swaps would also change an unrelated comparison, so that task keeps its anchor selection.

## Consequences

The three configured corpus revisions are pinned for new runs (SWE-agent metadata lists `instance_id`). The split can require more streamed rows. The seed changes document order and position sampling, not split membership. Changes to upstream content or order can change the selected sample. Hashes support comparison, not recovery of missing documents. Exact matching does not exclude paraphrases or shared boilerplate shorter than the checked prefix. The counts describe selected documents, not guaranteed successful alignments.

Verify offline with `.venv/bin/python -m pytest tests/unit/test_document_split.py`. The [tests](../../../../tests/unit/test_document_split.py) use synthetic streams and in-memory CPU models, not the public dataset or a full smoke run.
