# Can public project history support this test?

**Not yet.** One project inspected, zero qualified. This is a source audit, not benchmark evidence. No model or upstream project code ran on the material. Findings below concern one public snapshot, not the availability of eligible projects generally. Metadata-only checks of pip, Black, attrs and Flask do not qualify them.

## pytest-dev/pytest · 2026-12-12 UTC

GitHub metadata and a read-only bare Git history check at [29fb1db](https://github.com/pytest-dev/pytest/commit/29fb1dbcbb1355b15a60022a5670f3c8620789f8), 2026-12-09. The [license](https://github.com/pytest-dev/pytest/blob/29fb1dbcbb1355b15a60022a5670f3c8620789f8/LICENSE) declares MIT for the repository. Do not assume this grants permission to redistribute discussion text. No source excerpts or author comments are included here. Review rights for each source, incident and derived fixture separately, including any required attribution.

Count first-parent commits from 2026-03-01 00:00 UTC through the pinned head. For each commit compare changed paths to its first parent using `git diff --name-status --no-renames`. This includes merges, automated and release work, so the counts are **not** independent cases.

| Candidate | Historical evidence | Decision |
|---|---|---|
| Release fragments | 184/408 commits add a `changelog/*.rst` entry. [Contribution guidance](https://github.com/pytest-dev/pytest/blob/29fb1dbcbb1355b15a60022a5670f3c8620789f8/CONTRIBUTING.rst) describes an exception for changes without documented behavior impact. The [check configuration](https://github.com/pytest-dev/pytest/blob/29fb1dbcbb1355b15a60022a5670f3c8620789f8/.github/chronographer.yml) maps a skip label. | **Exclude from confirmation:** too close to the pilot release-fragment family. The absence of a file does not by itself establish an intended exception. |
| Contributor list | 52/408 commits touch `AUTHORS`. The guide includes an exception for trivial or documentation fixes and a separate already-listed condition. | Not qualified. Need the pre-decision roster, independently verified applicability and actual historical correction evidence. Do not use the same PR for multiple decisions. |
| Attribution policy | [A November policy change](https://github.com/pytest-dev/pytest/commit/86b4af570379ae7be24cd653a86e364a03665d3a) merged via [PR 15446](https://github.com/pytest-dev/pytest/pull/15446) tightened attribution. | Useful example of supersession only. Whether a contributor used AI cannot be determined from a missing trailer. No reliable unique checker. |

Examples checked for the first workflow: [15571](https://github.com/pytest-dev/pytest/pull/15571) and [15418](https://github.com/pytest-dev/pytest/pull/15418) added entries. The GitHub event histories for [14888](https://github.com/pytest-dev/pytest/pull/14888) and [15367](https://github.com/pytest-dev/pytest/pull/15367) show a skip label before merge (2026-08-16 and 2026-11-10 respectively). A label is an adjudication clue, not evidence of a failed first attempt. If it arrives after the decision it cannot enter the prompt. The merged patch cannot substitute for the original task snapshot. The rule predates the checkpoint; recent work does not imply a novel convention.

## Next source search

Screen first for mechanically checkable **behavioral** rules (e.g., conversion and validation under versioned APIs), explicit exception evidence, verified corrections, and sufficiently many non-overlapping follow-ups. Identify a new family rather than relabeling an old one. Do not scrape discussions or execute projects just to build volume. Freeze immutable pre-decision SHAs, event timelines, label adjudication and rights evidence. Require positive and deliberately failing negative controls for each checker. Measure trivial and path-only baselines on separate development data. Deduplicate forks, backports, reverts, shared PRs and copied templates. Do not infer contributor intent from merge success alone.

The [analysis contract](PROTOCOL.md) counts independent **projects**, not the number of commits. A single rich project can support a separate within-project feasibility study, not the registered across-project claim. Do not spend to score this snapshot.
