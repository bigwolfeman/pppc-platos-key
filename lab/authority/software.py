"""Thirty-two software-workflow scenes for the authority test. See PROTOCOL.md.

Each scene names an integer decision quantity that two reports measure and two
independent binary traits that describe a report. A trait name is a specific
condition that the yes clause meets and the no clause fails. Contexts never say which
report to use, and the traits are categorical properties that do not imply a
larger or smaller reading. The scenes are synthetic.
"""

from lab.authority.spec import Scene, Trait

_ROWS = (
    (
        "compiler_warnings",
        "Two reports count compiler warnings from one nightly build.",
        ("Clang compilation", "was produced with Clang", "was produced with GCC"),
        ("plain text output", "is written as plain text", "is written as structured data"),
    ),
    (
        "main_failures",
        "Two reports count failing tests on the main branch.",
        ("container execution", "ran inside containers", "ran directly on physical hosts"),
        ("scheduled triggering", "was started by a schedule", "was started by a commit push"),
    ),
    (
        "coverage_gaps",
        "Two reports count code files that lack test coverage.",
        ("line coverage measurement", "measures line coverage", "measures branch coverage"),
        ("backend service coverage", "covers the backend services", "covers the frontend client"),
    ),
    (
        "untranslated_strings",
        "Two reports count untranslated interface strings in the app.",
        ("gettext catalog input", "reads gettext catalogs", "reads JSON string bundles"),
        ("European language coverage", "covers European languages", "covers Asian languages"),
    ),
    (
        "build_duration",
        "Two reports measure how many seconds the full build takes.",
        ("Make build system", "is driven by Make", "is driven by Bazel"),
        ("weekday measurement", "was taken on a weekday", "was taken on a weekend"),
    ),
    (
        "waiting_reviews",
        "Two reports count pull requests waiting for review.",
        ("GitHub origin", "comes from GitHub", "comes from GitLab"),
        ("hourly refresh", "updates hourly", "updates daily"),
    ),
    (
        "merge_conflicts",
        "Two reports count files that conflict in a trial merge of the release branch.",
        ("rebase integration", "replays commits by rebase", "joins histories with a merge commit"),
        ("patience diffing", "compares with the patience algorithm", "compares with the Myers algorithm"),
    ),
    (
        "unstable_tests",
        "Two reports count flaky tests in the CI suite.",
        ("statistical model detection", "comes from a statistical model", "comes from a hand-written rule list"),
        ("browser test coverage", "covers browser tests", "covers unit tests"),
    ),
    (
        "staging_migrations",
        "Two reports count database migrations waiting to be applied in staging.",
        ("PostgreSQL targeting", "targets PostgreSQL", "targets MySQL"),
        ("Flyway version tracking", "tracks versions with Flyway", "tracks versions with Alembic"),
    ),
    (
        "pr_diff_lines",
        "Two reports count changed lines in one pull request.",
        ("web review page origin", "comes from the web review page", "comes from the command line client"),
        ("main branch comparison", "compares against the main branch", "compares against the previous release tag"),
    ),
    (
        "lint_findings",
        "Two reports count lint findings in the frontend codebase.",
        ("ESLint output", "is produced by ESLint", "is produced by Biome"),
        ("custom team rules", "applies the team custom rules", "applies the stock rules"),
    ),
    (
        "bundle_kilobytes",
        "Two reports measure how many kilobytes the compiled web bundle takes.",
        ("Webpack bundling", "was built with Webpack", "was built with Rollup"),
        ("desktop browser targeting", "targets desktop browsers", "targets mobile browsers"),
    ),
    (
        "search_latency",
        "Two reports measure median milliseconds the search endpoint takes to respond.",
        ("JMeter load driving", "is driven by JMeter", "is driven by Locust"),
        ("recorded traffic replay", "replays recorded traffic", "generates synthetic traffic"),
    ),
    (
        "billing_errors",
        "Two reports count error events logged by the billing service last Tuesday.",
        ("Fluentd collection", "is gathered by Fluentd", "is gathered by Logstash"),
        ("Frankfurt cluster origin", "comes from the Frankfurt cluster", "comes from the Virginia cluster"),
    ),
    (
        "active_flags",
        "Two reports count feature flags turned on for the rollout.",
        ("config file storage", "is kept in a config file", "is kept in a hosted dashboard"),
        ("staging environment", "describes staging", "describes production"),
    ),
    (
        "warehouse_rows",
        "Two reports count rows loaded into the warehouse table last night.",
        ("bulk copy loading", "uses bulk copy", "uses row-by-row inserts"),
        ("current partition coverage", "covers the current partition", "covers the archive partition"),
    ),
    (
        "empty_fields",
        "Two reports count records with empty required fields in the customer export.",
        ("CSV input", "reads CSV files", "reads Parquet files"),
        ("old schema conformance", "follows the old schema", "follows the revised schema"),
    ),
    (
        "overnight_failures",
        "Two reports count scheduled jobs that failed overnight.",
        ("Cron origin", "comes from Cron", "comes from Airflow"),
        ("UTC timestamps", "stamps events in UTC", "stamps events in local time"),
    ),
    (
        "review_comments",
        "Two reports count unresolved review comments on one change.",
        ("human reviewer comments", "gathers comments from human reviewers", "gathers comments from bot reviewers"),
        ("pull request page retrieval", "is read from the pull request page", "is read from an exported review file"),
    ),
    (
        "commits_between_tags",
        "Two reports count commits between the last two release tags.",
        ("semantic versioning", "follows semantic versions", "follows calendar versions"),
        ("original repository reading", "reads the original repository", "reads a mirror"),
    ),
    (
        "old_branches",
        "Two reports count stale branches in the monorepo.",
        ("last commit dating", "dates a branch by its last commit", "dates a branch by its last merge"),
        ("platform team coverage", "covers platform team branches", "covers product team branches"),
    ),
    (
        "tool_installs",
        "Two reports count weekly installs of the command line tool.",
        ("npm origin", "comes from npm", "comes from PyPI"),
        ("developer laptop installs", "records installs on developer laptops", "records installs on CI machines"),
    ),
    (
        "pod_restarts",
        "Two reports count pod restarts in the staging cluster during one deploy window.",
        ("Kubernetes event reading", "reads Kubernetes events", "reads node logs"),
        ("payments namespace coverage", "covers the payments namespace", "covers the search namespace"),
    ),
    (
        "code_clones",
        "Two reports count copy-pasted code clones in the monorepo.",
        ("raw text comparison", "finds clones by comparing raw text", "finds clones by comparing syntax trees"),
        ("Java coverage", "scans Java modules", "scans Go modules"),
    ),
    (
        "dependency_count",
        "Two reports count third-party dependencies in the web app.",
        ("Yarn lock reading", "reads Yarn lock data", "reads npm lock data"),
        ("app manifest coverage", "covers the app manifest", "covers the tooling manifest"),
    ),
    (
        "worker_memory",
        "Two reports measure gigabytes of memory each CI worker has.",
        ("cloud machine hosting", "runs on cloud machines", "runs on office machines"),
        ("shared pool membership", "belongs to the shared pool", "belongs to a team pool"),
    ),
    (
        "end_to_end_cases",
        "Two reports count test cases in the end-to-end suite.",
        ("Cypress tests", "is written for Cypress", "is written for Playwright"),
        ("quality team maintenance", "is maintained by the quality team", "is maintained by feature teams"),
    ),
    (
        "stale_doc_pages",
        "Two reports count documentation pages that mention a deprecated API.",
        ("Sphinx build", "is built with Sphinx", "is built with MkDocs"),
        ("stable docs coverage", "covers the stable docs", "covers the preview docs"),
    ),
    (
        "crash_groups",
        "Two reports count crash groups for the Android client this week.",
        ("Crashlytics collection", "is collected by Crashlytics", "is collected by Sentry"),
        ("phone coverage", "covers phones", "covers tablets"),
    ),
    (
        "build_queue",
        "Two reports count tasks waiting in the build queue at noon.",
        ("RabbitMQ reading", "reads RabbitMQ", "reads Redis"),
        ("hourly sampling", "is sampled at the top of the hour", "is sampled on each scheduler tick"),
    ),
    (
        "approval_wait",
        "Two reports measure minutes a release pipeline waits for approval.",
        ("Jenkins origin", "comes from Jenkins", "comes from CircleCI"),
        ("beta release coverage", "covers beta releases", "covers stable releases"),
    ),
    (
        "release_note_entries",
        "Two reports count entries in the draft release notes.",
        ("component grouping", "groups entries by component", "groups entries by change type"),
        ("hand drafting", "is drafted by hand", "is generated from commit messages"),
    ),
)

SCENES = tuple(Scene(key, context, (Trait(*a), Trait(*b))) for key, context, a, b in _ROWS)
