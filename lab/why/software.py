"""Thirty-two software-tooling scenarios for the why-policy worlds.

Each Policy names a decision quantity and two plausible sources that both
report an integer in the same units. Under the hidden policy exactly one source
is the one that matters. Reasons are causal clauses used as
``Use {source} because {reason}.`` and deliberately avoid implying which
reading is larger. The scenarios are synthetic counterfactuals.
"""

from lab.why.spec import Policy

_ROWS = (
    (
        "build_warnings",
        "The release manager is deciding how many compiler warnings the build has.",
        ("local build log", "clean runner log"),
        (
            "the local setup has the project plugins the team relies on",
            "the clean runner matches the image used for the release",
        ),
    ),
    (
        "main_test_failures",
        "A maintainer is deciding how many tests are failing on the main branch.",
        ("merge queue report", "nightly run report"),
        (
            "the merge queue tests the exact commit that will ship",
            "the nightly run uses the full production-like environment",
        ),
    ),
    (
        "uncovered_files",
        "The reviewers are deciding how many source files lack test coverage.",
        ("unit test coverage report", "integration test coverage report"),
        (
            "the unit suite measures each module in isolation from outside services",
            "the integration suite exercises modules the way production traffic reaches them",
        ),
    ),
    (
        "translation_strings",
        "The localization lead is deciding how many translation strings are still untranslated.",
        ("source catalog extract", "translation platform export"),
        (
            "the source catalog is regenerated from the code on every commit",
            "the translation platform is where translators save their finished work",
        ),
    ),
    (
        "build_seconds",
        "The platform team is deciding how many seconds a full build takes.",
        ("cold cache timing", "warm cache timing"),
        (
            "contributors on fresh checkouts always start without any cache",
            "the build servers keep their cache between runs",
        ),
    ),
    (
        "open_pull_requests",
        "The team lead is deciding how many open pull requests need review.",
        ("repository dashboard", "review bot digest"),
        (
            "the dashboard is the system of record for the repository",
            "the bot digest reflects the review assignments the team agreed to",
        ),
    ),
    (
        "conflicted_files",
        "The release captain is deciding how many files conflict when the release branch is merged.",
        ("local rebase attempt", "hosted merge preview"),
        (
            "the local rebase applies the commits in the order the author intends",
            "the hosted preview merges against the latest shared branch tip",
        ),
    ),
    (
        "flaky_tests",
        "The CI owner is deciding how many flaky tests to quarantine.",
        ("retry history report", "isolated rerun report"),
        (
            "the retry history spans many runs on different machines",
            "the isolated rerun separates each test from its neighbors",
        ),
    ),
    (
        "rollback_instances",
        "The on-call engineer is deciding how many service instances to roll back.",
        ("orchestrator status", "load balancer health check"),
        (
            "the orchestrator knows which instances run the faulty release",
            "the load balancer sees which instances fail real requests",
        ),
    ),
    (
        "pending_migrations",
        "The deploy owner is deciding how many database migrations still need to be applied.",
        ("staging migration table", "production migration table"),
        (
            "staging is where the migration order was rehearsed and approved",
            "production is the only database that will receive the change",
        ),
    ),
    (
        "changed_lines",
        "The reviewer is deciding how many changed lines the pull request has.",
        ("raw diff statistics", "filtered diff statistics"),
        (
            "the raw statistics are what the hosting platform enforces its size limit on",
            "the filtered statistics are what the team review guidelines are written around",
        ),
    ),
    (
        "lint_errors",
        "The tech lead is deciding how many lint errors block the commit.",
        ("editor lint output", "pre-commit hook output"),
        (
            "the editor reads the personal configuration each developer tuned",
            "the hook uses the shared configuration committed in the repository",
        ),
    ),
    (
        "image_megabytes",
        "The platform engineer is deciding how many megabytes the container image takes.",
        ("compressed registry size", "unpacked disk size"),
        (
            "the registry size is what travels over the network on each pull",
            "the unpacked size is what each node must store on disk",
        ),
    ),
    (
        "checkout_latency",
        "The reliability engineer is deciding how many milliseconds the checkout endpoint takes.",
        ("synthetic probe", "real user monitoring"),
        (
            "the probe runs from a controlled location with a steady network",
            "real users connect from the varied networks that customers have",
        ),
    ),
    (
        "incident_errors",
        "The on-call engineer is deciding how many error events the service logged during the incident.",
        ("application log", "gateway log"),
        (
            "the application records each failure together with its internal exception",
            "the gateway logs every request in one format across all services",
        ),
    ),
    (
        "enabled_flags",
        "The release manager is deciding how many feature flags are enabled for the rollout.",
        ("flag service configuration", "deployed environment variables"),
        (
            "the flag service is the one place where flags are managed",
            "the environment variables are what the running process reads",
        ),
    ),
    (
        "loaded_rows",
        "The analyst is deciding how many rows were loaded into the warehouse table.",
        ("loader job log", "warehouse table query"),
        (
            "the loader writes its log at the moment it completes the transfer",
            "the warehouse is what downstream reports read from",
        ),
    ),
    (
        "missing_fields",
        "The data engineer is deciding how many records have missing fields in the export.",
        ("source database profile", "exported file profile"),
        (
            "the source database holds the original data before any transformation",
            "the exported file is what downstream consumers receive",
        ),
    ),
    (
        "failed_jobs",
        "The data team is deciding how many scheduled jobs failed overnight.",
        ("scheduler dashboard", "alerting system"),
        (
            "the scheduler records each run outcome as soon as the job exits",
            "the alerting system applies the team definition of what counts as a failure",
        ),
    ),
    (
        "unresolved_comments",
        "The maintainer is deciding how many unresolved review comments the change has.",
        ("web thread view", "exported review archive"),
        (
            "the web view shows the current resolution state of each thread",
            "the archive keeps comments tied to the exact revision being merged",
        ),
    ),
    (
        "commits_behind",
        "The developer is deciding how many commits the feature branch is behind the main branch.",
        ("local tracking reference", "freshly fetched remote"),
        (
            "the local reference matches the state the developer last tested against",
            "a fresh fetch reflects what teammates have pushed since",
        ),
    ),
    (
        "stale_branches",
        "The repository admin is deciding how many stale branches to delete.",
        ("age based cleanup script", "branch ownership audit"),
        (
            "the script applies the retention schedule the organization adopted",
            "the audit checks whether each branch still has an active owner",
        ),
    ),
    (
        "library_downloads",
        "The maintainer is deciding how many downloads the library had last month.",
        ("public registry statistics", "internal mirror statistics"),
        (
            "the registry serves the public distribution of the package",
            "the mirror serves the company installs that the support team answers for",
        ),
    ),
    (
        "container_restarts",
        "The cluster operator is deciding how many container restarts happened today.",
        ("cluster event stream", "node agent logs"),
        (
            "the event stream is the cluster authoritative record of lifecycle changes",
            "the node agents observe restarts directly even when the control plane is unreachable",
        ),
    ),
    (
        "duplicate_blocks",
        "The architect is deciding how many duplicated code blocks the repository contains.",
        ("analyzer with stock settings", "analyzer with tuned settings"),
        (
            "the stock settings are the common baseline used across all teams",
            "the tuned settings reflect what this codebase treats as meaningful duplication",
        ),
    ),
    (
        "bundle_packages",
        "The release engineer is deciding how many packages the release bundle holds.",
        ("build manifest", "published bundle listing"),
        (
            "the manifest records what the build was configured to produce",
            "the published listing shows what customers can download",
        ),
    ),
    (
        "job_cpu_cores",
        "The infrastructure lead is deciding how many CPU cores each CI job gets.",
        ("runner configuration file", "runtime system report"),
        (
            "the configuration file states the quota the team purchased",
            "the runtime report shows what the kernel grants inside the container",
        ),
    ),
    (
        "regression_cases",
        "The quality lead is deciding how many test cases the regression suite has.",
        ("test discovery listing", "executed results report"),
        (
            "the discovery listing reflects the suite as the developers authored it",
            "the results report reflects the suite as the runner configured it for this environment",
        ),
    ),
    (
        "unowned_files",
        "The compliance officer is deciding how many files lack a designated code owner.",
        ("ownership file check", "repository settings check"),
        (
            "the ownership file is committed beside the code and versioned with it",
            "the repository settings enforce the rules at merge time",
        ),
    ),
    (
        "missing_docs",
        "The documentation owner is deciding how many public functions lack a docstring.",
        ("docs build warnings", "docstring linter report"),
        (
            "the docs build reads the code the way published pages are generated",
            "the linter applies the style rules the team agreed on for contributors",
        ),
    ),
    (
        "app_crashes",
        "The product owner is deciding how many crashes the latest app version had.",
        ("crash reporter", "app store console"),
        (
            "the crash reporter captures stack traces directly from the installed app",
            "the store console counts devices where users shared diagnostics",
        ),
    ),
    (
        "queued_messages",
        "The operator is deciding how many messages are waiting in the job queue.",
        ("broker counter", "consumer metric"),
        (
            "the broker holds the queue and counts the messages it stores",
            "the consumer metric reflects what workers can actually receive",
        ),
    ),
)

POLICIES = tuple(Policy(*row) for row in _ROWS)
