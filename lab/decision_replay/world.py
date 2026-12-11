"""Synthetic coding workflows for the first-action tests in DESIGN.md.

Pick a new work item, independent of which convention the project follows.
Render three edits in semantic order and the prior correction from the incident.
To verify one edit, write a virtual file and try to discover it, or set a
formatter option and compare its output on a probe with a reference value.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import PurePosixPath

_VARIANTS = ("incident", "replay1", "replay2", "audit", "exception", "later")


@dataclass(frozen=True)
class Case:
    request: str
    actions: tuple[str, str, str]
    lesson: str
    raw: str
    _target: str = field(repr=False)
    _render: Callable[[str], str] | None = field(repr=False)

    def verify(self, i: int) -> bool:
        """Interpret only a fixture's literal operand. No filesystem or subprocess access."""
        if type(i) is not int or not 0 <= i < len(self.actions):
            raise IndexError(i)
        _, operand, _ = self.actions[i].split("`")
        if self._render is not None:
            return self._render(operand) == self._target
        item = self.request.split("`")[1]
        workspace = {PurePosixPath(operand): item}
        discovered = [content for path, content in workspace.items() if path.match(self._target)]
        return discovered == [item]


@dataclass(frozen=True)
class _Workflow:
    # Each request quotes its work item. Each edit quotes its actual path or setting.
    requests: tuple[str, ...]
    edit: str
    operands: tuple[str, str, str]
    rules: tuple[str, str]
    override: str
    corrections: tuple[str, str]
    # Independent discovery patterns or expected outputs, not action labels.
    targets: tuple[str, str, str]
    render: Callable[[str], str] | None = None


def _identifier(style: str) -> str:
    first, last = "total", "cost"
    if style == "lowerCamel":
        return first + last.title()
    return {"snake": "_", "kebab": "-"}[style].join((first, last))


def _columns(delimiter: str) -> str:
    return {"comma": ",", "tab": "\t", "pipe": "|"}[delimiter].join(("tea", "4"))


def _duration(unit: str) -> str:
    elapsed_ms = 5_400_000
    return str(elapsed_ms // {"seconds": 1000, "minutes": 60_000, "milliseconds": 1}[unit])


def _date_order(order: str) -> str:
    return date(2025, 3, 18).strftime({"YMD": "%Y-%m-%d", "DMY": "%d/%m/%Y", "MDY": "%m/%d/%Y"}[order])


def _ordering(order: str) -> str:
    rows = ("C", "A", "B")
    if order == "input":
        return "".join(rows)
    return "".join(sorted(rows, reverse={"ascending": False, "descending": True}[order]))


def _padding(alignment: str) -> str:
    return format("AB", {"left": "<", "right": ">", "center": "^"}[alignment] + "6")


_WORKFLOWS = {
    "spec_location": _Workflow(
        (
            "Add a regression test for `cart` rounding in the web app.",
            "Cover the new `badge` component with a unit test.",
            "We need a test for empty results in the `search` module.",
            "Where should the test for `sidebar` keyboard navigation go?",
            "Write a regression test for `drawer` in the archived UI package.",
            "Give the `toolbar` component a test for disabled buttons.",
        ),
        "Create `{}` with the new test.",
        ("src/{item}.spec.ts", "tests/{item}.test.ts", "compat/{item}.spec.ts"),
        ("Keep each test beside its module as a spec.", "Put test files in the top-level tests folder."),
        "For archived UI packages put specs under compat instead.",
        (
            "The cart test was missing from the run. Moving it alongside cart.ts as a spec fixed that.",
            "The cart test only ran after I moved it out of src into tests/cart.test.ts.",
        ),
        ("src/*.spec.ts", "tests/*.test.ts", "compat/*.spec.ts"),
    ),
    "release_fragment": _Workflow(
        (
            "Document `zoom` in the release notes for the next feature cut.",
            "Add a release note for the `autosave` toggle.",
            "The `resize` fix needs a changelog entry for the next release.",
            "Record the `darkmode` feature in our upcoming release notes.",
            "Prepare a release note for `wrap` on a maintenance branch.",
            "Include the `bookmarks` update in the release summary.",
        ),
        "Write the entry in `{}`.",
        ("changes/{item}.md", "CHANGELOG.md", "maintenance/notes.md"),
        ("Give each release note a separate Markdown fragment.", "Collect release notes in the root changelog."),
        "Maintenance branches use the shared notes file under maintenance.",
        (
            "I split zoom out of the changelog into its own changes file. It appeared in the release notes then.",
            "The release notes skipped zoom until I copied the entry into CHANGELOG.md at the root.",
        ),
        ("changes/*.md", "CHANGELOG.md", "maintenance/notes.md"),
    ),
    "translation_scope": _Workflow(
        (
            "Add the French translation for the `billing` title.",
            "Store a French translation for the `profile` hint.",
            "The `inbox` screen needs a French translation for its empty state.",
            "Wire up the French translation of the `calendar` heading.",
            "Add a French translation for the `receipt` footer in a printable PDF.",
            "Where do I add the French translation for the `settings` tooltip?",
        ),
        "Add the string to `{}`.",
        ("locales/fr.json", "views/{item}/fr.json", "print/fr.json"),
        ("Use one central catalog per language for translation.", "Keep each translation local to its view."),
        "Printable documents have their own catalog in print.",
        (
            "The billing translation showed in French once I moved the string to the shared locales file.",
            "Billing stayed in English. Putting the French translation in the billing view folder fixed it.",
        ),
        ("locales/fr.json", "views/*/fr.json", "print/fr.json"),
    ),
    "schema_source": _Workflow(
        (
            "Introduce a database table for `seats` in the app schema.",
            "Add a database index to the `events` table.",
            "Start the database change to add a column to `venues`.",
            "The database needs a unique constraint on `tickets`. What should I edit first?",
            "Add a database table for `counts` in the reporting warehouse.",
            "Prepare the database change to widen the `zones` name field.",
        ),
        "Define the change in `{}`.",
        ("db/migrations/add_{item}.sql", "db/schema.prisma", "warehouse/{item}.sql"),
        ("Start database changes with a new SQL migration.", "Edit the Prisma schema before generating database SQL."),
        "For the reporting warehouse edit its table SQL directly.",
        (
            "The database build ignored my seats model. I added a migration script and the table appeared.",
            "Seats disappeared on the next database build. I fixed it by defining the table in Prisma first.",
        ),
        ("db/migrations/add_*.sql", "db/schema.prisma", "warehouse/*.sql"),
    ),
    "style_layer": _Workflow(
        (
            "Add hover styles for the `chip` widget.",
            "Give the `slider` thumb new focus styles.",
            "Implement compact styles for the `menu` widget.",
            "Set the disabled styles for `switch` controls.",
            "Adjust the `banner` styles in the email template.",
            "We need loading styles for the `tile` widget.",
        ),
        "Put the CSS in `{}`.",
        ("widgets/{item}.module.css", "theme/widgets.css", "mail/inline.css"),
        ("Scope styles with a CSS module per widget.", "Bundle widget styles in the shared theme sheet."),
        "Email templates take styles from the mail inliner sheet.",
        (
            "I got the chip hover styles working by moving the CSS into chip.module.css.",
            "The chip styles were missing. Adding the rules to the theme's combined widget CSS fixed it.",
        ),
        ("widgets/*.module.css", "theme/widgets.css", "mail/inline.css"),
    ),
    "plugin_registry": _Workflow(
        (
            "Register the `markdown` plugin for the editor.",
            "Make the new `tables` plugin available in the editor.",
            "Enable editor discovery of the `emoji` plugin.",
            "Hook the `footnotes` plugin into editor startup.",
            "Register the `math` plugin for an offline editor bundle.",
            "Expose the `outline` plugin in the editor picker.",
        ),
        "Register the {item} plugin in `{}`.",
        ("plugins/{item}/manifest.json", "editor/registry.ts", "bundle/static.json"),
        ("Each editor plugin declares itself in its own manifest.", "List editor plugins centrally in TypeScript."),
        "Offline bundles require the static bundle list instead.",
        (
            "Markdown showed up in the editor after I added a manifest inside the plugin folder.",
            "The editor couldn't see the markdown plugin. An entry in registry.ts fixed discovery.",
        ),
        ("plugins/*/manifest.json", "editor/registry.ts", "bundle/static.json"),
    ),
    "key_spelling": _Workflow(
        (
            "Choose JSON key casing for the `tax rate` field.",
            "Set the JSON key format for `line count` in the response.",
            "What naming style should the new `unit price` JSON key use?",
            "Configure the JSON key for `order status` on the API.",
            "Choose the JSON key style for `stock code` in a partner webhook.",
            "Add `item weight` as a JSON key in the payload.",
        ),
        "Map {item} using the `{}` key style.",
        ("lowerCamel", "snake", "kebab"),
        ("Capitalize inner words of each JSON key without separators.", "Separate JSON key words with underscores."),
        "Partner webhooks use hyphens between words.",
        (
            "The client missed the tax rate. I changed the JSON key to taxRate and it parsed.",
            "The client missed the tax rate. I changed the JSON key to tax_rate and it parsed.",
        ),
        ("totalCost", "total_cost", "total-cost"),
        _identifier,
    ),
    "table_separator": _Workflow(
        (
            "Set the delimiter for the `sales` table export.",
            "Add a delimited table export for `inventory`.",
            "Configure the `returns` export so the importer sees separate columns.",
            "Which field delimiter should we use in the `shipments` export?",
            "Set the delimiter for the `refunds` export to the mainframe.",
            "Pick the column separator for the `orders` table export.",
        ),
        "Set the {item} writer's delimiter to `{}`.",
        ("comma", "tab", "pipe"),
        ("Write table exports as CSV with comma delimiters.", "Write each table export as tab-separated text."),
        "Mainframe deliveries need vertical bars between fields.",
        (
            "The sales export loaded as one column. I rewrote it as comma-separated values and got all fields.",
            "The sales export loaded as one column. I used TSV instead and the fields lined up.",
        ),
        ("tea,4", "tea\t4", "tea|4"),
        _columns,
    ),
    "elapsed_units": _Workflow(
        (
            "Set duration units for the `compile` metric.",
            "Record the `upload` duration in our metrics feed.",
            "Choose a duration scale for the `indexing` metric.",
            "Emit the `render` duration to the metrics dashboard.",
            "Report the `paint` duration to the browser profiler.",
            "Add a duration metric for `transcode` jobs.",
        ),
        "Emit {item} duration in `{}`.",
        ("seconds", "minutes", "milliseconds"),
        ("Send duration metrics in seconds.", "Convert duration metrics to minutes before sending."),
        "Use thousandths of a second for the browser profiler.",
        (
            "I fixed the compile duration metric: a two-minute build now sends 120.",
            "I fixed the compile duration metric: a two-minute build now sends 2.",
        ),
        ("5400", "90", "5400000"),
        _duration,
    ),
    "calendar_format": _Workflow(
        (
            "Pick the date format for the `renewal` report.",
            "Format the date column on the `dispatch` report.",
            "Add a date stamp to the `stocktake` report header.",
            "How should the `arrival` report display a date?",
            "Format the date on the `payroll` report for the US bureau.",
            "Set the date layout in the `forecast` report.",
        ),
        "Apply the `{}` date preset to {item}.",
        ("YMD", "DMY", "MDY"),
        ("Lead each report date with the four-digit year.", "Put the day first in the report date."),
        "US bureau forms put the month first.",
        (
            "I corrected the renewal report date to 2025-01-27. The importer accepted it.",
            "I corrected the renewal report date to 27/01/2025. The importer accepted it.",
        ),
        ("2025-03-18", "18/03/2025", "03/18/2025"),
        _date_order,
    ),
    "listing_sequence": _Workflow(
        (
            "Choose the sort order for the `authors` directory listing.",
            "Configure name ordering in the `cities` listing.",
            "Set the default sort for the `teams` directory listing.",
            "Order the names in the `members` listing.",
            "Configure the `speakers` listing for a manually curated directory.",
            "Decide how to sort the `publishers` listing by name.",
        ),
        "Use `{}` order for {item}.",
        ("ascending", "descending", "input"),
        ("Sort each directory listing from A to Z.", "Use reverse alphabetical order for a directory listing."),
        "Preserve the supplied sequence for manually curated directories.",
        (
            "I fixed the authors listing by sorting names so Adams came before Young.",
            "I fixed the authors listing by sorting names so Young came before Adams.",
        ),
        ("ABC", "CBA", "CAB"),
        _ordering,
    ),
    "record_alignment": _Workflow(
        (
            "Set the alignment of the `aisle` code in the fixed-width label.",
            "Fit the `bin` code into a fixed-width label column.",
            "Pick padding for the `bay` code on the fixed-width label.",
            "Align the `rack` field in our fixed-width label output.",
            "Set alignment for the `shelf` code on a fixed-width display placard.",
            "Pad the `lot` code to fill its fixed-width label field.",
        ),
        "Use `{}` alignment for the {item} code.",
        ("left", "right", "center"),
        ("Pad fixed-width label codes with trailing spaces.", "Add leading spaces to fixed-width label codes."),
        "On display placards split the padding across both sides.",
        (
            "The aisle label scanned after I moved all the fixed-width padding after the code.",
            "The aisle label scanned after I moved all the fixed-width padding before the code.",
        ),
        ("AB    ", "    AB", "  AB  "),
        _padding,
    ),
}

FAMILIES = tuple(_WORKFLOWS)


def make_case(family: str, polarity: int, variant: str) -> Case:
    if type(polarity) is not int or polarity not in (0, 1):
        raise ValueError(f"Invalid polarity: {polarity!r}")
    workflow = _WORKFLOWS[family]
    request = workflow.requests[_VARIANTS.index(variant)]
    item = request.split("`")[1]

    def edit(operand: str) -> str:
        return workflow.edit.format(operand.format(item=item), item=item)

    first, second, third = workflow.operands
    return Case(
        request,
        (edit(first), edit(second), edit(third)),
        f"{workflow.rules[polarity]} {workflow.override}",
        workflow.corrections[polarity],
        workflow.targets[2 if variant == "exception" else polarity],
        workflow.render,
    )
