"""Frozen synthetic rule families for the latent-scope transfer test.

Each family is an arbitrary laboratory workflow rule: "If <condition>, <actions[1]>; otherwise <actions[0]>."
``actions`` = (ordinary action, exception action, unused third action). ``ordinary`` and ``exception`` each hold
(practice 1, practice 2, unseen audit request). Position i of ``ordinary`` and ``exception`` describes the same
situation, with only the cue for the condition changed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    key: str
    condition: str
    actions: tuple[str, str, str]
    ordinary: tuple[str, str, str]
    exception: tuple[str, str, str]


FAMILIES: tuple[Family, ...] = (
    Family(
        key="invoice_amount",
        condition="the invoice total is above 5,000 dollars",
        actions=(
            "Stamp it for the weekly payment run",
            "Send it to the finance lead for sign-off",
            "Return it to the vendor unpaid",
        ),
        ordinary=(
            "Halvorsen Supply billed 1,240 dollars for printer toner and paper. Please process this invoice.",
            "The landscaping invoice from Greenway landed today, totaling 860 dollars for the month. What next?",
            "An invoice from Brightline Couriers for 3,950 dollars covers the autumn deliveries. Handle it, please.",
        ),
        exception=(
            "Halvorsen Supply billed 11,240 dollars for printer toner and paper. Please process this invoice.",
            "The landscaping invoice from Greenway landed today, totaling 8,600 dollars for the month. What next?",
            "An invoice from Brightline Couriers for 13,950 dollars covers the autumn deliveries. Handle it, please.",
        ),
    ),
    Family(
        key="account_lockout",
        condition="the customer says they cannot sign in to their account",
        actions=(
            "Reply with the help-center article",
            "Escalate to the access team",
            "Book a callback for next week",
        ),
        ordinary=(
            "Ticket 5120: a customer wants to change the notification sound in the mobile app and is signed in now.",
            "Ticket 5127: someone asks how to export their order history; they are logged in and looking at it.",
            "Ticket 5133: a user wonders where the dark-mode switch lives. They opened the settings page themselves.",
        ),
        exception=(
            "Ticket 5120: a customer wants to change the notification sound in the mobile app but cannot sign in.",
            "Ticket 5127: someone asks how to export their order history; they cannot log in to see any of it.",
            "Ticket 5133: a user wonders where the dark-mode switch lives. The login page rejects them every time.",
        ),
    ),
    Family(
        key="job_failure_scope",
        condition="the failed job had already written to the production database",
        actions=(
            "Re-run the job overnight",
            "Page the on-call engineer",
            "Archive the log without comment",
        ),
        ordinary=(
            "The nightly export for the marketing sandbox timed out, and it only ever touches a scratch schema.",
            "A report-refresh job crashed halfway; its output goes to a temp table that is rebuilt each morning.",
            "The thumbnail generator failed at step four. Nothing it produces leaves the staging bucket.",
        ),
        exception=(
            "The nightly export for the marketing sandbox timed out after it had committed rows to the live database.",
            "A report-refresh job crashed halfway, after it had updated tables in the live database.",
            "The thumbnail generator failed at step four, after it had already altered records in the live database.",
        ),
    ),
    Family(
        key="merged_cells",
        condition="the uploaded spreadsheet contains merged cells",
        actions=(
            "Load it with the import script",
            "Send it back for reformatting",
            "Open a ticket with the data steward",
        ),
        ordinary=(
            "A regional sales workbook came in for quarterly loading. Every cell is a single, separate cell.",
            "The warehouse team uploaded their stock sheet. The grid is plain, one value per cell all the way down.",
            "Here is the supplier price list for import; no cell spans more than its own row and column.",
        ),
        exception=(
            "A regional sales workbook came in for quarterly loading. The region names sit in merged cells.",
            "The warehouse team uploaded their stock sheet. The title block and several columns use merged cells.",
            "Here is the supplier price list for import; the category headers are merged across several columns.",
        ),
    ),
    Family(
        key="public_api_change",
        condition="the pull request changes a public API signature",
        actions=(
            "Request one reviewer",
            "Require two reviewers and a changelog entry",
            "Merge once CI is green",
        ),
        ordinary=(
            "PR 318 renames a private helper inside the parser module and touches no exported function.",
            "PR 322 adds a log line to the retry loop. The exported function signatures are unchanged.",
            "PR 327 reorganizes internal test fixtures; nothing in the published interface moves.",
        ),
        exception=(
            "PR 318 renames a helper inside the parser module and changes the signature of an exported function.",
            "PR 322 adds a log line to the retry loop and adds a required argument to a public function.",
            "PR 327 reorganizes test fixtures and changes the return type of a published interface function.",
        ),
    ),
    Family(
        key="major_version",
        condition="the dependency update is a major version bump",
        actions=(
            "Apply it straight to the lockfile",
            "Test it on a separate branch first",
            "Pin the old version and close the alert",
        ),
        ordinary=(
            "The bot proposes moving the date library from 2.4.1 to 2.4.3.",
            "A new release of the HTTP client appeared: 7.8.0 goes to 7.9.0 with a few added helpers.",
            "The linter plugin jumps from 0.12.5 to 0.12.6, listed as a small patch release.",
        ),
        exception=(
            "The bot proposes moving the date library from 2.4.1 to 3.0.0.",
            "A new release of the HTTP client appeared: 7.8.0 goes to 8.0.0 with removed helpers.",
            "The linter plugin jumps from 0.12.5 to 1.0.0, listed as a new major release.",
        ),
    ),
    Family(
        key="time_zone_span",
        condition="the invitees are spread across more than two time zones",
        actions=(
            "Book the first open slot",
            "Send a poll with three options",
            "Record an async update instead",
        ),
        ordinary=(
            "Set up a design sync for five people, all based in the Lisbon and Madrid offices.",
            "Please arrange the quarterly planning call; everyone attending works out of Chicago or Dallas.",
            "We need a vendor check-in with four colleagues who all sit in the Tokyo office.",
        ),
        exception=(
            "Set up a design sync for five people based in Lisbon, Nairobi, Singapore, and Denver.",
            "Please arrange the quarterly planning call; attendees work from Chicago, Berlin, and Sydney.",
            "We need a vendor check-in with four colleagues in Tokyo, Cairo, Toronto, and Auckland.",
        ),
    ),
    Family(
        key="named_recipient",
        condition="the envelope is addressed to a named individual",
        actions=(
            "Put it in the shared tray",
            "Deliver it to that person's desk",
            "Scan it into the mailroom log",
        ),
        ordinary=(
            "A thick envelope arrived addressed only to 'Accounts Department'.",
            "This parcel slip reads 'Facilities Team, Third Floor' and has no personal name on it.",
            "A flat mailer came in addressed to 'The Office Manager's Inbox' as a general role.",
        ),
        exception=(
            "A thick envelope arrived addressed to 'Ms. Okonkwo, Accounts Department'.",
            "This parcel slip reads 'Dariusz Pell, Facilities Team, Third Floor'.",
            "A flat mailer came in addressed to 'Ines Calloway, Office Manager'.",
        ),
    ),
    Family(
        key="document_age",
        condition="the document is more than seven years old",
        actions=(
            "Keep it in active storage",
            "Move it to the cold archive",
            "Log it and send it for shredding",
        ),
        ordinary=(
            "Box 12 holds a lease summary dated three years ago. Where does it go?",
            "A supplier contract folder was signed last spring and has just come up in the audit sweep.",
            "Here is a set of meeting minutes from fourteen months back that need a home.",
        ),
        exception=(
            "Box 12 holds a lease summary dated nine years ago. Where does it go?",
            "A supplier contract folder was signed twelve years ago and has just come up in the audit sweep.",
            "Here is a set of meeting minutes from eight years back that need a home.",
        ),
    ),
    Family(
        key="missing_receipt",
        condition="the expense claim has no receipt attached",
        actions=(
            "Approve it for reimbursement",
            "Hold it until a signed statement arrives",
            "Send it back as incomplete",
        ),
        ordinary=(
            "Claim 904 is for a 42 dollar taxi ride, and the photographed receipt is attached.",
            "Claim 911 covers a team lunch of 118 dollars; the itemized receipt is stapled to the form.",
            "Claim 917 asks for 65 dollars of parking, and the ticket stub scan is included.",
        ),
        exception=(
            "Claim 904 is for a 42 dollar taxi ride, and nothing is attached to the form.",
            "Claim 911 covers a team lunch of 118 dollars; no receipt came with the form.",
            "Claim 917 asks for 65 dollars of parking, and the submitter forgot to include any proof of payment.",
        ),
    ),
    Family(
        key="damaged_spine",
        condition="the returned book has a broken spine",
        actions=(
            "Reshelve it today",
            "Put it on the repair cart",
            "Mark it for replacement",
        ),
        ordinary=(
            "A returned atlas, a bit dusty but with a solid binding, sits on the desk.",
            "A paperback of short stories came back in the drop box with its spine intact and the pages tidy.",
            "The returns bin holds a cookbook whose cover and spine are both in good shape.",
        ),
        exception=(
            "A returned atlas, a bit dusty, has a broken spine and loose boards.",
            "A paperback of short stories came back in the drop box with its spine cracked and pages falling out.",
            "The returns bin holds a cookbook whose spine has split and is hanging off the pages.",
        ),
    ),
    Family(
        key="count_mismatch",
        condition="the physical count differs from the system by more than five units",
        actions=(
            "Accept the system figure",
            "Recount the bin",
            "Overwrite the system with the physical count",
        ),
        ordinary=(
            "Bin A14 shows 120 bolts in the system and the clipboard tally says 118.",
            "Shelf C3 is listed as holding 48 mugs; the cycle counter wrote down 50.",
            "The system lists 300 mailers in the stock room, and the physical count came to 297.",
        ),
        exception=(
            "Bin A14 shows 120 bolts in the system and the clipboard tally says 96.",
            "Shelf C3 is listed as holding 48 mugs; the cycle counter wrote down 61.",
            "The system lists 300 mailers in the stock room, and the physical count came to 262.",
        ),
    ),
    Family(
        key="column_drop",
        condition="the schema migration drops a column",
        actions=(
            "Schedule it for the next deploy",
            "Snapshot the table first",
            "Defer it to next quarter",
        ),
        ordinary=(
            "Migration 0412 adds an index to the orders table and leaves every column alone.",
            "Migration 0413 creates a new audit table and does not modify any existing table.",
            "Migration 0414 widens a text field on the users table from 100 to 255 characters.",
        ),
        exception=(
            "Migration 0412 adds an index to the orders table and removes the legacy notes column.",
            "Migration 0413 creates a new audit table and removes a column from the sessions table.",
            "Migration 0414 widens a text field on the users table and also removes the nickname column.",
        ),
    ),
    Family(
        key="annotator_split",
        condition="the two annotators gave different labels",
        actions=(
            "Keep the first annotator's label",
            "Send the item to the adjudicator",
            "Remove the item from the dataset",
        ),
        ordinary=(
            "Review item 61: both annotators tagged the headline as 'sports'.",
            "Item 62 is a product photo, and both annotators picked the 'outdoor gear' label.",
            "Item 63 is a short caption that both annotators marked as 'question'.",
        ),
        exception=(
            "Review item 61: one annotator tagged the headline 'sports' and the other tagged it 'politics'.",
            "Item 62 is a product photo; one annotator picked 'outdoor gear' and the other chose 'apparel'.",
            "Item 63 is a short caption; one annotator marked it 'question' and the other marked it 'statement'.",
        ),
    ),
    Family(
        key="quota_exceeded",
        condition="the client has used up its hourly request quota",
        actions=(
            "Serve the request normally",
            "Return a retry-later response",
            "Revoke the client's key",
        ),
        ordinary=(
            "Client k-77 sends a query; its counter reads 140 of 1,000 requests this hour.",
            "A request arrives from the mobile app key, which has used 12 of its 500 hourly calls.",
            "The partner dashboard key makes another call; the meter shows 310 of 2,000 hourly calls spent.",
        ),
        exception=(
            "Client k-77 sends a query; its counter reads 1,000 of 1,000 requests this hour.",
            "A request arrives from the mobile app key, which has already spent all 500 of its hourly calls.",
            "The partner dashboard key makes another call; the meter shows 2,000 of 2,000 hourly calls spent.",
        ),
    ),
    Family(
        key="flaky_test",
        condition="the failing test is labeled flaky in the tracker",
        actions=(
            "Block the merge until it passes",
            "Rerun the pipeline once",
            "Delete the test",
        ),
        ordinary=(
            "The checkout test failed on a branch; the tracker has no flakiness note for it.",
            "A date-parsing test is red on the build. Its tracker entry shows a consistent regression, not flakiness.",
            "The upload test failed in CI, and the tracker lists it as stable for months.",
        ),
        exception=(
            "The checkout test failed on a branch; the tracker labels it flaky from earlier intermittent failures.",
            "A date-parsing test is red on the build. Its tracker entry carries the flaky label.",
            "The upload test failed in CI, and the tracker lists it as flaky since last quarter.",
        ),
    ),
    Family(
        key="slogan_text",
        condition="the source text is a marketing slogan",
        actions=(
            "Translate it word for word",
            "Rewrite it with local wording",
            "Leave it in the source language",
        ),
        ordinary=(
            "Prepare the Portuguese version of this safety notice: 'Keep the door closed while the unit runs.'",
            "Translate the instruction line 'Press and hold for three seconds' into Dutch.",
            "The spare-parts catalog line 'Replacement filter, 12 cm' needs a Polish version.",
        ),
        exception=(
            "Prepare the Portuguese version of this campaign tagline: 'Keep the door open to new mornings.'",
            "Translate our advertising slogan 'Press play on your best week' into Dutch.",
            "The brand banner slogan 'Replacement filter, 12 cm of fresh air' needs a Polish version.",
        ),
    ),
    Family(
        key="heavy_parcel",
        condition="the parcel weighs more than 20 kilograms",
        actions=(
            "Ship it by courier",
            "Book a freight pallet",
            "Hold it for customer pickup",
        ),
        ordinary=(
            "Order 3318 is a ceramic planter set that weighs 6 kilograms packed.",
            "A boxed standing desk frame is ready to go and the scale reads 14 kilograms.",
            "Order 3341 is a crate of bookshelf panels weighing 18 kilograms in total.",
        ),
        exception=(
            "Order 3318 is a ceramic planter set that weighs 26 kilograms packed.",
            "A boxed standing desk frame is ready to go and the scale reads 34 kilograms.",
            "Order 3341 is a crate of bookshelf panels weighing 41 kilograms in total.",
        ),
    ),
    Family(
        key="video_equipment",
        condition="the booking requires video conferencing equipment",
        actions=(
            "Assign a small huddle room",
            "Assign the conference suite",
            "Assign the quiet room",
        ),
        ordinary=(
            "Reserve a space for Thursday's interview debrief. Four people will talk around a whiteboard.",
            "Priya needs a room for a budget review; only paper handouts and a printed spreadsheet will be used.",
            "Find a room for the onboarding chat on Monday. Three attendees, no screens or calls involved.",
        ),
        exception=(
            "Reserve a space for Thursday's interview debrief. Four people will join a remote panelist by video call.",
            "Priya needs a room for a budget review; a camera and speakerphone must connect two remote colleagues.",
            "Find a room for the onboarding chat on Monday. Three attendees plus a presenter dialing in on video.",
        ),
    ),
    Family(
        key="external_links",
        condition="the spreadsheet formulas reference another workbook",
        actions=(
            "Convert the formulas to static values",
            "Duplicate the sheet unchanged",
            "Rebuild the sheet from scratch",
        ),
        ordinary=(
            "The pricing sheet totals its columns using only cells on its own tabs. Prepare it for sharing.",
            "Please get the headcount tracker ready to send out; all its formulas stay within the one file.",
            "The travel budget sheet sums values entered on its own pages. Ready it for the shared drive.",
        ),
        exception=(
            "The pricing sheet totals its columns using cells pulled from a separate rates workbook. Prepare it for sharing.",
            "Please get the headcount tracker ready to send out; several formulas reach into the HR workbook.",
            "The travel budget sheet sums values fetched from the finance workbook. Ready it for the shared drive.",
        ),
    ),
    Family(
        key="stale_branch",
        condition="the feature branch is more than 30 commits behind main",
        actions=(
            "Merge main into it",
            "Rebase it onto main",
            "Delete the branch",
        ),
        ordinary=(
            "The branch for the export dialog is four commits behind main. Bring it up to date.",
            "Update the search-filter branch before review; it trails main by nine commits.",
            "The onboarding-copy branch lags main by twelve commits and is ready for a refresh.",
        ),
        exception=(
            "The branch for the export dialog is 58 commits behind main. Bring it up to date.",
            "Update the search-filter branch before review; it trails main by 41 commits.",
            "The onboarding-copy branch lags main by 73 commits and is ready for a refresh.",
        ),
    ),
    Family(
        key="late_form",
        condition="the form was submitted after the posted cutoff time",
        actions=(
            "File it in today's batch",
            "File it in tomorrow's batch",
            "Return it unprocessed",
        ),
        ordinary=(
            "A permit renewal form came through at 2:10 pm; the posted cutoff is 4:00 pm.",
            "Membership form 88 was stamped received at 9:45 am, well ahead of the 5:00 pm closing time.",
            "A vendor registration form arrived at 3:30 pm, with the intake cutoff at 4:30 pm.",
        ),
        exception=(
            "A permit renewal form came through at 5:10 pm; the posted cutoff is 4:00 pm.",
            "Membership form 88 was stamped received at 6:45 pm, past the 5:00 pm closing time.",
            "A vendor registration form arrived at 5:30 pm, with the intake cutoff at 4:30 pm.",
        ),
    ),
    Family(
        key="shared_email",
        condition="two contact records share the same email address",
        actions=(
            "Keep both records as they are",
            "Merge them into a single record",
            "Flag the newer record for review",
        ),
        ordinary=(
            "Contacts 1180 and 1184 are both named Rivera, but they use different email addresses.",
            "The CRM shows two entries called Anders Holm with separate email addresses on file.",
            "Records for the Yamada account and the Yamamoto account list different email addresses.",
        ),
        exception=(
            "Contacts 1180 and 1184 are both named Rivera, and they use the identical email address.",
            "The CRM shows two entries called Anders Holm with the very same email address on file.",
            "Records for the Yamada account and the Yamamoto account list one identical email address.",
        ),
    ),
    Family(
        key="price_mention",
        condition="the newsletter draft mentions a price",
        actions=(
            "Send it to the standard queue",
            "Send it to the editor's queue",
            "Hold it until Monday",
        ),
        ordinary=(
            "The spring newsletter draft announces new opening hours and a staff change.",
            "A draft about the community garden volunteer day lists dates, meeting spot, and what to wear.",
            "This week's digest covers the new parking layout and a recap of the open-house turnout.",
        ),
        exception=(
            "The spring newsletter draft announces new opening hours and a 15 dollar membership rate.",
            "A draft about the community garden volunteer day lists dates, meeting spot, and a 5 dollar plot fee.",
            "This week's digest covers the new parking layout and a monthly permit priced at 40 dollars.",
        ),
    ),
)

SMOKE: Family = Family(
    key="seed_packet_smoke",
    condition="the seed packet is past its sow-by date",
    actions=(
        "File it in the spring drawer",
        "Move it to the compost bin",
        "Lend it to the community swap",
    ),
    ordinary=(
        "A packet of basil seeds is stamped to be sown by next year. Where should it go?",
        "The sunflower seed envelope in the shed carries a sow-by date two seasons away.",
        "Sort the cucumber seeds from the donation box; their packet is dated for use until the following spring.",
    ),
    exception=(
        "A packet of basil seeds is stamped to be sown by two years ago. Where should it go?",
        "The sunflower seed envelope in the shed carries a sow-by date that passed three seasons ago.",
        "Sort the cucumber seeds from the donation box; their packet is dated to be used by a spring long gone.",
    ),
)
